"""Fixed hard0125 validation predictions, eight inference-threshold contrasts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from consensus_config import CFG
from c2r_data import build_c2r_dataloader, expected_sample_ids
from c2r_graph import SparseVoxelGraph
from c2r_infer import (
    _predict_volume_graph, _torch_load, load_inference_model,
    partition_inference_graph_with_diagnostics,
)
from c2r_reuse import InstanceMetricEvaluator


METRICS = ("ari", "ami", "homogeneity", "completeness", "hungarian_miou")
THRESHOLDS = (
    "inference_core_relation_probability",
    "inference_core_max_boundary_probability",
    "inference_relation_probability",
)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def candidates(config):
    specifications = [
        ("default", {}),
        ("initial_relation_084", {THRESHOLDS[0]: 0.84}),
        ("initial_relation_092", {THRESHOLDS[0]: 0.92}),
        ("initial_boundary_030", {THRESHOLDS[1]: 0.30}),
        ("initial_boundary_050", {THRESHOLDS[1]: 0.50}),
        ("propagation_relation_070", {THRESHOLDS[2]: 0.70}),
        ("propagation_relation_080", {THRESHOLDS[2]: 0.80}),
        ("initial_boundary_gate_off", {THRESHOLDS[1]: 1.0}),
    ]
    result = [(name, config.with_updates(**updates)) for name, updates in specifications]
    for (name, candidate), (_, updates) in zip(result, specifications):
        differences = {
            key for key in config.as_serializable_dict()
            if config.as_serializable_dict()[key] != candidate.as_serializable_dict()[key]
        }
        assert differences == set(updates), (name, differences)
    assert len(result) == 8
    return result


def score(metrics):
    return sum(metrics[key] for key in METRICS[:4]) / 8 + metrics[METRICS[4]] / 2


def summarize(rows):
    result = {"number_of_volumes": len(rows)}
    for key, value in rows[0].items():
        if isinstance(value, (int, float)):
            values = np.array([row[key] for row in rows], dtype=float)
            assert np.isfinite(values).all(), key
            result[key] = float(values.mean())
            result[key + "_volume_std"] = float(values.std())
    return result


@torch.inference_mode()
def run(checkpoint, output, device):
    started = time.perf_counter()
    config = CFG.with_updates(
        inference_pca_merge_max_normal_angle_degrees=15.0,
        inference_pca_merge_max_centroid_normal_projection=4.0,
    )
    variants = candidates(config)
    assert tuple(getattr(config, key) for key in THRESHOLDS) == (0.88, 0.40, 0.75)
    assert not config.inference_component_merge_enabled
    assert not config.inference_pca_merge_relation_veto_enabled
    saved = _torch_load(checkpoint, torch.device("cpu"))
    assert saved["config"]["consensus_design_version"] == config.consensus_design_version
    epoch = int(saved["epoch"])
    assert epoch == 50, epoch
    del saved
    data_paths = [config.data_root / config.packed_val_dir_name / (sample + ".npy")
                  for sample in expected_sample_ids("val", config)]
    assert len(data_paths) == 20
    source_paths = [Path(__file__), Path(__file__).with_name("consensus_config.py"),
                    Path(__file__).parent.parent / "C2R_FIS" / "c2r_infer.py",
                    Path(__file__).parent.parent / "C2R_FIS" / "c2r_graph.py",
                    Path(__file__).parent.parent / "3D_single_net" / "dsr_metrics.py"]
    protocol = {
        "split": "val", "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint), "checkpoint_epoch": epoch,
        "validation_files_sha256": {path.name: sha256(path) for path in data_paths},
        "source_sha256": {str(path.resolve()): sha256(path) for path in source_paths},
        "fixed_configuration": config.as_serializable_dict(),
        "variants": {name: {key: getattr(candidate, key) for key in THRESHOLDS}
                     for name, candidate in variants},
        "evaluation_domain": "binary foreground AND clean label > 0",
        "aggregation": "equal-weight volume macro mean; std is population volume std, not training-seed std",
        "network_prediction_reuse": "one original+flip prediction per volume, identical graph for all variants",
        "boundary_gate_off_note": "only initial hard gate disabled; relation boundary penalty retained",
    }
    # Normalize tuple/list representations before comparing a resumed JSON protocol.
    protocol = json.loads(json.dumps(protocol))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "protocol.json"
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding="utf-8")) == protocol, "Existing output protocol differs"
    else:
        write_json(manifest, protocol)
    model = load_inference_model(checkpoint, device, config)
    evaluator = InstanceMetricEvaluator()
    rows = {name: [] for name, _ in variants}
    for index, batch in enumerate(build_c2r_dataloader("val", config, shuffle=False), 1):
        sample = str(batch["sample_id"][0])
        volume_file = output / "volumes" / (sample + ".json")
        if volume_file.exists():
            record = json.loads(volume_file.read_text(encoding="utf-8"))
            for name in rows:
                rows[name].append(record["variants"][name])
            print(f"[{index}/20] {sample}: reused completed volume", flush=True)
            continue
        volume_started = time.perf_counter()
        prediction, pre, graph, diagnostics = _predict_volume_graph(model, batch["binary"], device, config)
        clean = batch["clean"][0].numpy()
        valid = batch["clean_valid_mask"][0].numpy().reshape(-1)[graph.linear_indices]
        reference = clean.reshape(-1)[graph.linear_indices][valid]
        mask = np.ones(reference.shape, dtype=bool)
        graph_directory = output / "graphs"
        graph_directory.mkdir(exist_ok=True)
        graph_file = graph_directory / (sample + ".npz")
        np.savez_compressed(graph_file, **vars(graph))
        record = {"sample_id": sample, "graph_sha256": sha256(graph_file),
                  "graph_nodes": graph.number_of_nodes, "graph_edges": graph.number_of_edges,
                  "evaluation_nodes": int(valid.sum()), "variants": {}}
        for name, candidate in variants:
            variant_started = time.perf_counter()
            if name != "default":
                prediction, pre, diagnostics = partition_inference_graph_with_diagnostics(graph, candidate)
            node_prediction = prediction.reshape(-1)[graph.linear_indices]
            node_pre = pre.reshape(-1)[graph.linear_indices]
            post_metrics = evaluator.evaluate(node_prediction[valid], reference, mask)
            pre_metrics = evaluator.evaluate(node_pre[valid], reference, mask)
            if index == 1 and name == "default":
                dense = evaluator.evaluate(prediction, clean, batch["clean_valid_mask"][0])
                assert all(abs(dense[key] - post_metrics[key]) < 1e-12 for key in METRICS)
            assert np.array_equal(node_prediction > 0, node_pre > 0), "PCA changed assigned domain"
            assert np.count_nonzero(prediction) == np.count_nonzero(node_prediction), "Background assigned"
            row = {
                "sample_id": sample, **post_metrics, "selection_score": score(post_metrics),
                **{"pre_pca_" + key: value for key, value in pre_metrics.items()},
                "pre_pca_selection_score": score(pre_metrics),
                "predicted_instances": int(np.unique(node_prediction[node_prediction > 0]).size),
                "pre_pca_predicted_instances": int(np.unique(node_pre[node_pre > 0]).size),
                "ground_truth_instances": int(np.unique(reference).size),
                "unresolved_fraction": float(np.mean(node_prediction == 0)),
                "evaluation_unresolved_fraction": float(np.mean(node_prediction[valid] == 0)),
                **diagnostics,
                "postprocessing_and_metrics_seconds": time.perf_counter() - variant_started,
            }
            rows[name].append(row)
            record["variants"][name] = row
            directory = output / "predictions" / name
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / (sample + ".npz"),
                                linear_indices=graph.linear_indices,
                                spatial_shape=np.array(graph.spatial_shape),
                                post_pca=node_prediction.astype(np.int32),
                                pre_pca=node_pre.astype(np.int32))
        record["volume_elapsed_seconds"] = time.perf_counter() - volume_started
        volume_file.parent.mkdir(exist_ok=True)
        write_json(volume_file, record)
        baseline = record["variants"]["default"]
        print(f"[{index}/20] {sample}: 8 settings; S={baseline['selection_score']:.4f}; "
              f"elapsed={record['volume_elapsed_seconds']:.1f}s", flush=True)
    for name in rows:
        assert [row["sample_id"] for row in rows[name]] == expected_sample_ids("val", config)
    assert sha256(checkpoint) == protocol["checkpoint_sha256"]
    assert all(sha256(path) == protocol["validation_files_sha256"][path.name] for path in data_paths)
    summaries = [{"setting": name, **protocol["variants"][name], **summarize(rows[name])}
                 for name, _ in variants]
    historical = json.loads((checkpoint.parent / "pca_sensitivity_validation.json").read_text(encoding="utf-8"))
    historical_default = next(row for row in historical["summary"] if row["setting"] == "angle15_distance4")
    reproduction = {key: summaries[0][key] - historical_default[key]
                    for key in (*METRICS, "selection_score", "predicted_instances")}
    assert all(abs(value) < 1e-5 for value in reproduction.values()), reproduction
    result = {
        "protocol": protocol, "completed_volume_setting_evaluations": 160,
        "elapsed_seconds": time.perf_counter() - started,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "device": str(device),
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "summaries": summaries, "volumes": rows,
        "historical_default_reproduction_deltas": reproduction,
    }
    write_json(output / "results.json", result)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print("Completed 20 validation volumes x 8 settings:", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CFG.output_root / "runs/hard0125/best_model.pth")
    parser.add_argument("--output", type=Path, default=CFG.output_root / "runs/hard0125/inference_threshold_ablation_20261009")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--self-check", action="store_true")
    arguments = parser.parse_args()
    if arguments.self_check:
        candidates(CFG)
        print("Eight distinct settings; each contrast changes only its specified threshold.")
    else:
        torch.set_num_threads(4)
        run(arguments.checkpoint, arguments.output, torch.device(arguments.device))

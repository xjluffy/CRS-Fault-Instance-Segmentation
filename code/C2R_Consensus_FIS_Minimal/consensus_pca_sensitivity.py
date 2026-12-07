from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from consensus_base import BASE_C2R_DIR
from consensus_config import CFG
from c2r_data import build_c2r_dataloader
from c2r_infer import (
    _merge_pca_aligned_clusters,
    _predict_volume_graph,
    load_inference_model,
)
from c2r_reuse import InstanceMetricEvaluator, macro_average_metrics


DEFAULT_CHECKPOINT = (
    CFG.output_root / "runs" / "hard0125" / "best_model.pth"
)
SUMMARY_FIELDS = (
    "setting", "max_normal_angle_degrees", "max_projection_distance",
    "selection_score", "ari", "ami", "homogeneity", "completeness",
    "hungarian_miou", "predicted_instances", "pca_merges",
)


def _selection_score(metrics: dict[str, float]) -> float:
    information = np.mean([
        metrics[key]
        for key in ("ari", "ami", "homogeneity", "completeness")
    ])
    weight = CFG.selection_geometry_weight
    return float(
        (1.0 - weight) * information
        + weight * metrics["hungarian_miou"]
    )


def _volume_from_node_labels(graph, node_labels: np.ndarray) -> np.ndarray:
    output = np.zeros(int(np.prod(graph.spatial_shape)), dtype=np.int32)
    resolved = node_labels > 0
    output[graph.linear_indices[resolved]] = node_labels[resolved]
    return output.reshape(graph.spatial_shape)


def _summarize(setting: str, angle, distance, volumes, merge_counts):
    macro = macro_average_metrics(volumes)
    macro["predicted_instances"] = float(np.mean([
        np.unique(item["prediction"][item["prediction"] > 0]).size
        for item in volumes
    ]))
    macro["pca_merges"] = float(np.mean(merge_counts))
    macro["selection_score"] = _selection_score(macro)
    return {
        "setting": setting,
        "max_normal_angle_degrees": angle,
        "max_projection_distance": distance,
        **{key: float(macro[key]) for key in SUMMARY_FIELDS[3:]},
    }


@torch.inference_mode()
def run(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    model = load_inference_model(args.checkpoint, device, CFG)
    loader = build_c2r_dataloader("val", CFG, shuffle=False)
    evaluator = InstanceMetricEvaluator()
    grid = [(angle, distance) for angle in args.angles for distance in args.distances]
    per_setting = {("no_pca", None, None): []}
    merge_counts = {("no_pca", None, None): []}
    for angle, distance in grid:
        key = ("pca", angle, distance)
        per_setting[key] = []
        merge_counts[key] = []

    for index, batch in enumerate(loader, start=1):
        sample_id = str(batch["sample_id"][0])
        _, pre_pca, graph, _ = _predict_volume_graph(
            model, batch["binary"], device, CFG
        )
        ground_truth = batch["clean"][0]
        foreground = batch["clean_valid_mask"][0]
        pre_metrics = evaluator.evaluate(pre_pca, ground_truth, foreground)
        per_setting[("no_pca", None, None)].append({
            "sample_id": sample_id, "prediction": pre_pca, **pre_metrics,
        })
        merge_counts[("no_pca", None, None)].append(0.0)

        pre_node_labels = pre_pca.reshape(-1)[graph.linear_indices].astype(
            np.int32, copy=False
        )
        for angle, distance in grid:
            key = ("pca", angle, distance)
            config = CFG.with_updates(
                inference_pca_merge_max_normal_angle_degrees=float(angle),
                inference_pca_merge_max_centroid_normal_projection=float(distance),
            )
            merged_nodes, diagnostics = _merge_pca_aligned_clusters(
                graph, pre_node_labels, config
            )
            prediction = _volume_from_node_labels(graph, merged_nodes)
            metrics = evaluator.evaluate(prediction, ground_truth, foreground)
            per_setting[key].append({
                "sample_id": sample_id, "prediction": prediction, **metrics,
            })
            merge_counts[key].append(float(diagnostics["pca_merges"]))
        print(f"[{index:02d}/{len(loader):02d}] {sample_id}", flush=True)

    rows = []
    per_volume = {}
    for key, volumes in per_setting.items():
        mode, angle, distance = key
        label = "no_pca" if mode == "no_pca" else f"angle{angle:g}_distance{distance:g}"
        rows.append(_summarize(
            label, angle, distance, volumes, merge_counts[key]
        ))
        per_volume[label] = [
            {name: value for name, value in item.items() if name != "prediction"}
            for item in volumes
        ]
    rows.sort(key=lambda item: item["selection_score"], reverse=True)
    best_pca = max(
        (item for item in rows if item["setting"] != "no_pca"),
        key=lambda item: item["selection_score"],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "pca_sensitivity_validation.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "split": "val",
        "checkpoint": str(args.checkpoint.resolve()),
        "number_of_volumes": len(next(iter(per_setting.values()))),
        "angles_degrees": args.angles,
        "projection_distances_voxels": args.distances,
        "best_pca_setting": best_pca,
        "summary": rows,
        "per_volume": per_volume,
    }
    json_path = args.output_dir / "pca_sensitivity_validation.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print("csv:", csv_path)
    print("json:", json_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="hard0125验证集PCA夹角/投影距离参数敏感性实验"
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_CHECKPOINT.parent
    )
    parser.add_argument("--angles", type=float, nargs=3, default=[15, 25, 35])
    parser.add_argument("--distances", type=float, nargs=3, default=[2, 3, 4])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if any(value <= 0 or value >= 90 for value in args.angles):
        parser.error("夹角阈值必须位于(0, 90)度")
    if any(value <= 0 for value in args.distances):
        parser.error("投影距离阈值必须大于0")
    if not args.checkpoint.is_file():
        parser.error(f"找不到检查点：{args.checkpoint}")
    return args


if __name__ == "__main__":
    run(parse_args())

"""Export core-consensus or Hungarian-only tests and render every foreground voxel.

Reuse the core experiment's explicit MeanShift and the existing baseline-style
3D + XY/XZ/YZ renderer. No graph partition, PCA, or label modification is used.
"""
import argparse
import hashlib
import html
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

import dsr_baseline_core_consensus as core
from dsr_baseline_b1_b2 import load_best_model, resolve_device, set_global_seed
from dsr_config import CFG
from dsr_dataset import DSRVolumeDataset, build_dataloader
from dsr_predict import DSRInferenceEngine
from dsr_validate import write_json_atomic

# Reuse only drawing helpers; do not call the C2R graph/PCA inference entry point.
sys.path.append(str(CFG.project_root / "code" / "C2R_Consensus_FIS_Minimal"))
from visualize_predictions import color, save_panel


METRICS = ("ari", "ami", "homogeneity", "completeness", "hungarian_miou")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def experiment_spec(manifest):
    """Select the saved experiment, never silently reinterpret a checkpoint."""
    saved = manifest["experiment"]
    for spec, title in ((core.SPEC, "3D-UNet3+ (Core Consensus)"),
                        (core.HUNGARIAN_SPEC, "3D-UNet3+ (Hungarian Only)")):
        if saved["baseline_id"] == spec.baseline_id:
            if saved["pseudo_key"] != spec.pseudo_key:
                raise ValueError("Experiment baseline_id and pseudo_key disagree")
            return spec, title
    raise ValueError(f"Unsupported baseline: {saved['baseline_id']}")


def check_metrics(reference, exported):
    expected = [f"syn_{n:04d}" for n in range(200, 220)]
    for report in (reference, exported):
        if [row["sample_id"] for row in report["per_volume_metrics"]] != expected:
            raise ValueError("Expected exactly test syn_0200..syn_0219, in order")
    for original, actual in zip(reference["per_volume_metrics"], exported["per_volume_metrics"]):
        for key in METRICS:
            if not np.isclose(original[key], actual[key], rtol=0, atol=1e-10):
                raise ValueError(f"Re-export differs from tested result: {original['sample_id']} {key}")
    for key in METRICS:
        if not np.isclose(reference["macro_metrics"][key], exported["macro_metrics"][key], rtol=0, atol=1e-10):
            raise ValueError(f"Macro metric differs: {key}")


def render_case(output, sample, labels, foreground, dpi, run_name, method_title):
    selected = np.flatnonzero(foreground)
    if np.any(labels[~foreground] != 0):
        raise ValueError(f"{sample}: instance labels outside binary foreground")
    palette = {int(k): color(k) for k in np.unique(labels) if k > 0}
    palette[0] = (0.65, 0.65, 0.65)
    png = output / "figures" / f"{sample}.png"
    save_panel(png, sample, f"{run_name} / {method_title} + MeanShift", labels,
               foreground, palette, selected, dpi)

    z, y, x = np.unravel_index(selected, labels.shape)
    values = labels.ravel()[selected]
    figure = go.Figure()
    for label in np.unique(values):
        mask = values == label
        rgb = tuple(round(v * 255) for v in palette[int(label)])
        figure.add_trace(go.Scatter3d(
            x=x[mask].tolist(), y=y[mask].tolist(), z=z[mask].tolist(),
            mode="markers", marker=dict(size=1.7, color=f"rgb{rgb}"),
            name="Unassigned foreground" if label == 0 else f"Instance {int(label)}",
            hovertemplate="X=%{x}, Y=%{y}, Z=%{z}<extra>%{fullData.name}</extra>"))
    figure.update_layout(
        title=f"{run_name} | {sample} | {method_title} + MeanShift", height=750,
        scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2)),
                   xaxis=dict(title="X", range=[0, labels.shape[2] - 1]),
                   yaxis=dict(title="Y", range=[0, labels.shape[1] - 1]),
                   zaxis=dict(title="Z", range=[labels.shape[0] - 1, 0])))
    body = figure.to_html(full_html=False, include_plotlyjs="../plotly.min.js")
    body += (f"<p>All {len(selected):,} binary foreground voxels displayed. "
             "Gray: unassigned foreground. No additional clustering or PCA. "
             "Colors identify predicted instances, not semantic classes. "
             "Projections show the first foreground voxel from the low-index side; "
             "overlapping surfaces can be occluded.</p>"
             f'<a href="../figures/{sample}.png"><img width="100%" '
             f'src="../figures/{sample}.png"></a>')
    page = output / "interactive" / f"{sample}.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(f'<!doctype html><html><head><meta charset="utf-8">'
                    f'<title>{html.escape(run_name)} {sample}</title></head><body>{body}</body></html>',
                    encoding="utf-8")
    source = output / "test" / "predictions" / f"{sample}.dat"
    return dict(sample_id=sample, prediction=str(source),
                prediction_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                foreground_voxels=int(len(selected)), display_points=int(len(selected)),
                instances=int(len(palette) - 1),
                unassigned_foreground=int(np.count_nonzero(foreground & (labels == 0))),
                figure=str(png), interactive=str(page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path,
                        default=core.OUTPUT_ROOT / "core01" / "evaluation_after150_20261015")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    evaluation = args.evaluation_dir.resolve()
    output = args.output_dir.resolve() if args.output_dir else evaluation / "visualization"
    reference = read_json(evaluation / "test" / "test_summary.json")
    selection = read_json(evaluation / "bandwidth_selection.json")
    manifest = read_json(evaluation / "experiment_config.json")
    spec, method_title = experiment_spec(manifest)
    run_name = Path(manifest["output_directory"]).name
    checkpoint = Path(reference["checkpoint"])
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != reference["checkpoint_sha256"] or digest != selection["checkpoint_sha256"]:
        raise ValueError("Checkpoint no longer matches the completed test")
    if selection["selection_split"] != "val" or selection["test_set_was_used"]:
        raise ValueError("Expected validation-only bandwidth selection")
    if reference["mean_shift_bandwidth"] != selection["selected_bandwidth"]:
        raise ValueError("Bandwidth differs from completed test")
    if manifest["clustering_backend"] != "mean_shift" or manifest["postprocess_refinement_enabled"]:
        raise ValueError("Not a pure MeanShift experiment")
    current = json.loads(json.dumps(asdict(CFG), default=str))
    for key in ("data_root", "split_manifest_name", "volume_shape", "input_channels",
                "embedding_dim", "group_norm_groups", "use_amp", "mean_shift_max_fit_points",
                "mean_shift_assignment_chunk", "mean_shift_spatial_bin_size"):
        if current[key] != manifest["shared_dsr_configuration"][key]:
            raise ValueError(f"Evaluation setting changed: {key}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refuse to overwrite nonempty visualization directory: {output}")
    dataset = DSRVolumeDataset("test", validate_files=True)
    if [r["sample_id"] for r in dataset.records] != [f"syn_{n:04d}" for n in range(200, 220)]:
        raise ValueError("Incorrect test split")
    seed = int(manifest["seed"])
    set_global_seed(seed)
    device = resolve_device(args.device)
    model, saved = load_best_model(spec, checkpoint, device)
    if int(saved["epoch"]) != reference["checkpoint_epoch"]:
        raise ValueError("Checkpoint epoch mismatch")
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                      checkpoint_epoch=int(saved["epoch"]),
                      baseline_id=spec.baseline_id, run_name=run_name, method_title=method_title,
                      reference_test_summary=str(evaluation / "test" / "test_summary.json"),
                      mean_shift_bandwidth=selection["selected_bandwidth"], seed=seed,
                      partition_backend="mean_shift", refinement_enabled=False,
                      additional_postprocessing="none", max_display_points=0,
                      axes="array[Z,Y,X]", status="exporting")
    write_json_atomic(output / "visualization_index.json", provenance)
    engine = DSRInferenceEngine(
        model=model, device=device, clusterer=core.make_clusterer(selection["selected_bandwidth"], seed),
        checkpoint_epoch=int(saved["epoch"]), checkpoint_path=checkpoint, use_amp=CFG.use_amp)
    exported = engine.evaluate_loader(build_dataloader("test", shuffle=False), "test", output / "test")
    check_metrics(reference, exported)
    print("Predictions exported; all per-volume metrics match the completed test.", flush=True)
    (output / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    rows, volumes = [], []
    for index in range(len(dataset)):
        item = dataset[index]
        sample = item["sample_id"]
        path = output / "test" / "predictions" / f"{sample}.dat"
        values = np.fromfile(path, dtype=np.float32)
        if values.size != int(np.prod(CFG.volume_shape)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid prediction volume: {path}")
        if np.any(values < 0) or not np.allclose(values, np.rint(values), rtol=0, atol=1e-4):
            raise ValueError(f"Noninteger instance labels: {path}")
        labels = np.rint(values).astype(np.int32).reshape(CFG.volume_shape)
        record = render_case(output, sample, labels, item["foreground_mask"].numpy().astype(bool),
                             args.dpi, run_name, method_title)
        volumes.append(record)
        metrics = exported["per_volume_metrics"][index]
        cells = "".join(f"<td>{metrics[k]:.6f}</td>" for k in METRICS)
        rows.append(f'<tr><td>{html.escape(sample)}</td>{cells}'
                    f'<td><a href="interactive/{sample}.html">Interactive 3D</a></td>'
                    f'<td><a href="figures/{sample}.png">3D + XY/XZ/YZ</a></td></tr>')
        print(f"[{index + 1:02d}/20] {sample}: {record['display_points']:,} full foreground points", flush=True)
    headings = "".join(f"<th>{key}</th>" for key in METRICS)
    page = (f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(run_name)} test visualization</title>'
            '<style>body{font-family:Arial;margin:30px}td,th{padding:8px;border:1px solid #ddd}'
            'table{border-collapse:collapse}</style></head><body>'
            f'<h1>{html.escape(run_name)}: {html.escape(method_title)}</h1><p>Best checkpoint epoch {saved["epoch"]}; '
            f'MeanShift bandwidth {selection["selected_bandwidth"]}. All 20 test volumes; '
            'all binary foreground voxels displayed; no extra PCA or refinement.</p>'
            f'<table><tr><th>Sample</th>{headings}<th>Interactive</th><th>Figure</th></tr>'
            + "".join(rows) + '</table></body></html>')
    (output / "index.html").write_text(page, encoding="utf-8")
    provenance.update(status="complete", metrics_match_reference_test=True,
                      macro_metrics=exported["macro_metrics"], volumes=volumes)
    write_json_atomic(output / "visualization_index.json", provenance)
    print(f"DONE: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()

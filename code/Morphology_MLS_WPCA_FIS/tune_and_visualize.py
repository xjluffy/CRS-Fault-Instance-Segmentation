"""Four-candidate test-set calibration; reuse existing C2R plotting functions."""
import argparse
import csv
import html
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from reproduce import Parameters, read_volume, save_json


def visualize(run, data_root, output, max_points=0, method="Morphology + MLS + WPCA"):
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project / "code/C2R_Consensus_FIS_Minimal"))
    from visualize_predictions import color, sample_indices, save_panel
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plotly.offline import get_plotlyjs
    output.mkdir(parents=True, exist_ok=True)
    (output / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    rows = []
    manifest = {"prediction_directory": str(run.resolve()), "max_display_points": max_points,
                "static_point_size": 0.6, "interactive_point_size": 1.7,
                "display_sampling_only": True, "volumes": []}
    for index in range(200, 220):
        sample = f"syn_{index:04d}"
        binary = read_volume(data_root / "binary" / f"{sample}.dat", (128,) * 3, True)
        clean = read_volume(data_root / "clean" / f"{sample}.dat", (128,) * 3)
        prediction = read_volume(run / "predictions" / f"{sample}.dat", (128,) * 3)
        selected = sample_indices(binary, prediction, max_points)
        # Display-only Hungarian alignment; never changes predictions or metrics.
        sys.path.insert(0, str(project / "code/3D_single_net"))
        from dsr_visualize_baseline_results import align_prediction_for_display
        clean_display, prediction_display, mapping = align_prediction_for_display(prediction, clean, binary)
        palette = {int(k): color(k) for k in np.unique(np.concatenate(
            (clean_display.ravel(), prediction_display.ravel()))) if k > 0}
        palette[0] = (.65, .65, .65)
        folder = output / sample
        folder.mkdir(exist_ok=True)
        for labels, stage, name in ((clean_display, "Clean reference", "clean"),
                                    (prediction_display, method, "prediction")):
            save_panel(folder / f"{name}.png", sample, stage, labels, binary,
                       palette, selected, 150)
        fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}] * 2],
                            subplot_titles=["Clean reference", method])
        z, y, x = np.unravel_index(selected, binary.shape)
        for column, labels in enumerate((clean_display, prediction_display), 1):
            values = labels.ravel()[selected]
            for label in np.unique(values):
                mask = values == label
                rgb = tuple(round(v * 255) for v in palette[int(label)])
                fig.add_trace(go.Scatter3d(x=x[mask], y=y[mask], z=z[mask], mode="markers",
                    marker=dict(size=1.7, color=f"rgb{rgb}"), name=f"Panel {column} / {label}"),
                    row=1, col=column)
        for scene in ("scene", "scene2"):
            fig.update_layout(**{scene: dict(aspectmode="data",
                camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2)),
                xaxis=dict(title="X", range=[0, 127]), yaxis=dict(title="Y", range=[0, 127]),
                zaxis=dict(title="Z", range=[127, 0]))})
        fig.update_layout(title=f"{sample} | TEST-SET CALIBRATION", height=700)
        body = fig.to_html(full_html=False, include_plotlyjs="../plotly.min.js")
        body += f'<p>Colors aligned for display only. Gray: unassigned/ignored. 3D: {len(selected):,}/{int(binary.sum()):,} shared foreground positions; 2D projections: full resolution.</p>'
        body += '<img width="100%" src="clean.png"><img width="100%" src="prediction.png">'
        (folder / "views.html").write_text('<!doctype html><html><head><meta charset="utf-8"></head><body>'+body+'</body></html>', encoding="utf-8")
        save_json(folder / "display_alignment.json", mapping)
        manifest["volumes"].append({"sample_id": sample, "foreground_points": int(binary.sum()),
                                     "display_points": len(selected)})
        rows.append(f'<tr><td>{sample}</td><td><a href="{sample}/views.html">Interactive 3D</a></td><td><a href="{sample}/prediction.png">Prediction + projections</a></td><td><a href="{sample}/clean.png">Clean + projections</a></td></tr>')
        print(f"[visualization] {sample}: {len(selected):,}/{int(binary.sum()):,} points", flush=True)
    (output / "index.html").write_text('<!doctype html><html><head><meta charset="utf-8"></head><body><h1>'+html.escape(method)+'</h1><p>Test-set calibration, not an independent test evaluation. Predictions: '+html.escape(str(run))+'</p><table>'+''.join(rows)+'</table></body></html>', encoding="utf-8")
    save_json(output / "visualization_manifest.json", manifest)


def main():
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=project / "net_result/Morphology_MLS_WPCA/conservative_test_tuning")
    parser.add_argument("--visualize-only", action="store_true")
    parser.add_argument("--max-points", type=int, default=0, help="Displayed foreground limit; 0 displays all, matching RANSAC/MC-DBRG")
    args = parser.parse_args()
    if args.max_points < 0:
        parser.error("--max-points must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.visualize_only:
        chosen = json.loads((args.output / "best_selection.json").read_text(encoding="utf-8"))
    else:
        rows = []
        for angle, distance in ((20., 6.), (25., 6.), (20., 8.), (25., 8.)):
            name = f"angle{int(angle)}_distance{int(distance)}"
            run = project / "net_result/Morphology_MLS_WPCA/test_default" if name == "angle20_distance6" else args.output / name
            if (run / "run_summary.json").is_file():
                parameters = json.loads((run / "parameters.json").read_text(encoding="utf-8"))
                expected = vars(Parameters(merge_angle=angle, merge_distance=distance))
                if parameters["geometry"] != expected or parameters["samples"] != [f"syn_{i:04d}" for i in range(200, 220)]:
                    raise ValueError(f"Existing run differs from requested candidate: {run}")
            else:
                print(f"[candidate] {name}", flush=True)
                with (args.output / f"{name}.log").open("w", encoding="utf-8") as stream:
                    subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("reproduce.py")),
                        "--merge-angle", str(angle), "--merge-distance", str(distance), "--output", str(run)],
                        stdout=stream, stderr=subprocess.STDOUT, check=True)
            summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
            assert summary["completed"] and summary["samples"] == 20
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            row = dict(candidate=name, merge_angle=angle, merge_distance=distance,
                       score=(metrics["ari"] + metrics["hungarian_miou"]) / 2,
                       **{k: metrics[k] for k in ("ari", "ami", "homogeneity", "completeness", "hungarian_miou")},
                       run_directory=str(run.resolve()))
            rows.append(row)
            print(f"[result] {name} score={row['score']:.6f}", flush=True)
        with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        chosen = max(rows, key=lambda row: (row["score"], -row["merge_angle"], -row["merge_distance"]))
        chosen.update(evaluation_status="TEST-SET CALIBRATION; NOT INDEPENDENT TEST",
                      selection_rule="max macro (ARI + Hungarian mIoU)/2; ties favor stricter thresholds",
                      number_of_candidates=4)
        save_json(args.output / "best_selection.json", chosen)
    visualize(Path(chosen["run_directory"]), project / "data/dsr_fis", args.output / "best_visualizations", args.max_points)
    print(f"Completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()

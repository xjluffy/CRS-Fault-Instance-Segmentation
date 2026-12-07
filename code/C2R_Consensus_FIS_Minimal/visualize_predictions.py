"""Export checkpoint binary inputs and pre/post-PCA instances: 3D + XY/XZ/YZ."""
from __future__ import annotations

import argparse
import colorsys
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
import torch

from consensus_config import CFG
from c2r_data import build_c2r_dataloader
from c2r_infer import _predict_volume_graph, load_inference_model, _torch_load


def color(label):
    return colorsys.hsv_to_rgb((int(label) * 0.61803398875) % 1, 0.72, 0.85)


def projection(labels, foreground, axis):
    """First foreground voxel from the low-index side; never max(instance ID)."""
    visible = foreground.any(axis=axis)
    depth = foreground.argmax(axis=axis)
    values = np.take_along_axis(labels, np.expand_dims(depth, axis), axis=axis).squeeze(axis)
    return values, visible


def sample_indices(foreground, pre, maximum):
    rng = np.random.default_rng(2026)
    indices = np.flatnonzero(foreground)
    if maximum == 0 or len(indices) <= maximum:
        return indices
    # Preserve small fragments; same displayed positions for all three stages.
    chosen = []
    labels = pre.ravel()[indices]
    ids = np.unique(labels)
    minimum = min(30, max(1, maximum // max(len(ids), 1)))
    for label in ids:
        group = indices[labels == label]
        chosen.extend(rng.choice(group, min(minimum, len(group)), replace=False).tolist())
    chosen = np.asarray(chosen, dtype=np.int64)
    remaining = np.setdiff1d(indices, chosen, assume_unique=True)
    extra = rng.choice(remaining, max(0, maximum - len(chosen)), replace=False)
    return np.sort(np.concatenate((chosen, extra)))


def palettes(pre, post):
    before = {int(k): color(k) for k in np.unique(pre) if k > 0}
    after, mapping = {}, {}
    for k in np.unique(post):
        if k <= 0:
            continue
        labels, counts = np.unique(pre[post == k], return_counts=True)
        positive = labels > 0
        parent = int(labels[positive][np.argmax(counts[positive])]) if positive.any() else int(k)
        after[int(k)] = before.get(parent, color(k))
        mapping[int(k)] = {int(a): int(b) for a, b in zip(labels, counts)}
    for palette in (before, after):
        palette[0] = (0.65, 0.65, 0.65)
    return before, after, mapping


def rgb(values, visible, palette):
    result = np.ones((*values.shape, 3), dtype=np.float32)
    for label in np.unique(values[visible]):
        result[visible & (values == label)] = palette[int(label)]
    return result


def save_panel(path, sample, stage, labels, foreground, palette, selected, dpi):
    # Array order: [D,H,W] = [Z,Y,X]. Do not assign unverified geological axes.
    z, y, x = np.unravel_index(selected, labels.shape)
    values = labels.ravel()[selected]
    colors = np.array([palette[int(k)] for k in values])
    fig = plt.figure(figsize=(16, 4.9), layout="constrained")
    grid = fig.add_gridspec(1, 4, wspace=0.15)
    ax = fig.add_subplot(grid[0, 0], projection="3d")
    ax.scatter(x, y, z, c=colors, s=0.6, alpha=1, depthshade=False, linewidths=0, rasterized=True)
    ax.view_init(elev=22, azim=-58)
    ax.set(xlabel="X", ylabel="Y", zlabel="Z",
           xlim=(0, labels.shape[2]-1), ylim=(0, labels.shape[1]-1), zlim=(labels.shape[0]-1, 0))
    ax.set_box_aspect((labels.shape[2], labels.shape[1], labels.shape[0]))
    ax.tick_params(labelsize=8, pad=0)
    ax.zaxis.labelpad = 0
    ax.set_title("3D view")
    for column, (axis, title, xlabel, ylabel) in enumerate(
        ((0, "XY projection (along Z)", "X", "Y"),
         (1, "XZ projection (along Y)", "X", "Z"),
         (2, "YZ projection (along X)", "Y", "Z")), 1
    ):
        image, mask = projection(labels, foreground, axis)
        panel = fig.add_subplot(grid[0, column])
        panel.imshow(rgb(image, mask, palette), origin="upper", interpolation="nearest")
        panel.set(title=title, xlabel=xlabel + " (voxel)", ylabel=ylabel + " (voxel)")
    count = len(np.unique(labels[labels > 0]))
    fig.suptitle(f"{sample} | {stage} | {'foreground' if stage == 'Binary input' else str(count) + ' instances'}", fontsize=16)
    fig.supxlabel(f"3D: {len(selected):,}/{int(foreground.sum()):,} foreground voxels | 2D: full-resolution first-hit projection | gray: unassigned foreground", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def interactive(path, sample, volumes, foreground, maps, selected):
    titles = ("Binary input", "Before PCA", "After PCA")
    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}]*3], subplot_titles=titles)
    z, y, x = np.unravel_index(selected, foreground.shape)
    for column, (volume, palette) in enumerate(zip(volumes, maps), 1):
        values = volume.ravel()[selected]
        for label in np.unique(values):
            mask = values == label
            c = tuple(round(v * 255) for v in palette[int(label)])
            fig.add_trace(go.Scatter3d(
                x=x[mask].tolist(), y=y[mask].tolist(), z=z[mask].tolist(), mode="markers",
                marker=dict(size=1.7, color=f"rgb{c}", opacity=1),
                name=f"{titles[column-1]} / {'unassigned' if label == 0 else int(label)}",
                hovertemplate="X=%{x}, Y=%{y}, Z=%{z}<extra>%{fullData.name}</extra>",
            ), row=1, col=column)
    for n in range(1, 4):
        fig.update_layout(**{("scene" if n == 1 else f"scene{n}"): dict(
            aspectmode="data", camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2)),
            xaxis=dict(title="X", range=[0, foreground.shape[2]-1]),
            yaxis=dict(title="Y", range=[0, foreground.shape[1]-1]),
            zaxis=dict(title="Z", range=[foreground.shape[0]-1, 0]))})
    fig.update_layout(title=f"{sample}: binary / before PCA / after PCA", height=700,
                      margin=dict(l=0, r=0, t=60, b=10), legend=dict(font=dict(size=10)))
    sync = """
    const gd = document.getElementById('{plot_id}'); let busy=false;
    gd.on('plotly_relayout', event => {
      if(busy) return;
      const key=Object.keys(event).find(k=>/^scene[23]?\\.camera$/.test(k));
      if(!key) return; busy=true;
      const update={}; ['scene','scene2','scene3'].forEach(s=>update[s+'.camera']=event[key]);
      Plotly.relayout(gd,update).then(()=>busy=false,()=>busy=false);
    });
    """
    body = fig.to_html(full_html=False, include_plotlyjs="../../plotly.min.js", post_script=sync)
    figures = ((f"../../binary/{path.parent.parent.name}/{sample}.png", "Binary input"),
               ("pre_pca.png", "Before PCA"), ("post_pca.png", "After PCA"))
    body += '<p>Drag to rotate; wheel to zoom; click legend entries to hide clusters. 3D uses shared foreground positions. 2D uses all voxels; overlapping clusters are occluded from the low-index viewing side. Post-PCA colors follow the largest contributing pre-PCA fragment.</p>'
    body += ''.join(f'<h2>{title}</h2><a href="{src}"><img width="100%" src="{src}"></a>' for src, title in figures)
    path.write_text('<!doctype html><html><head><meta charset="utf-8"><title>'+sample+'</title></head><body>'+body+'</body></html>', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CFG.output_root / "runs/hard0125/best_model.pth")
    parser.add_argument("--output", type=Path, default=CFG.output_root / "runs/hard0125/visualizations_20260924_pca15_4")
    parser.add_argument("--splits", nargs="+", choices=("val", "test"), default=["val", "test"])
    parser.add_argument("--pca-angle", type=float, default=15)
    parser.add_argument("--pca-distance", type=float, default=4)
    parser.add_argument("--max-points", type=int, default=0, help="Maximum displayed foreground points; 0 (default) displays all points")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--render-only", action="store_true", help="Use this output directory's saved volumes, without inference")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.max_points < 0 or args.dpi <= 0 or args.limit < 0:
        parser.error("Invalid point limit, DPI or volume limit")
    config = CFG.with_updates(inference_pca_merge_max_normal_angle_degrees=args.pca_angle,
                              inference_pca_merge_max_centroid_normal_projection=args.pca_distance)
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    saved = _torch_load(args.checkpoint, torch.device("cpu"))
    if saved["config"]["consensus_design_version"] != config.consensus_design_version:
        raise RuntimeError("Checkpoint design mismatch")
    epoch = int(saved["epoch"])
    saved_config = saved["config"]
    run_name = args.checkpoint.parent.name
    del saved
    manifest = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
                    checkpoint_epoch=epoch, run_name=run_name, checkpoint_config=saved_config,
                    pca_angle=args.pca_angle, pca_distance=args.pca_distance,
                    max_display_points=args.max_points, axes="array[Z,Y,X]", projection="first foreground from low index",
                    inference_config=json.loads(json.dumps(config.as_serializable_dict())), volumes=[])
    args.output.mkdir(parents=True, exist_ok=True)
    previous = args.output / "manifest.json"
    if previous.exists():
        old = json.loads(previous.read_text(encoding="utf-8"))
        for key in ("checkpoint_sha256", "pca_angle", "pca_distance", "inference_config"):
            if old[key] != manifest[key]:
                raise RuntimeError(f"Output provenance differs: {key}; use a new output directory")
    (args.output / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    model = None if args.render_only else load_inference_model(args.checkpoint, torch.device(args.device), config)
    index_rows = []
    for split in args.splits:
        for number, batch in enumerate(build_c2r_dataloader(split, config, shuffle=False), 1):
            sample = str(batch["sample_id"][0])
            folder = args.output / split / sample
            folder.mkdir(parents=True, exist_ok=True)
            archive = folder / "volumes.npz"
            binary = batch["binary"][0, 0].numpy().astype(np.uint8)
            if args.render_only:
                with np.load(archive) as data:
                    assert np.array_equal(binary, data["binary"])
                    pre, post = data["pre_pca"], data["post_pca"]
            else:
                with torch.inference_mode():
                    post, pre, _, _ = _predict_volume_graph(model, batch["binary"], torch.device(args.device), config)
                np.savez_compressed(archive, binary=binary, pre_pca=pre.astype(np.int32), post_pca=post.astype(np.int32))
            foreground = binary > 0
            for labels in (pre, post):
                assert labels.shape == binary.shape and np.all(np.isfinite(labels))
                assert np.all(labels >= 0) and np.all(labels == np.floor(labels))
                assert not np.any(labels[~foreground])
            before_map, after_map, mapping = palettes(pre, post)
            input_map = {0: (0.65, 0.65, 0.65), 1: (0.17, 0.23, 0.31)}
            selected = sample_indices(foreground, pre, args.max_points)
            paths = (args.output / "binary" / split / f"{sample}.png", folder / "pre_pca.png", folder / "post_pca.png")
            for labels, palette, path, stage in zip((binary, pre, post), (input_map, before_map, after_map), paths,
                                                    ("Binary input", "Before PCA", "After PCA")):
                save_panel(path, sample, stage, labels, foreground, palette, selected, args.dpi)
            interactive(folder / "views.html", sample, (binary, pre, post), foreground,
                        (input_map, before_map, after_map), selected)
            entry = dict(split=split, sample_id=sample, foreground_voxels=int(foreground.sum()),
                         display_points=len(selected), pre_instances=len(before_map)-1, post_instances=len(after_map)-1,
                         pre_unassigned=int(np.count_nonzero(foreground & (pre == 0))),
                         post_unassigned=int(np.count_nonzero(foreground & (post == 0))),
                         post_to_pre_voxel_counts=mapping, colors_pre=before_map, colors_post=after_map)
            (folder / "metadata.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
            manifest["volumes"].append(entry)
            previous.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            index_rows.append(f'<tr><td>{split}</td><td><a href="{split}/{sample}/views.html">{sample} — interactive 3D + all projections</a></td>'
                              f'<td><a href="binary/{split}/{sample}.png">binary</a></td><td><a href="{split}/{sample}/pre_pca.png">before PCA ({entry["pre_instances"]})</a></td>'
                              f'<td><a href="{split}/{sample}/post_pca.png">after PCA ({entry["post_instances"]})</a></td></tr>')
            print(f"[{split} {number:02d}] {sample}: {entry['pre_instances']} -> {entry['post_instances']} instances", flush=True)
            if args.limit and number >= args.limit:
                break
    (args.output / "index.html").write_text(f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(run_name)} visualization</title>'
        '<style>body{font:16px Arial;margin:30px}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}a{color:#1657a0}</style></head><body>'
        f'<h1>{html.escape(run_name)} — checkpoint epoch {epoch}</h1><p>PCA: {args.pca_angle} degrees / {args.pca_distance} voxels. '
        '3D views rotate and share the camera. XY/XZ/YZ projections use all voxels. Coordinates are voxel indices, not physical units.</p>'
        '<p>Within each stage, clusters have distinct colors. A merged cluster inherits its largest pre-PCA fragment color; detailed correspondence is in metadata.json. Gray denotes unassigned input foreground.</p>'
        '<table><tr><th>Split</th><th>Volume</th><th>Input</th><th>Before PCA</th><th>After PCA</th></tr>'
        + ''.join(index_rows) + '</table></body></html>', encoding="utf-8")
    print(f"DONE: {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()

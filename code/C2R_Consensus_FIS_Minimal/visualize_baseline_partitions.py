"""Render saved 3D-UNet3+/MeanShift predictions and geometric partitions, without modifying labels."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from visualize_predictions import color, save_panel

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    'B1_pseudo_a': 'DSR_B1_B2/B1_pseudo_a/seed_2025_lr_0p0003_wd_1em05',
    'B2_pseudo_b': 'DSR_B1_B2/B2_pseudo_b/seed_2025_lr_0p0003_wd_1em05',
    'BF_pseudo_ab_joint': 'DSR_SIMPLE_FUSION/BF_pseudo_ab_joint/BF_joint_s2025',
}


def read_volume(path):
    values = np.fromfile(path, dtype=np.float32)
    if values.size != 128**3 or not np.isfinite(values).all():
        raise ValueError(f'Invalid volume: {path}')
    return values.reshape(128, 128, 128)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'net_result/baseline_test_visualizations_20260924')
    parser.add_argument('--clean-only', action='store_true', help='Render manually revised clean ground truth only')
    args = parser.parse_args()
    sources = {}
    for name, relative in ({} if args.clean_only else RUNS).items():
        run = ROOT/'net_result'/relative
        provenance = json.loads((run/'visualization/visualization_index.json').read_text(encoding='utf-8'))
        sources[name] = (run/'visualization/test/predictions', '3D-UNet3+ + MeanShift', {
            'checkpoint': provenance['checkpoint'], 'mean_shift_bandwidth': provenance['mean_shift_bandwidth'],
            'original_visualization_index': str(run/'visualization/visualization_index.json')})
    if args.clean_only:
        sources['Ground_Truth_clean'] = (ROOT/'data/dsr_fis/clean', 'Manually revised Ground Truth',
            {'label_zero_on_foreground': 'unlabeled/ignored; not a valid instance'})
    else:
        sources['RANSAC_pseudo_a'] = (ROOT/'data/dsr_fis/pseudo_a', 'RANSAC', {})
        sources['MC-DBRG_pseudo_b'] = (ROOT/'data/dsr_fis/pseudo_b', 'MC-DBRG', {})
    ids = [f'syn_{i:04d}' for i in range(200, 220)]
    # Check all sources before exporting any figures.
    for directory, _, _ in sources.values():
        for sample in ids:
            if not (directory/f'{sample}.dat').is_file():
                raise FileNotFoundError(directory/f'{sample}.dat')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'plotly.min.js').write_text(get_plotlyjs(), encoding='utf-8')
    overview = []
    for name, (directory, method, provenance) in sources.items():
        destination = args.output/name
        destination.mkdir(exist_ok=True)
        manifest = dict(name=name, method=method, source=str(directory), split='test',
                        additional_postprocessing='none', max_display_points=0, axes='array[Z,Y,X]',
                        projection='first foreground from low index', provenance=provenance, volumes=[])
        rows = []
        for sample in ids:
            source = directory/f'{sample}.dat'
            original = read_volume(source)
            if np.any(original < 0) or not np.allclose(original, np.rint(original), atol=1e-4, rtol=0):
                raise ValueError(f'Invalid instance labels: {source}')
            labels = np.rint(original).astype(np.int32)
            foreground = read_volume(ROOT/'data/dsr_fis/binary'/f'{sample}.dat') > 0.5
            if np.any(labels[~foreground] > 0):
                raise ValueError(f'Labels outside input foreground: {source}')
            selected = np.flatnonzero(foreground)
            palette = {int(k): color(k) for k in np.unique(labels) if k > 0}
            palette[0] = (0.65, 0.65, 0.65)
            save_panel(destination/f'{sample}.png', sample, name, labels, foreground, palette, selected, 150)
            z, y, x = np.unravel_index(selected, labels.shape)
            values = labels.ravel()[selected]
            fig = go.Figure()
            for label in np.unique(values):
                mask = values == label
                rgb = tuple(round(v*255) for v in palette[int(label)])
                fig.add_trace(go.Scatter3d(x=x[mask].tolist(), y=y[mask].tolist(), z=z[mask].tolist(),
                    mode='markers', marker=dict(size=1.7, color=f'rgb{rgb}'),
                    name='Unassigned foreground' if label == 0 else f'Instance {label}',
                    hovertemplate='X=%{x}, Y=%{y}, Z=%{z}<extra>%{fullData.name}</extra>'))
            fig.update_layout(title=f'{name} | {sample} | {method}', height=750,
                scene=dict(aspectmode='data', camera=dict(eye=dict(x=1.5,y=-1.5,z=1.2)),
                    xaxis=dict(title='X',range=[0,127]), yaxis=dict(title='Y',range=[0,127]),
                    zaxis=dict(title='Z',range=[127,0])))
            body = fig.to_html(full_html=False, include_plotlyjs='../plotly.min.js')
            body += f'<p>All {len(selected):,} input foreground voxels displayed. Gray: unassigned foreground. No extra clustering or PCA. Projections show the first foreground voxel from the low-index side; hidden instances may be occluded.</p><img width="100%" src="{sample}.png">'
            (destination/f'{sample}.html').write_text(f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(name)} {sample}</title></head><body>{body}</body></html>', encoding='utf-8')
            manifest['volumes'].append(dict(sample_id=sample, source=str(source),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                foreground_voxels=len(selected), display_points=len(selected), instances=len(palette)-1,
                unassigned_foreground=int(np.count_nonzero(foreground & (labels==0)))))
            rows.append(f'<tr><td>{sample}</td><td><a href="{sample}.html">Interactive 3D</a></td><td><a href="{sample}.png">3D + XY/XZ/YZ</a></td></tr>')
            print(f'{name} {sample}: {len(palette)-1} instances, {len(selected)} points', flush=True)
        (destination/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        (destination/'index.html').write_text(f'<!doctype html><html><head><meta charset="utf-8"></head><body><h1>{name}</h1><p>{method}; saved original partitions; no additional PCA; all foreground points.</p><table>'+''.join(rows)+'</table></body></html>',encoding='utf-8')
        overview.append(f'<li><a href="{name}/index.html">{name} — {method} (20 test volumes)</a></li>')
    heading = 'Manually revised Ground Truth (clean)' if args.clean_only else 'Test segmentation: B1 / B2 / BF / RANSAC / MC-DBRG'
    note = 'Gray input foreground with clean=0 is unlabeled/ignored, not a valid instance.' if args.clean_only else 'pseudo_a = RANSAC; pseudo_b = MC-DBRG.'
    (args.output/'index.html').write_text(f'<!doctype html><html><head><meta charset="utf-8"></head><body><h1>{heading}</h1><p>syn_0200–syn_0219; full foreground; no extra postprocessing. Colors are independent between methods and samples. {note}</p><ul>'+''.join(overview)+'</ul></body></html>',encoding='utf-8')
    print(f'DONE: {args.output / "index.html"}',flush=True)


if __name__ == '__main__':
    main()

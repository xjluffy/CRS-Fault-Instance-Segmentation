"""Compose nine saved partitions, each with a 3D view and three seismic slices.

The default preset preserves the previous nine-method comparison.  Select
``--preset core-comparison`` for the Hungarian-only/core-consensus comparison.
This program only reads saved predictions; it never runs a segmentation model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.text import Text
import numpy as np

import visualize_seismic_instances as visual
from visualize_seismic_test_batch import instance_volume, original_display_alignment

RESULTS = visual.ROOT/'net_result/seismic_test_visualizations_20261009'
METHODS = [
    ('Ground_Truth_clean', 'Ground Truth'),
    ('MC-DBRG_pseudo_b', 'MC-DBRG'),
    ('RANSAC_pseudo_a', 'RG-RANSAC'),
    ('Seed_RANSAC_MLS__retune_oversegmentation', 'RANSAC-MLS'),
    ('Morphology_MLS_WPCA__conservative_test_tuning', 'MLS-WPCA'),
    ('B1_pseudo_a', '3D-UNet3+ (A)'),
    ('B2_pseudo_b', '3D-UNet3+ (B)'),
    ('BF_pseudo_ab_joint', '3D-UNet3+ (A/B)'),
    ('hard0125', 'Ours'),
]
CORE_METHODS = [
    ('Ground_Truth_clean', 'Ground Truth'),
    ('Seed_RANSAC_MLS__retune_oversegmentation', 'RANSAC-MLS'),
    ('RANSAC_pseudo_a', 'RG-RANSAC'),
    ('MC-DBRG_pseudo_b', 'MC-DBRG'),
    ('B1_pseudo_a', '3D-UNet3+ (A)'),
    ('B2_pseudo_b', '3D-UNet3+ (B)'),
    ('DSR_HUNGARIAN_ONLY', '3D-UNet3+ (Hungarian Only)'),
    ('DSR_CORE_CONSENSUS', '3D-UNet3+ (Core Consensus)'),
    ('hard0125', 'CRS (Core Consensus)'),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_partition(group, sample, foreground, results_dir=RESULTS):
    metadata = Path(results_dir)/group/'test'/sample/'seismic_metadata.json'
    meta = json.loads(metadata.read_text(encoding='utf-8'))
    source = Path(meta['saved_prediction_file'])
    if digest(source) != meta['saved_prediction_sha256']:
        raise ValueError(f'Saved source changed: {source}')
    key = 'post_pca' if group == 'hard0125' else 'prediction'
    if source.suffix == '.npz':
        with np.load(source) as archive:
            assert np.array_equal(archive['binary'] > 0, foreground)
            labels = archive[key].copy()
    else:
        labels = instance_volume(source, foreground)
        if meta['display_alignment_only']:
            clean = instance_volume(visual.ROOT/'data/dsr_fis/clean'/f'{sample}.dat', foreground)
            alignment_path = Path(meta['original_manifest']).parent/sample/'display_alignment.json'
            _, labels = original_display_alignment(clean, labels,
                        json.loads(alignment_path.read_text(encoding='utf-8')))
    for path, value in meta['additional_source_hashes'].items():
        assert digest(path) == value
    palette = {int(label): tuple(rgb) for label, rgb in meta['colors'][key].items()}
    assert int(np.count_nonzero(foreground)) == meta['displayed_foreground_points']
    assert labels.shape == foreground.shape and not labels[~foreground].any()
    assert len(np.unique(labels[labels > 0])) == meta['instance_counts'][key]
    assert set(np.unique(labels[foreground])).issubset(palette)
    return labels, palette, dict(group=group, stage=key, source=str(source),
                                source_sha256=meta['saved_prediction_sha256'],
                                visualization_metadata=str(metadata),
                                instance_count=meta['instance_counts'][key],
                                display_palette=palette,
                                seismic_sha256=meta['seismic_sha256'],
                                slice_indices=meta['slice_indices'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-id', default='syn_0207')
    parser.add_argument('--dpi', type=int, default=600)
    parser.add_argument('--preset', choices=('original', 'core-comparison'), default='original',
                        help='Keep the original methods or compare Hungarian-only and core consensus.')
    parser.add_argument('--results-dir', type=Path, default=RESULTS,
                        help='Directory containing the per-method seismic visualizations.')
    parser.add_argument('--output', type=Path,
                        help='Output stem (or a .png/.pdf path); writes PNG, PDF and JSON together.')
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error('--dpi must be positive')
    core_comparison = args.preset == 'core-comparison'
    methods = CORE_METHODS if core_comparison else METHODS
    visual.configure_fonts()
    plt.rcParams.update({'font.size': 6.5, 'axes.labelsize': 6.0,
                         'axes.titlesize': 6.5, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5})
    sample = args.sample_id
    foreground = visual.read_float_volume(visual.ROOT/'data/dsr_fis/binary'/f'{sample}.dat', (128,128,128)) > .5
    seismic, alignment = visual.resolve_seismic(visual.ROOT/'data', sample, foreground)
    selected = np.flatnonzero(foreground)
    xyz = (0, 0, 0)
    sections = visual.extract_planes(seismic, xyz)
    masks = visual.extract_planes(foreground, xyz)
    background, coordinates, _, _ = visual.background_geometry(seismic, 0)
    vlim = float(np.percentile(np.abs(seismic), 99))
    norm = colors.Normalize(-vlim, vlim, clip=True)
    width, height = 173.8, 210.0
    fig = plt.figure(figsize=(width/25.4, height/25.4), facecolor='white')
    records = []
    group_titles = []
    seismic_hash = digest(alignment['seismic_file'])
    for index, (group, title) in enumerate(methods):
        labels, palette, record = load_partition(group, sample, foreground, args.results_dir)
        if record['seismic_sha256'] != seismic_hash:
            raise ValueError(f'{group}: seismic amplitude source differs between methods')
        if record['slice_indices'] != dict(X=xyz[0], Y=xyz[1], Z=xyz[2]):
            raise ValueError(f'{group}: saved slice positions differ from the shared comparison')
        record.update(panel=chr(97+index), title=title)
        records.append(record)
        left = (index % 3)*width/3
        bottom = height-(index//3+1)*height/3
        if core_comparison:
            # Leave a dedicated caption band BELOW each complete 2x2 group.
            # Break the long architecture names rather than reducing their font.
            caption = title.replace('3D-UNet3+ (Hungarian Only)', '3D-UNet3+\n(Hungarian Only)')
            caption = caption.replace('3D-UNet3+ (Core Consensus)', '3D-UNet3+\n(Core Consensus)')
            group_titles.append(fig.text((left+width/6)/width, (bottom+4.6)/height,
                                        f'({chr(97+index)}) {caption}', ha='center', va='center',
                                        fontsize=8.0, linespacing=1.05))
            positions = [(left+4.5, bottom+42), (left+34.0, bottom+42),
                         (left+7.0, bottom+14), (left+34.0, bottom+14)]
        else:
            group_titles.append(fig.text((left+width/6)/width, (bottom+67.2)/height,
                                        f'({chr(97+index)}) {title}', ha='center',
                                        va='baseline', fontsize=8.0))
            positions = [(left+4.5, bottom+38), (left+34.0, bottom+38),
                         (left+7.0, bottom+7), (left+34.0, bottom+7)]
        x, y = positions[0]
        ax = fig.add_axes([x/width, y/height, 21/width, 21/height],
                          projection='3d', computed_zorder=False)
        visual.add_static_3d(ax, labels, foreground, palette, selected, background,
                             coordinates, norm, .35, 1, 0)
        ax.collections[-1].set_sizes([.018])
        ax.set_xticks([0,127]); ax.set_yticks([0,127]); ax.set_zticks([0,127])
        ax.tick_params(labelsize=5.0, pad=-1.5, length=1)
        ax.set(xlabel='', ylabel='', zlabel='')
        fig.text((x+10.5)/width, (y+22.1)/height, '3D', ha='center', fontsize=6.5)
        # Every occupied input voxel is rendered, without display subsampling.
        offsets = np.column_stack(ax.collections[-1]._offsets3d)
        expected = np.column_stack(np.unravel_index(selected, foreground.shape))[:, ::-1]
        assert np.array_equal(offsets, expected)
        label_planes = visual.extract_planes(labels, xyz)
        for position, plane, view in zip(positions[1:], ('XY','YZ','XZ'), ('Xline section','Time slice','Inline section')):
            x, y = position
            panel = fig.add_axes([x/width, y/height, 21/width, 21/height])
            panel.imshow(sections[plane], cmap='gray', norm=norm, origin='upper', interpolation='bilinear')
            panel.imshow(visual.rgba_labels(label_planes[plane], masks[plane], palette, .85),
                         origin='upper', interpolation='nearest')
            panel.set(xlabel='', ylabel='', xticks=[0,127], yticks=[0,127])
            panel.tick_params(labelsize=5.5, length=1.5, pad=1)
            panel.xaxis.labelpad = panel.yaxis.labelpad = 0.5
            for spine in panel.spines.values():
                spine.set_linewidth(.4)
            fig.text((x+10.5)/width, (y+22.1)/height, view, ha='center', fontsize=6.5)
        print(f'{record["panel"]}: {title}, {len(selected):,} full foreground points', flush=True)
    suffix = 'Nine_Method_Core_Seismic_Comparison' if core_comparison else 'Nine_Method_Seismic_Comparison'
    output = args.output or visual.ROOT/'output/pdf'/f'{sample}_{suffix}'
    if output.suffix.lower() in ('.pdf', '.png', '.json'):
        output = output.with_suffix('')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        assert not ax.get_xlabel() and not ax.get_ylabel()
        assert np.array_equal(ax.get_xticks(), [0,127]) and np.array_equal(ax.get_yticks(), [0,127])
        if hasattr(ax, 'get_zlabel'):
            assert not ax.get_zlabel() and np.array_equal(ax.get_zticks(), [0,127])
    for text in fig.findobj(match=Text):
        if text.get_visible() and text.get_text():
            extent = text.get_window_extent(renderer)
            assert extent.x0 >= 0 and extent.y0 >= 0 and extent.x1 <= fig.bbox.width and extent.y1 <= fig.bbox.height, (text.get_text(), extent.bounds, fig.bbox.bounds, str(text.axes))
    if core_comparison:
        # Captions must stay within their own column and below the plot ticks.
        for index, text in enumerate(group_titles):
            extent = text.get_window_extent(renderer)
            col, row = index % 3, index // 3
            assert extent.x0 >= fig.bbox.width*col/3
            assert extent.x1 <= fig.bbox.width*(col+1)/3
            row_bottom = fig.bbox.height*(2-row)/3
            assert extent.y0 >= row_bottom
            assert extent.y1 < row_bottom + fig.bbox.height*10/height
    fig.savefig(output.with_suffix('.pdf'), dpi=args.dpi,
                metadata={'Title': 'Comparison of Fault Instance Segmentation Methods',
                          'Subject': f'{sample}; eight predictions and manually revised ground truth'})
    fig.savefig(output.with_suffix('.png'), dpi=args.dpi)
    plt.close(fig)
    for record in records:
        assert digest(record['source']) == record['source_sha256']
    report = dict(sample=sample, method_count=8, ground_truth_count=1,
                  preset=args.preset, results_dir=str(args.results_dir.resolve()),
                  layout='3 by 3 methods, each with 2 by 2 views', width_mm=width, height_mm=height,
                  method_caption_position='below each 2 by 2 group' if core_comparison else 'above each group',
                  font='Times New Roman', dpi=args.dpi, plot_axis_names=visual.SYNTHETIC_AXIS_NAMES,
                  axis_names_displayed=False, displayed_ticks=[0,127],
                  slice_xyz=xyz, foreground_points=int(foreground.sum()), display_sampling=False,
                  alignment=alignment, seismic_sha256=seismic_hash,
                  amplitude_limits=[-vlim,vlim], same_view_and_slice_positions=True,
                  original_partitions_and_palettes_preserved=True,
                  shared_instance_colors_across_methods=False, records=records)
    if core_comparison:
        report['limitations'] = [
            'This figure compares existing saved partitions, not results from one uniformly controlled independent-test protocol.',
            'RANSAC-MLS uses the historical retune_oversegmentation/angle20_overlap0.5 output; its parameters were calibrated on the 20 test volumes, so this method is not an independently tuned test benchmark.',
        ]
        report['crs_provenance'] = dict(run='hard0125', checkpoint_epoch=50,
                                        stage='post_pca', pca_angle_degrees=15,
                                        pca_projected_distance_voxels=4,
                                        new_inference_or_tuning=False)
    output.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(output.with_suffix('.pdf'), flush=True)


if __name__ == '__main__':
    main()

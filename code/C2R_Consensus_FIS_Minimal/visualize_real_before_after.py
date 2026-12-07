"""Redraw paired input/instance views of F3D and A2 in a two-row, four-column grid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from predict_overlap_real import ROOT, DEFAULT_OUTPUT, sha256
from visualize_real_fault_inputs import original_input, seismic_background, FAULT_COLOR
from visualize_stitched_real import draw_full_3d, SLICE_LINE_RADIUS
import visualize_seismic_instances as visual

DEFAULT_FIGURES = ROOT / 'output/real_before_after_20261013'
FIGURE_WIDTH_MM = 173.8
FIGURE_HEIGHT_MM = 112.
VIEWS = ('3D', 'XY', 'YZ', 'XZ')


def segmentation_input(folder, foreground):
    report = json.loads((folder / 'stitch_report.json').read_text(encoding='utf-8'))
    labels_path = folder / 'labels.npy'
    digest = sha256(labels_path)
    if digest != report['labels_sha256']:
        raise ValueError('Saved stitched instance labels differ from the inference report')
    labels = np.load(labels_path, mmap_mode='r')
    assert labels.shape == foreground.shape
    assert not np.any(labels[~foreground])
    ids = np.unique(labels[labels > 0])
    assert np.array_equal(ids, np.arange(1, report['final_instances'] + 1))
    unassigned = int(np.count_nonzero(foreground & (labels == 0)))
    assert unassigned == report['unassigned_foreground_voxels']
    palette_path = folder / 'instance_palette.json'
    palette_report = json.loads(palette_path.read_text(encoding='utf-8'))
    palette = {int(key): tuple(value) for key, value in palette_report['label_to_rgb'].items()}
    assert set(palette) == {0, *map(int, ids)}
    assert len({tuple(palette[int(label)]) for label in ids}) == len(ids)
    return labels, palette, {
        'labels_file': str(labels_path), 'labels_sha256': digest,
        'instance_count': int(len(ids)), 'unassigned_foreground': unassigned,
        'palette_file': str(palette_path), 'palette_sha256': sha256(palette_path),
        'palette_method': palette_report['method'],
        'neighbor_color_statistics': palette_report['optimized'],
    }


def check_3d_bounds(ax, count, shape):
    points = np.column_stack(ax.collections[-1]._offsets3d)
    assert len(points) == count, '3D panel must contain every original foreground point'
    depth, height, width = shape
    corners = np.array(np.meshgrid([0, width-1], [0, height-1], [0, depth-1])).reshape(3, -1).T
    projected = np.column_stack(proj3d.proj_transform(*np.vstack((points, corners)).T, ax.get_proj())[:2])
    display = ax.transData.transform(projected)
    bounds = ax.get_window_extent()
    assert ((display[:, 0] >= bounds.x0) & (display[:, 0] <= bounds.x1)
            & (display[:, 1] >= bounds.y0) & (display[:, 1] <= bounds.y1)).all(), '3D panel crops foreground'


def fit_3d_volume(ax, shape):
    """Keep the complete volume inside the compact panel without sampling points."""
    depth, height, width = shape
    corners = np.array(np.meshgrid([0, width-1], [0, height-1], [0, depth-1])).reshape(3, -1).T
    zoom = 1.02
    for _ in range(16):
        ax.set_box_aspect((width, height, depth), zoom=zoom)
        projected = np.column_stack(proj3d.proj_transform(*corners.T, ax.get_proj())[:2])
        display = ax.transData.transform(projected)
        bounds = ax.get_window_extent()
        margin = min(bounds.width, bounds.height)*.02
        if ((display[:, 0] >= bounds.x0+margin) & (display[:, 0] <= bounds.x1-margin)
                & (display[:, 1] >= bounds.y0+margin) & (display[:, 1] <= bounds.y1-margin)).all():
            return zoom
        zoom *= .94
    raise ValueError('Unable to fit the original 3D volume into the panel')


def render(name, binary, foreground, labels, instance_palette, seismic, vlim, output, dpi):
    visual.configure_fonts()
    plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 8.5, 'axes.labelsize': 7.5})
    selected = np.flatnonzero(foreground)
    xyz = tuple(int(value) for value in (np.array(binary.shape[::-1])-1)//2)
    palettes = ({0: (0., 0., 0.), 1: colors.to_rgb(FAULT_COLOR)}, instance_palette)
    stages = (('Input foreground', binary), ('Instance segmentation', labels))
    norm = colors.Normalize(vmin=-vlim, vmax=vlim, clip=True)
    fig = plt.figure(figsize=(FIGURE_WIDTH_MM/25.4, FIGURE_HEIGHT_MM/25.4))
    grid = fig.add_gridspec(2, 4, left=.072, right=.878 if seismic is not None else .985,
                           bottom=.18, top=.862, wspace=.46, hspace=.39,
                           width_ratios=(1.55, 1., 1., 1.))
    titles = visual.section_titles(xyz, visual.REAL_AXIS_NAMES)
    amplitudes = visual.extract_planes(seismic, xyz) if seismic is not None else {}
    masks = visual.extract_planes(foreground, xyz)
    axes = []
    metadata = []
    for row, ((stage_title, values), palette) in enumerate(zip(stages, palettes)):
        row_axes = []
        slices = visual.extract_planes(values, xyz)
        ax = fig.add_subplot(grid[row, 0], projection='3d', computed_zorder=False)
        draw_full_3d(ax, values, foreground, palette, selected, seismic, norm, 1.02)
        depth, height, width = values.shape
        ax.set_xticks([0, width-1])
        ax.set_yticks([0, height-1])
        ax.set_zticks([0, depth-1])
        ax.tick_params(labelsize=6.5, pad=-1)
        ax.xaxis.label.set_size(7.5)
        ax.yaxis.label.set_size(7.5)
        ax.zaxis.label.set_size(7.5)
        ax.xaxis.labelpad = ax.yaxis.labelpad = ax.zaxis.labelpad = 1
        if name == 'f3d':
            ax.set_zlabel('')
        if row == 0:
            ax.set_title('3D view', y=1.04, pad=5)
        row_axes.append(ax)
        stage_info = {'stage': stage_title, 'all_3d_foreground_points': int(len(selected)), 'slices': {}}
        for column, plane in enumerate(VIEWS[1:], 1):
            panel = fig.add_subplot(grid[row, column])
            if seismic is not None:
                panel.imshow(amplitudes[plane], cmap='gray', norm=norm,
                             origin='upper', interpolation='bilinear', aspect='auto')
            display_values, display_mask = visual.thicken_slice_labels(slices[plane], masks[plane], SLICE_LINE_RADIUS)
            assert np.all(display_mask[masks[plane]]), 'Slice drops original foreground'
            overlay = visual.rgba_labels(display_values, display_mask, palette, 1.)
            panel.imshow(overlay, origin='upper', interpolation='nearest', aspect='auto')
            horizontal, vertical = [visual.REAL_AXIS_NAMES[axis] for axis in visual.PLANE_AXES[plane]]
            panel.set_xlabel(horizontal, labelpad=2)
            panel.set_ylabel(vertical, labelpad=1)
            rows, columns = slices[plane].shape
            panel.set_xticks([0, columns-1])
            panel.set_yticks([0, (rows-1)//2, rows-1])
            panel.tick_params(labelsize=7, pad=2, length=2.5)
            if row == 0:
                heading, location = titles[plane].split(' (', 1)
                panel.set_title(f'{heading}\n({location}', pad=7, linespacing=1.15)
            panel.spines[['top', 'right']].set_visible(False)
            stage_info['slices'][plane] = {
                'exact_foreground_voxels': int(np.count_nonzero(masks[plane])),
                'display_foreground_pixels': int(np.count_nonzero(display_mask)),
                'unassigned_original_voxels': int(np.count_nonzero(masks[plane] & (slices[plane] == 0))) if row else None,
            }
            row_axes.append(panel)
        axes.append(row_axes)
        metadata.append(stage_info)
    for row, ((stage_title, _), row_axes) in enumerate(zip(stages, axes)):
        bounds = row_axes[1].get_position()
        fig.text(.016, (bounds.y0+bounds.y1)/2, stage_title, rotation=90,
                 va='center', ha='center', fontsize=9)
    if seismic is not None:
        bar_axes = fig.add_axes([.909, .17, .011, .663])
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='gray'), cax=bar_axes)
        colorbar.set_label('Seismic amplitude', fontsize=7.5, labelpad=2)
        colorbar.set_ticks([-10000, 0, 10000])
        colorbar.ax.tick_params(labelsize=6.5, length=2.5, pad=2)
    example_colors = [instance_palette[label] for label in sorted(instance_palette) if label > 0][:3]
    multicolor = tuple(Line2D([], [], linestyle='', marker='o', color=color, markersize=4) for color in example_colors)
    legend = [Line2D([], [], linestyle='', marker='o', color=FAULT_COLOR, markersize=4),
              multicolor,
              Line2D([], [], linestyle='', marker='o', color=instance_palette[0], markersize=4)]
    fig.legend(legend, ['Input foreground', 'Predicted instances', 'Unassigned foreground'],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.3)}, ncol=3,
               loc='lower center', bbox_to_anchor=(.5, .048), frameon=False, fontsize=7.5,
               handlelength=2.4, handletextpad=.45, columnspacing=1.6)
    fig.text(.5, .029, 'Section axes use independent scales; coordinates are grid indices.',
             ha='center', fontsize=7, color='#515151')
    fig.suptitle(f'{"F3D" if name == "f3d" else name}: Input Foreground and Instance Segmentation',
                 y=.985, fontsize=10)
    effective_zooms = [fit_3d_volume(row_axes[0], binary.shape) for row_axes in axes]
    assert np.allclose(effective_zooms[0], effective_zooms[1])
    fig.canvas.draw()
    # Relocate the compact F3D timeline labels away from neighboring section axes.
    if name == 'f3d':
        for row_axes in axes:
            ax = row_axes[0]
            endpoints = ax.transAxes.inverted().transform(ax.transData.transform(ax.zaxis.line.get_xydata()))
            endpoint = endpoints[np.argmax(endpoints[:, 1])]
            ax.text2D(endpoint[0]+.02, endpoint[1]+.035, 'timeline', transform=ax.transAxes,
                      ha='center', va='bottom', fontsize=7, in_layout=False)
        fig.canvas.draw()
    for row_axes in axes:
        check_3d_bounds(row_axes[0], len(selected), binary.shape)
    for column in range(4):
        assert np.array_equal(axes[0][column].get_xlim(), axes[1][column].get_xlim())
        assert np.array_equal(axes[0][column].get_ylim(), axes[1][column].get_ylim())
    assert np.array_equal(axes[0][0].get_zlim(), axes[1][0].get_zlim())
    assert np.allclose(axes[0][0].get_proj(), axes[1][0].get_proj())
    for plane in VIEWS[1:]:
        assert metadata[0]['slices'][plane]['exact_foreground_voxels'] == metadata[1]['slices'][plane]['exact_foreground_voxels']
        assert metadata[0]['slices'][plane]['display_foreground_pixels'] == metadata[1]['slices'][plane]['display_foreground_pixels']
    output.mkdir(parents=True, exist_ok=True)
    pdf = ROOT / 'output/pdf' / f'{"F3D" if name == "f3d" else name}_Input_and_Instances_2x4.pdf'
    png = output / 'input_and_instances_2x4.png'
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf, dpi=dpi)
    plt.close(fig)
    return {'static_pdf': str(pdf), 'static_png': str(png), 'layout': '2 rows by 4 columns',
            'row_order': [stage[0] for stage in stages], 'column_order': list(VIEWS),
            'figure_size_mm': [FIGURE_WIDTH_MM, FIGURE_HEIGHT_MM], 'dpi': dpi,
            'foreground_color': FAULT_COLOR, 'point_sampling': False,
            'three_d_zoom': effective_zooms[0],
            'slice_xyz': list(xyz), 'slice_type': 'Exact central planes',
            'display_line_radius_pixels': SLICE_LINE_RADIUS,
            'section_aspect': 'independent axis scales, explicitly stated in the figure',
            'source_data_unmodified': True, 'rows_have_identical_foreground_domain': True,
            'rows_have_identical_view_and_background': True, 'rows': metadata,
            'plot_axis_names': visual.REAL_AXIS_NAMES, 'background_gap_voxels': 0,
            'instances_freshly_rendered_from_labels': True, 'inference_rerun': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_FIGURES)
    parser.add_argument('--datasets', choices=['f3d', 'A2'], nargs='+', default=['f3d', 'A2'])
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    for name in args.datasets:
        folder = args.results / name
        binary, foreground, manifest = original_input(folder)
        labels, palette, segmentation_info = segmentation_input(folder, foreground)
        seismic_path, seismic, vlim = seismic_background(name, manifest, binary.shape)
        output = args.output / name
        info = render(name, binary, foreground, labels, palette, seismic, vlim, output, args.dpi)
        info.update(segmentation_info)
        info.update(dataset=name, source_pcd=manifest['source_pcd'],
                    source_sha256=manifest['source_sha256'], original_point_count=manifest['point_count'],
                    shape_zyx=list(binary.shape), seismic_file=str(seismic_path) if seismic_path is not None else None,
                    seismic_sha256=sha256(seismic_path) if seismic_path is not None else None)
        assert sha256(folder / 'labels.npy') == info['labels_sha256']
        (output / 'visualization_metadata.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'RENDERED {name}: 2x4; {info["original_point_count"]:,} points in each 3D panel; {info["instance_count"]} instances', flush=True)


if __name__ == '__main__':
    main()

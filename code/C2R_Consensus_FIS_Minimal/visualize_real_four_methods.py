"""Four real-data comparisons, each with a 2x2 set of aligned views."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
from PIL import Image

from predict_overlap_real import ROOT, DEFAULT_OUTPUT as DEFAULT_RESULTS, sha256
from visualize_real_fault_inputs import original_input, seismic_background, FAULT_COLOR
from visualize_real_before_after import segmentation_input, fit_3d_volume, check_3d_bounds
from visualize_stitched_real import draw_full_3d, SLICE_LINE_RADIUS
from real_baseline_colors import load_baseline_colored
import visualize_seismic_instances as visual

DEFAULT_FIGURES = ROOT / 'output/real_four_method_20261013'
BASELINE_FOLDER = ROOT / 'data/dsr_fis/zhenshi'
FIGURE_SIZE_MM = (173.8, 225.)
METHODS = (('foreground', 'Input foreground'), ('ransac', 'RANSAC'),
           ('mc_dbrg', 'MC-DBRG'), ('ours', 'Ours'))
# Each outer block is one complete 2x2 figure: 3D/XY on top and YZ/XZ below.
BLOCK_RECTS = ((.006, .527, .484, .958), (.512, .527, .990, .958),
               (.006, .077, .484, .508), (.512, .077, .990, .508))


def load_methods(name, folder, baselines, binary, foreground):
    ours, ours_palette, ours_info = segmentation_input(folder, foreground)
    ransac, ransac_palette, ransac_info = load_baseline_colored(baselines / f'{name}_RANSAC.pcd', binary)
    mc, mc_palette, mc_info = load_baseline_colored(baselines / f'{name}_MC-DBRG.pcd', binary)
    return {
        'foreground': (binary, {0: (0., 0., 0.), 1: colors.to_rgb(FAULT_COLOR)}, {
            'display_semantics': 'Original binary foreground, without instance labels',
            'foreground_color': FAULT_COLOR}),
        'ransac': (ransac, ransac_palette, ransac_info),
        'mc_dbrg': (mc, mc_palette, mc_info),
        'ours': (ours, ours_palette, ours_info),
    }


def cut_title(plane, xyz):
    x, y, z = xyz
    return {'XY': f'Time slice ({z})', 'YZ': f'Xline section ({x})',
            'XZ': f'Inline section ({y})'}[plane]


def crop_method_pngs(png, output):
    with Image.open(png) as source:
        width, height = source.size
        outputs = {}
        for (key, _), (left, bottom, right, top) in zip(METHODS, BLOCK_RECTS):
            box = (round(left*width), round((1-top)*height),
                   round(right*width), round((1-bottom)*height))
            path = output / f'{key}_views_2x2.png'
            source.crop(box).save(path, dpi=source.info.get('dpi', (600, 600)))
            outputs[key] = str(path)
    return outputs


def render_dataset(name, binary, foreground, methods, seismic, vlim, output, dpi):
    visual.configure_fonts()
    plt.rcParams.update({'font.size': 7., 'axes.titlesize': 7.5, 'axes.labelsize': 7.})
    xyz = tuple(int(value) for value in (np.array(binary.shape[::-1])-1)//2)
    selected = np.flatnonzero(foreground)
    norm = colors.Normalize(vmin=-vlim, vmax=vlim, clip=True)
    foreground_slices = visual.extract_planes(foreground, xyz)
    amplitudes = visual.extract_planes(seismic, xyz) if seismic is not None else {}
    fig = plt.figure(figsize=tuple(value/25.4 for value in FIGURE_SIZE_MM))
    all_axes = []
    details = {}
    for index, ((key, title), rect) in enumerate(zip(METHODS, BLOCK_RECTS)):
        values, palette, source_info = methods[key]
        left, bottom, right, top = rect
        grid = fig.add_gridspec(2, 2, left=left+.040, right=right-.022,
                               bottom=bottom+.058, top=top-.065,
                               width_ratios=(1.28, 1.), height_ratios=(1.15, 1.),
                               wspace=.42, hspace=.48)
        fig.text((left+right)/2, top-.014, f'({chr(97+index)}) {title}',
                 ha='center', va='top', fontsize=9.)
        ax3d = fig.add_subplot(grid[0, 0], projection='3d', computed_zorder=False)
        draw_full_3d(ax3d, values, foreground, palette, selected, seismic, norm, 1.02)
        depth, height, width = binary.shape
        ax3d.set_xticks([0, width-1])
        ax3d.set_yticks([0, height-1])
        ax3d.set_zticks([0, depth-1])
        ax3d.tick_params(labelsize=6.5, pad=-1)
        for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            axis.label.set_size(6.5)
            axis.labelpad = 0
        if name == 'f3d':
            ax3d.set_zlabel('')
        ax3d.set_title('3D view', y=1.10, pad=4)
        axes = [ax3d]
        source_slices = visual.extract_planes(values, xyz)
        panel_details = {}
        for position, plane in enumerate(('XY', 'YZ', 'XZ'), 1):
            panel = fig.add_subplot(grid[position//2, position%2])
            if seismic is not None:
                panel.imshow(amplitudes[plane], cmap='gray', norm=norm, origin='upper',
                             interpolation='bilinear', aspect='auto')
            display_values, display_mask = visual.thicken_slice_labels(
                source_slices[plane], foreground_slices[plane], SLICE_LINE_RADIUS)
            assert np.all(display_mask[foreground_slices[plane]])
            panel.imshow(visual.rgba_labels(display_values, display_mask, palette, 1.),
                         origin='upper', interpolation='nearest', aspect='auto')
            horizontal, vertical = [visual.REAL_AXIS_NAMES[axis] for axis in visual.PLANE_AXES[plane]]
            panel.set(title=cut_title(plane, xyz), xlabel=horizontal, ylabel=vertical)
            rows, columns = source_slices[plane].shape
            panel.set_xticks([0, columns-1])
            panel.set_yticks([0, rows-1])
            panel.tick_params(labelsize=6.5, pad=2, length=2.)
            panel.xaxis.labelpad = 2
            panel.yaxis.labelpad = 1
            panel.spines[['top', 'right']].set_visible(False)
            panel_details[plane] = {
                'original_foreground_voxels': int(np.count_nonzero(foreground_slices[plane])),
                'display_foreground_pixels': int(np.count_nonzero(display_mask)),
                'unassigned_original_foreground': int(np.count_nonzero(
                    foreground_slices[plane] & (source_slices[plane] == 0))) if key != 'foreground' else None,
            }
            axes.append(panel)
        all_axes.append(axes)
        details[key] = dict(source_info, view_layout='2 by 2',
                            view_order=['3D', 'XY', 'YZ', 'XZ'],
                            displayed_3d_points=int(len(selected)), point_sampling=False,
                            slice_xyz=list(xyz), slices=panel_details,
                            crop_rectangle_normalized=list(rect))
    display_name = 'F3D' if name == 'f3d' else name
    fig.suptitle(f'{display_name}: Foreground and Segmentation Results', y=.994, fontsize=10.)
    fig.text(.022, .043, 'Baseline RGB colors (including gray) are preserved; missing assignments also use gray.',
             fontsize=6.5, color='#4F4F4F')
    fig.text(.022, .026, 'Sections use independent axis scales; numbers in titles mark the fixed slice positions.',
             fontsize=6.5, color='#4F4F4F')
    if seismic is not None:
        colorbar_ax = fig.add_axes([.71, .062, .25, .0045])
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='gray'),
                               cax=colorbar_ax, orientation='horizontal')
        colorbar.set_ticks([-10000, 0, 10000])
        colorbar.ax.tick_params(labelsize=5.5, length=2, pad=1)
        colorbar.ax.set_title('Seismic amplitude', fontsize=6, pad=1)
    zooms = [fit_3d_volume(axes[0], binary.shape) for axes in all_axes]
    assert np.allclose(zooms, zooms[0])
    fig.canvas.draw()
    if name == 'f3d':
        for axes in all_axes:
            ax = axes[0]
            endpoints = ax.transAxes.inverted().transform(ax.transData.transform(ax.zaxis.line.get_xydata()))
            endpoint = endpoints[np.argmax(endpoints[:, 1])]
            ax.text2D(endpoint[0]+.018, endpoint[1]+.03, 'timeline', transform=ax.transAxes,
                      ha='center', va='bottom', fontsize=6.5, in_layout=False)
        fig.canvas.draw()
    for axes in all_axes:
        check_3d_bounds(axes[0], len(selected), binary.shape)
    for axes in all_axes[1:]:
        for reference, current in zip(all_axes[0], axes):
            assert np.array_equal(reference.get_xlim(), current.get_xlim())
            assert np.array_equal(reference.get_ylim(), current.get_ylim())
        assert np.allclose(all_axes[0][0].get_proj(), axes[0].get_proj())
    for plane in ('XY', 'YZ', 'XZ'):
        assert len({details[key]['slices'][plane]['original_foreground_voxels'] for key, _ in METHODS}) == 1
        assert len({details[key]['slices'][plane]['display_foreground_pixels'] for key, _ in METHODS}) == 1
    output.mkdir(parents=True, exist_ok=True)
    png = output / 'four_methods_comparison.png'
    pdf = ROOT / 'output/pdf' / f'{display_name}_Four_Methods_Comparison.pdf'
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf, dpi=dpi)
    plt.close(fig)
    individual_pngs = crop_method_pngs(png, output)
    return {
        'dataset': name, 'combined_pdf': str(pdf), 'combined_png': str(png),
        'individual_2x2_pngs': individual_pngs,
        'outer_layout': '2 by 2 method blocks', 'inner_layout': '2 by 2 views in every block',
        'method_order': [title for _, title in METHODS], 'total_views': 16,
        'figure_size_mm': list(FIGURE_SIZE_MM), 'dpi': dpi, 'slice_xyz': list(xyz),
        'slice_type': 'exact central planes after verified display-color backprojection',
        'display_line_radius_pixels': SLICE_LINE_RADIUS, 'three_d_zoom': zooms[0],
        'full_original_foreground_displayed_in_all_3d_views': True,
        'common_foreground_domain_and_slice_pixel_masks': True,
        'same_camera_and_seismic_background_for_all_methods': True,
        'plot_axis_names': visual.REAL_AXIS_NAMES,
        'source_point_clouds_and_predictions_unmodified': True,
        'inference_rerun': False,
        'baseline_rgb_limitation': 'Saved PCD colors may repeat across instances; color classes are not unique instance IDs.',
        'method_details': details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--baselines', type=Path, default=BASELINE_FOLDER)
    parser.add_argument('--output', type=Path, default=DEFAULT_FIGURES)
    parser.add_argument('--datasets', nargs='+', choices=['f3d', 'A2'], default=['f3d', 'A2'])
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    for name in args.datasets:
        folder = args.results / name
        binary, foreground, manifest = original_input(folder)
        assert manifest['origin_xyz'] == [0, 0, 0], 'Baseline coordinate mapping requires the verified original grid origin'
        methods = load_methods(name, folder, args.baselines, binary, foreground)
        seismic_path, seismic, vlim = seismic_background(name, manifest, binary.shape)
        output = args.output / name
        info = render_dataset(name, binary, foreground, methods, seismic, vlim, output, args.dpi)
        info.update(original_pcd=manifest['source_pcd'], original_pcd_sha256=manifest['source_sha256'],
                    shape_zyx=list(binary.shape), original_foreground_voxels=int(np.count_nonzero(foreground)),
                    seismic_file=str(seismic_path) if seismic_path is not None else None,
                    seismic_sha256=sha256(seismic_path) if seismic_path is not None else None)
        assert sha256(folder / 'labels.npy') == methods['ours'][2]['labels_sha256']
        for key in ('ransac', 'mc_dbrg'):
            assert sha256(methods[key][2]['source_pcd']) == methods[key][2]['source_sha256']
        (output / 'visualization_metadata.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'RENDERED {name}: four 2x2 blocks; all {len(np.flatnonzero(foreground)):,} foreground points in every 3D view', flush=True)


if __name__ == '__main__':
    main()

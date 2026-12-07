"""Draw original binary fault foregrounds, without reading instance predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from predict_overlap_real import ROOT, DEFAULT_OUTPUT, sha256, read_pcd, voxelize
import visualize_seismic_instances as visual
from visualize_stitched_real import (
    draw_full_3d, STATIC_HEIGHT_MM, STATIC_3D_ZOOM, STATIC_COLUMN_RATIOS,
    STATIC_ROW_RATIOS, STATIC_GRID_GAP, STATIC_COLUMN_GAP, SLICE_LINE_RADIUS,
)

DEFAULT_FIGURES = ROOT / 'output/real_foreground_inputs_20261013'
FAULT_COLOR = '#F2C879'


def original_input(folder: Path):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    source = Path(manifest['source_pcd'])
    if sha256(source) != manifest['source_sha256']:
        raise ValueError(f'Original PCD differs from the input manifest: {source}')
    points = read_pcd(source)
    binary, origin = voxelize(points)
    saved_binary = np.load(folder / 'binary.npy', mmap_mode='r')
    if not np.array_equal(binary, saved_binary):
        raise ValueError('Reconstructed original input differs from saved binary.npy')
    assert np.array_equal(origin, manifest['origin_xyz'])
    assert list(binary.shape) == manifest['shape_zyx']
    assert len(points) == manifest['point_count']
    foreground = binary > 0
    # These two original PCDs contain one point per occupied integer grid position.
    assert np.count_nonzero(foreground) == len(points), 'Expected unique foreground coordinates'
    return binary, foreground, manifest


def seismic_background(name, manifest, shape):
    if name != 'f3d':
        return None, None, 1.
    source = Path(manifest['source_pcd']).parent / 'gxl.dat'
    raw = np.memmap(source, dtype='<f4', mode='r', shape=(512, 384, 128))
    crop = tuple(slice(start, start + length)
                 for start, length in zip(manifest['origin_xyz'], shape[::-1]))
    seismic = raw[crop].transpose(2, 1, 0)
    if seismic.shape != shape or not np.isfinite(seismic).all():
        raise ValueError('Seismic background is incompatible with the original fault grid')
    return source, seismic, float(np.percentile(np.abs(seismic), 99))


def render(name, binary, foreground, seismic, vlim, output, dpi, fault_color):
    visual.configure_fonts()
    palette = {0: (0., 0., 0.), 1: colors.to_rgb(fault_color)}
    selected = np.flatnonzero(foreground)
    xyz = tuple(int(value) for value in (np.array(binary.shape[::-1]) - 1) // 2)
    norm = colors.Normalize(vmin=-vlim, vmax=vlim, clip=True)
    fig = plt.figure(figsize=(173.8/25.4, STATIC_HEIGHT_MM[name]/25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.025, h_pad=.025,
                               wspace=STATIC_COLUMN_GAP[name], hspace=STATIC_GRID_GAP)
    grid = fig.add_gridspec(2, 2, height_ratios=STATIC_ROW_RATIOS[name],
                           width_ratios=STATIC_COLUMN_RATIOS[name],
                           wspace=STATIC_COLUMN_GAP[name], hspace=STATIC_GRID_GAP)
    ax = fig.add_subplot(grid[0, 0], projection='3d', computed_zorder=False)
    # Binary value 1 is the foreground indicator, never an instance identity.
    draw_full_3d(ax, binary, foreground, palette, selected, seismic, norm, STATIC_3D_ZOOM[name])
    if name == 'f3d':
        ax.set_zlabel('')
    ax.set_title('Full 3D view', y=.80, pad=6)
    all_axes = [ax]
    binary_planes = visual.extract_planes(binary, xyz)
    foreground_planes = visual.extract_planes(foreground, xyz)
    amplitude_planes = visual.extract_planes(seismic, xyz) if seismic is not None else {}
    titles = visual.section_titles(xyz, visual.REAL_AXIS_NAMES)
    slice_counts = {}
    for position, plane in enumerate(('XY', 'YZ', 'XZ'), 1):
        panel = fig.add_subplot(grid[position//2, position%2])
        if seismic is not None:
            panel.imshow(amplitude_planes[plane], cmap='gray', norm=norm,
                         origin='upper', interpolation='bilinear')
        display_values, display_mask = visual.thicken_slice_labels(
            binary_planes[plane], foreground_planes[plane], SLICE_LINE_RADIUS)
        # Use the same pale color at all foreground locations; no instance maps.
        overlay = visual.rgba_labels(display_values, display_mask, palette, 1.)
        panel.imshow(overlay, origin='upper', interpolation='nearest')
        horizontal, vertical = [visual.REAL_AXIS_NAMES[axis] for axis in visual.PLANE_AXES[plane]]
        panel.set(title=titles[plane], xlabel=visual.axis_title(horizontal), ylabel=visual.axis_title(vertical))
        panel.set_anchor('S' if position == 1 else 'N')
        panel.tick_params(labelsize=8)
        all_axes.append(panel)
        slice_counts[plane] = {
            'exact_slice_foreground_voxels': int(np.count_nonzero(foreground_planes[plane])),
            'display_foreground_pixels': int(np.count_nonzero(display_mask)),
        }
    if seismic is not None:
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='gray'),
                               ax=all_axes, shrink=.8, pad=.012, aspect=38)
        colorbar.set_label('Seismic amplitude', fontsize=9)
        colorbar.ax.tick_params(labelsize=8)
    fig.legend(handles=[Line2D([], [], linestyle='', marker='o',
                               color=fault_color, markersize=5, label='Fault foreground')],
               loc='outside lower center', frameon=False, fontsize=9)
    fig.suptitle(f'{"F3D" if name == "f3d" else name} | Input fault foreground', fontsize=10)
    fig.canvas.draw()
    fig.set_layout_engine('none')
    z_label = ax.zaxis.label
    if name == 'f3d':
        endpoints = ax.transAxes.inverted().transform(ax.transData.transform(ax.zaxis.line.get_xydata()))
        endpoint = endpoints[np.argmax(endpoints[:, 1])]
        z_label = ax.text2D(endpoint[0]+.025, endpoint[1]+.04, 'timeline',
                            transform=ax.transAxes, ha='center', va='bottom', fontsize=9, in_layout=False)
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    z_bounds = z_label.get_window_extent(renderer)
    assert not z_bounds.overlaps(all_axes[1].yaxis.label.get_window_extent(renderer))
    assert all(not z_bounds.overlaps(tick.get_window_extent(renderer)) for tick in ax.zaxis.get_ticklabels())
    plotted = np.column_stack(ax.collections[-1]._offsets3d)
    assert len(plotted) == len(selected), 'Every original foreground point must be displayed'
    depth, height, width = binary.shape
    corners = np.array(np.meshgrid([0, width-1], [0, height-1], [0, depth-1])).reshape(3, -1).T
    projected = np.column_stack(proj3d.proj_transform(*np.vstack((plotted, corners)).T, ax.get_proj())[:2])
    display = ax.transData.transform(projected)
    bounds = ax.get_window_extent()
    assert ((display[:, 0] >= bounds.x0) & (display[:, 0] <= bounds.x1)
            & (display[:, 1] >= bounds.y0) & (display[:, 1] <= bounds.y1)).all(), '3D foreground is cropped'
    output.mkdir(parents=True, exist_ok=True)
    png = output / 'input_fault_foreground.png'
    pdf = ROOT / 'output/pdf' / f'{"F3D" if name == "f3d" else name}_Input_Fault_Foreground.pdf'
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf, dpi=dpi)
    plt.close(fig)
    return {
        'static_pdf': str(pdf), 'static_png': str(png), 'layout': '2 by 2',
        'figure_size_mm': [173.8, STATIC_HEIGHT_MM[name]], 'dpi': dpi,
        'fault_foreground_color': fault_color, 'drawn_3d_points': len(selected),
        'foreground_sampling': False, 'instance_predictions_read': False,
        'slice_xyz': list(xyz), 'slice_type': 'exact central planes, not slabs or full-depth projections',
        'slice_counts': slice_counts, 'display_line_radius_pixels': SLICE_LINE_RADIUS,
        'line_style': 'Pre-change one-pixel display thickening; original input is unchanged',
        'plot_axis_names': visual.REAL_AXIS_NAMES,
        'axis_units': 'grid sample/trace indices, not physical milliseconds or survey line numbers',
        'three_d_all_points_within_axes': True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_FIGURES)
    parser.add_argument('--datasets', choices=['f3d', 'A2'], nargs='+', default=['f3d', 'A2'])
    parser.add_argument('--dpi', type=int, default=600)
    parser.add_argument('--fault-color', default=FAULT_COLOR)
    args = parser.parse_args()
    for name in args.datasets:
        binary, foreground, manifest = original_input(args.results / name)
        seismic_path, seismic, vlim = seismic_background(name, manifest, binary.shape)
        output = args.output / name
        info = render(name, binary, foreground, seismic, vlim, output, args.dpi, args.fault_color)
        info.update(dataset=name, source_pcd=manifest['source_pcd'],
                    source_sha256=manifest['source_sha256'], shape_zyx=list(binary.shape),
                    origin_xyz=manifest['origin_xyz'], original_point_count=manifest['point_count'],
                    reconstructed_binary_matches_saved=True,
                    seismic_file=str(seismic_path) if seismic_path is not None else None,
                    seismic_sha256=sha256(seismic_path) if seismic_path is not None else None,
                    seismic_native_shape_xyz=[512, 384, 128] if seismic_path is not None else None,
                    background_gap_voxels=0,
                    note='Only original binary foreground is rendered. A2 has no seismic amplitude background.')
        (output / 'visualization_metadata.json').write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'INPUT FIGURE {name}: all {info["drawn_3d_points"]:,} original points; {info["static_pdf"]}', flush=True)


if __name__ == '__main__':
    main()

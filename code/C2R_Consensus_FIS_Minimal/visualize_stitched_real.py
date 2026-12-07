"""Full-point views of stitched F3D/A2; F3D has seismic texture, A2 has none."""
import argparse
import colorsys
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from predict_overlap_real import ROOT, DEFAULT_OUTPUT, sha256
from visualize_predictions import color
import visualize_seismic_instances as visual

STATIC_HEIGHT_MM = {'f3d': 132, 'A2': 145}
STATIC_3D_ZOOM = {'f3d': .95, 'A2': 1.15}
STATIC_COLUMN_RATIOS = {'f3d': [1.5,1], 'A2': [1.25,1]}
STATIC_ROW_RATIOS = {'f3d': [2.3,1], 'A2': [2.8,1]}
STATIC_GRID_GAP = .03
STATIC_COLUMN_GAP = {'f3d': .10, 'A2': .04}
SLICE_LINE_RADIUS = 1


def rgb_to_lab(rgb):
    """sRGB to CIELAB using the D65 reference white; distances are Delta E 76."""
    rgb = np.asarray(rgb, dtype=float)
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.4124564,.2126729,.0193339],
                             [.3575761,.7151522,.1191920],
                             [.1804375,.0721750,.9503041]])
    xyz /= [.95047, 1., 1.08883]
    delta = 6/29
    transformed = np.where(xyz > delta**3, np.cbrt(xyz), xyz/(3*delta**2)+4/29)
    return np.stack((116*transformed[...,1]-16,
                     500*(transformed[...,0]-transformed[...,1]),
                     200*(transformed[...,1]-transformed[...,2])), axis=-1)


def nearby_instance_contacts(labels, count, radius):
    """Positive-label contacts within a Chebyshev radius, counted once per point pair."""
    contacts = np.zeros((count+1, count+1), dtype=float)
    indices = np.flatnonzero(labels > 0)
    coordinates = np.array(np.unravel_index(indices, labels.shape))
    strides = np.array([np.prod(labels.shape[axis+1:], dtype=int) for axis in range(labels.ndim)])
    flat = labels.reshape(-1)
    for offset in product(range(-radius, radius+1), repeat=labels.ndim):
        if next((value for value in offset if value), 0) <= 0:
            continue
        valid = np.ones(indices.size, dtype=bool)
        for axis, shift in enumerate(offset):
            if shift > 0:
                valid &= coordinates[axis] < labels.shape[axis]-shift
            elif shift < 0:
                valid &= coordinates[axis] >= -shift
        first = flat[indices[valid]]
        second = flat[indices[valid]+np.dot(offset, strides)]
        different = (second > 0) & (first != second)
        a, b = first[different], second[different]
        packed = np.minimum(a,b)*(count+1)+np.maximum(a,b)
        contacts += np.bincount(packed, minlength=(count+1)**2).reshape(contacts.shape) / max(map(abs, offset))
    return contacts+contacts.T


def neighbor_palette(labels, xyz):
    """Keep IDs fixed and assign distinct RGB colors with stronger contrast between neighbors."""
    ids = np.unique(labels[labels > 0])
    count = len(ids)
    assert np.array_equal(ids, np.arange(1,count+1)), 'Expected compact global instance IDs'
    assert np.allclose(rgb_to_lab([[0,0,0],[1,1,1]]), [[0,0,0],[100,0,0]], atol=1e-3)
    contacts = nearby_instance_contacts(labels, count, 3)
    weights = np.log1p(contacts)
    for plane in visual.extract_planes(labels, xyz).values():
        weights += 3*np.log1p(nearby_instance_contacts(plane, count, 5))
    weights = weights[1:,1:]
    if count > 1:
        positions = np.flatnonzero(labels > 0)
        values = labels.reshape(-1)[positions]
        sizes = np.bincount(values,minlength=count+1)[1:]
        centers = np.column_stack([np.bincount(values,weights=coordinate,minlength=count+1)[1:]/sizes
                                   for coordinate in np.unravel_index(positions,labels.shape)])
        center_distance = np.sum((centers[:,None,:]-centers[None,:,:])**2,axis=-1)
        np.fill_diagonal(center_distance,np.inf)
        nearest = np.argsort(center_distance,axis=1,kind='stable')[:,:min(4,count-1)]
        weights[np.repeat(np.arange(count),nearest.shape[1]),nearest.reshape(-1)] += 2
        weights = np.maximum(weights,weights.T)
    original = np.array([color(label) for label in ids])
    candidates = np.array([colorsys.hsv_to_rgb(h/48,s,v)
                           for h,s,v in product(range(48),(.60,.78,.94),(.60,.78,.94))])
    lab = rgb_to_lab(candidates)
    candidates = candidates[(lab[:,0] >= 30) & (lab[:,0] <= 78)
                            & (np.linalg.norm(lab[:,1:],axis=1) >= 35)]
    # Include the original palette so coordinate updates can retain an existing color.
    candidates = np.unique(np.rint(np.vstack((candidates,original))*255).astype(np.uint8),axis=0)/255
    lab = rgb_to_lab(candidates)
    distances = np.linalg.norm(lab[:,None,:]-lab[None,:,:],axis=-1)
    index = {tuple(np.rint(rgb*255).astype(int)): position for position,rgb in enumerate(candidates)}
    assigned = np.array([index[tuple(np.rint(rgb*255).astype(int))] for rgb in original])
    assert len(np.unique(assigned)) == count
    order = sorted(range(count), key=lambda node: (-np.count_nonzero(weights[node]), -weights[node].sum(), int(ids[node])))
    iterations = 0
    for iteration in range(12):
        changed = 0
        for node in order:
            neighbors = np.flatnonzero(weights[node] > 0)
            if not neighbors.size:
                continue
            available = np.ones(len(candidates),dtype=bool)
            available[assigned] = False
            available[assigned[node]] = True
            choices = np.flatnonzero(available)
            delta = distances[choices[:,None],assigned[neighbors][None,:]]
            weight = weights[node,neighbors]
            others = np.delete(assigned,node)
            global_delta = distances[choices[:,None],others[None,:]]
            costs = (np.maximum(35-delta,0)**2 @ weight
                     + 5*np.sum(1/(global_delta+2)**2,axis=1)) / weight.sum()
            current = np.flatnonzero(choices == assigned[node])[0]
            best = int(np.argmin(costs))
            if costs[best] < costs[current]-1e-9:
                assigned[node] = choices[best]
                changed += 1
        iterations = iteration+1
        if not changed:
            break
    chosen = candidates[assigned]
    assert len(np.unique(np.rint(chosen*255).astype(np.uint8),axis=0)) == count
    left,right = np.where(np.triu(weights > 0,1))

    def statistics(rgb):
        values = rgb_to_lab(rgb)
        difference = np.linalg.norm(values[left]-values[right],axis=1)
        if not difference.size:
            return {'neighbor_pairs': 0}
        return {'neighbor_pairs': len(left), 'minimum_delta_e76': float(difference.min()),
                'p10_delta_e76': float(np.quantile(difference,.10)),
                'median_delta_e76': float(np.median(difference)),
                'weighted_mean_delta_e76': float(np.average(difference,weights=weights[left,right])),
                'pairs_below_delta_e20': int(np.count_nonzero(difference < 20)),
                'pairs_below_delta_e35': int(np.count_nonzero(difference < 35))}

    palette = {int(label): tuple(rgb) for label,rgb in zip(ids,chosen)}
    palette[0] = (.65,.65,.65)
    details = {'method': 'neighbor-aware distinct RGB assignment with CIELAB Delta E 76',
               'three_d_chebyshev_radius_voxels': 3, 'slice_chebyshev_radius_pixels': 5,
               'additional_nearest_instance_centers': 4,
               'slice_contact_weight': 3, 'target_neighbor_delta_e76': 35,
               'optimization_passes': iterations, 'candidate_colors': len(candidates),
               'distinct_positive_colors': count, 'original': statistics(original),
               'optimized': statistics(chosen),
               'label_to_rgb': {str(key): list(value) for key,value in palette.items()}}
    return palette,details


def draw_full_3d(ax, labels, foreground, palette, selected, seismic, norm, zoom):
    images, coordinates = visual.background_geometry(seismic, 0)[:2] if seismic is not None else ({}, {})
    visual.add_static_3d(ax, labels, foreground, palette, selected, images, coordinates, norm, .35, 1, 0,
                         visual.REAL_AXIS_NAMES)
    depth, height, width = labels.shape
    x_tick_count = 3 if width*3 < height else 5
    ax.set_xticks(np.unique(np.rint(np.linspace(0, width-1, x_tick_count)).astype(int)))
    z_tick_count = 2 if depth*4 < min(height, width) else 5
    ax.set_yticks(np.unique(np.rint(np.linspace(0, height-1, 4 if z_tick_count == 2 else 5)).astype(int)))
    ax.set_zticks(np.unique(np.rint(np.linspace(0, depth-1, z_tick_count)).astype(int)))
    ax.set(xlim=(0, width-1), ylim=(0, height-1), zlim=(depth-1, 0))
    ax.set_box_aspect((width, height, depth), zoom=zoom)
    ax.xaxis.labelpad = 5
    ax.yaxis.labelpad = 5
    ax.zaxis.labelpad = 4


def render_static(folder, name, labels, foreground, palette, selected, seismic, xyz, vlim, args):
    visual.configure_fonts()
    fig = plt.figure(figsize=(173.8/25.4, STATIC_HEIGHT_MM[name]/25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.025, h_pad=.025, wspace=STATIC_COLUMN_GAP[name], hspace=STATIC_GRID_GAP)
    grid = fig.add_gridspec(2, 2, height_ratios=STATIC_ROW_RATIOS[name],
                          width_ratios=STATIC_COLUMN_RATIOS[name], wspace=STATIC_COLUMN_GAP[name], hspace=STATIC_GRID_GAP)
    norm = colors.Normalize(vmin=-vlim, vmax=vlim, clip=True)
    ax = fig.add_subplot(grid[0, 0], projection='3d', computed_zorder=False)
    draw_full_3d(ax, labels, foreground, palette, selected, seismic, norm, STATIC_3D_ZOOM[name])
    if name == 'f3d':
        ax.set_zlabel('')
    ax.set_title(f'Full 3D view ({len(palette)-1} instances)', y=.80, pad=6)
    all_axes = [ax]
    label_planes, foreground_planes = visual.extract_planes(labels, xyz), visual.extract_planes(foreground, xyz)
    amplitude_planes = visual.extract_planes(seismic, xyz) if seismic is not None else {}
    titles = visual.section_titles(xyz, visual.REAL_AXIS_NAMES)
    for column, plane in enumerate(('XY', 'YZ', 'XZ'), 1):
        panel = fig.add_subplot(grid[column//2, column%2])
        if seismic is not None:
            panel.imshow(amplitude_planes[plane], cmap='gray', norm=norm, origin='upper', interpolation='bilinear')
        display_labels, display_mask = visual.thicken_slice_labels(label_planes[plane], foreground_planes[plane], SLICE_LINE_RADIUS)
        panel.imshow(visual.rgba_labels(display_labels, display_mask, palette,
                                       .85 if seismic is not None else 1.),
                     origin='upper', interpolation='nearest')
        horizontal, vertical = [visual.REAL_AXIS_NAMES[axis] for axis in visual.PLANE_AXES[plane]]
        panel.set(title=titles[plane], xlabel=visual.axis_title(horizontal), ylabel=visual.axis_title(vertical))
        panel.set_anchor('S' if column == 1 else 'N')
        panel.tick_params(labelsize=8)
        all_axes.append(panel)
    if seismic is not None:
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='gray'), ax=all_axes, shrink=.8, pad=.012, aspect=38)
        colorbar.set_label('Seismic amplitude', fontsize=9)
        colorbar.ax.tick_params(labelsize=8)
    if len(palette) <= 12:
        legend = [Line2D([], [], linestyle='', marker='o', color=value, markersize=5,
                         label='Unassigned' if label == 0 else f'Instance {label}') for label, value in sorted(palette.items())]
        fig.legend(handles=legend, loc='outside lower center', ncol=min(6, len(legend)), frameon=False, fontsize=9)
    else:
        fig.legend(handles=[Line2D([], [], linestyle='', marker='o', color=palette[0], markersize=5, label='Unassigned')],
                   title='Colors distinguish global instances; IDs are available in the interactive view.',
                   loc='outside lower center', frameon=False, fontsize=9)
    suffix = 'with seismic background' if seismic is not None else 'without seismic background'
    fig.suptitle(f'hard0125 | {name} | stitched full dataset | {suffix}', fontsize=10)
    # Enlarging the view must not crop any of the original foreground points.
    fig.canvas.draw()
    fig.set_layout_engine('none')
    z_label = ax.zaxis.label
    if name == 'f3d':
        endpoints = ax.transAxes.inverted().transform(ax.transData.transform(ax.zaxis.line.get_xydata()))
        top_endpoint = endpoints[np.argmax(endpoints[:, 1])]
        z_label = ax.text2D(top_endpoint[0]+.025, top_endpoint[1]+.04, 'timeline',
                            transform=ax.transAxes, ha='center', va='bottom', fontsize=9, in_layout=False)
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    z_label_bounds = z_label.get_window_extent(renderer)
    assert not z_label_bounds.overlaps(all_axes[1].yaxis.label.get_window_extent(renderer)), 'Adjacent axis labels overlap'
    assert all(not z_label_bounds.overlaps(tick.get_window_extent(renderer))
               for tick in ax.zaxis.get_ticklabels()), '3D axis label overlaps tick labels'
    points = np.column_stack(ax.collections[-1]._offsets3d)
    depth, height, width = labels.shape
    corners = np.array(np.meshgrid([0,width-1], [0,height-1], [0,depth-1])).reshape(3,-1).T
    points = np.vstack((points, corners))
    projected = np.column_stack(proj3d.proj_transform(*points.T, ax.get_proj())[:2])
    display = ax.transData.transform(projected)
    bounds = ax.get_window_extent()
    assert ((display[:, 0] >= bounds.x0) & (display[:, 0] <= bounds.x1)
            & (display[:, 1] >= bounds.y0) & (display[:, 1] <= bounds.y1)).all(), '3D view crops foreground points'
    fig.savefig(folder/'full_instances.png', dpi=args.dpi)
    pdf = ROOT/'output/pdf'/f'hard0125_{name}_overlap_full.pdf'
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, dpi=args.dpi)
    plt.close(fig)
    fig = plt.figure(figsize=(10.5, 7.2), layout='constrained')
    ax = fig.add_subplot(projection='3d', computed_zorder=False)
    draw_full_3d(ax, labels, foreground, palette, selected, seismic, norm, STATIC_3D_ZOOM[name])
    ax.set_title(f'hard0125 | {name} | {len(selected):,} points | {len(palette)-1} global instances', fontsize=14)
    fig.savefig(folder/'full_3d.png', dpi=args.dpi)
    plt.close(fig)
    return pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--datasets', choices=['f3d', 'A2'], nargs='+', default=['f3d', 'A2'])
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    rows = []
    for name in args.datasets:
        folder = args.results/name
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        report = json.loads((folder/'stitch_report.json').read_text(encoding='utf-8'))
        if sha256(folder/'labels.npy') != report['labels_sha256']:
            raise ValueError('Stitched labels differ from the saved report')
        labels, foreground = np.load(folder/'labels.npy'), np.load(folder/'binary.npy') > 0
        assert labels.shape == foreground.shape and not labels[~foreground].any()
        selected = np.flatnonzero(foreground)
        xyz = tuple((np.array(labels.shape[::-1])-1)//2)
        palette, palette_report = neighbor_palette(labels, xyz)
        assert len(palette)-1 == report['final_instances']
        (folder/'instance_palette.json').write_text(json.dumps(palette_report,ensure_ascii=False,indent=2),encoding='utf-8')
        if name == 'f3d':
            seismic_path = Path(manifest['source_pcd']).parent/'gxl.dat'
            raw = np.memmap(seismic_path, dtype='<f4', mode='r', shape=(512, 384, 128))
            origin = manifest['origin_xyz']
            crop = tuple(slice(start, start+length) for start, length in zip(origin, labels.shape[::-1]))
            seismic = raw[crop].transpose(2, 1, 0)
            if seismic.shape != labels.shape or not np.isfinite(seismic).all():
                raise ValueError('F3D seismic shape/values do not match the PCD grid')
            vlim = float(np.percentile(np.abs(seismic), 99))
        else:
            seismic_path, seismic, vlim = None, None, 1.
        plot_args = SimpleNamespace(run_name='hard0125', background_gap=0, plane_opacity=.35,
                                    surface_step=1, overlay_alpha=.85 if seismic is not None else 1., dpi=args.dpi,
                                    axis_names=visual.REAL_AXIS_NAMES, slice_line_radius=SLICE_LINE_RADIUS)
        pdf = render_static(folder, name, labels, foreground, palette, selected, seismic, xyz, vlim, args)
        visual.save_interactive(folder/'full_instances.html', name, {'final': labels}, foreground,
                                {'final': palette}, selected, seismic, xyz, vlim, plot_args,
                                [('final', 'Stitched instances')])
        info = dict(dataset=name, foreground_points=len(selected), original_pcd_points=manifest['point_count'],
                    display_sampling=False, instance_count=len(palette)-1,
                    unassigned_foreground=report['unassigned_foreground_voxels'],
                    source_pcd=manifest['source_pcd'], origin_xyz=manifest['origin_xyz'],
                    shape_zyx=list(labels.shape), slice_xyz=[int(value) for value in xyz],
                    plot_axis_names=visual.REAL_AXIS_NAMES,
                    plot_axis_unit='sample/trace index; not milliseconds or survey line numbers',
                    axis_mapping_basis='F3D original dimensions; A2 follows the PCD plotting convention without survey headers.',
                    seismic_file=str(seismic_path) if seismic_path is not None else None,
                    seismic_sha256=sha256(seismic_path) if seismic_path is not None else None,
                    seismic_native_shape_xyz=[512, 384, 128] if seismic_path is not None else None,
                    seismic_conversion='Native [X,Y,Z] -> plotting [Z,Y,X]' if seismic_path is not None else None,
                    three_d_background_source_xyz=[0, labels.shape[1]-1, labels.shape[0]-1] if seismic_path is not None else None,
                    background_gap=0, static_pdf=str(pdf), static_layout='2 by 2',
                    static_figure_size_mm=[173.8,STATIC_HEIGHT_MM[name]],
                    static_3d_zoom=STATIC_3D_ZOOM[name], static_column_width_ratios=STATIC_COLUMN_RATIOS[name],
                    static_row_height_ratios=STATIC_ROW_RATIOS[name], static_grid_gap=STATIC_GRID_GAP,
                    static_column_gap=STATIC_COLUMN_GAP[name],
                    static_layout_locked_before_export=True,
                    static_slice_anchors={'XY': 'S', 'YZ': 'N', 'XZ': 'N'},
                    static_dpi=args.dpi, static_foreground_projection_not_cropped=True,
                    two_d_display_line_radius=SLICE_LINE_RADIUS,
                    two_d_line_style='Nearest foreground color within one voxel; display only, original labels unchanged',
                    instance_palette_file=str(folder/'instance_palette.json'),
                    instance_palette_method=palette_report['method'],
                    note='All occupied PCD voxels are shown. A2 has no seismic texture as requested. Gray denotes unassigned foreground.')
        (folder/'visualization_metadata.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'VISUALIZED {name}: {len(selected):,} full foreground points; {len(palette)-1} instances; seismic={seismic is not None}', flush=True)
    for name in ('f3d', 'A2'):
        metadata_path = args.results/name/'visualization_metadata.json'
        if metadata_path.is_file():
            info = json.loads(metadata_path.read_text(encoding='utf-8'))
            rows.append(f'<tr><td>{name}</td><td>{info["foreground_points"]:,}</td><td>{info["instance_count"]}</td><td><a href="{name}/full_3d.png">Full 3D PNG</a></td><td><a href="{name}/full_instances.png">3D and slices PNG</a></td><td><a href="{name}/full_instances.html">Interactive 3D and slices</a></td></tr>')
    (args.results/'index.html').write_text('<!doctype html><html><meta charset="utf-8"><title>Stitched real fault instances</title><style>body{font-family:Arial;max-width:1000px;margin:30px auto}td,th{padding:10px;border:1px solid #ccc}table{border-collapse:collapse}</style><h1>hard0125: full F3D and A2 segmentation</h1><p>Overlapping 128-cube inference; global instance stitching; all foreground points. F3D uses aligned seismic amplitude textures. A2 has no seismic background. Gray: unassigned foreground. No quantitative accuracy claim without reference labels.</p><table><tr><th>Dataset</th><th>Full foreground points</th><th>Global instances</th><th colspan="3">Views</th></tr>'+''.join(rows)+'</table></html>', encoding='utf-8')


if __name__ == '__main__':
    main()

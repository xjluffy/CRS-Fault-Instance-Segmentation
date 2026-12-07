"""Seismic slices and aligned pre/post-PCA fault instances from saved predictions.

The original array convention is [Z,Y,X]. Three-dimensional seismic textures
form rear background walls at the volume boundary; all input foreground points are shown.
Two-dimensional panels use true slices. No inference or data modification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.lines import Line2D
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Reuse the existing pre/post-PCA color mapping; never sample foreground points.
from visualize_predictions import palettes

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'net_result/C2R_Consensus_FIS_Minimal/runs/hard0125'
GRAY_SCALE = [[0, 'rgb(0,0,0)'], [1, 'rgb(255,255,255)']]
STAGES = [('pre_pca', 'Before PCA'), ('post_pca', 'After PCA')]
DEFAULT_SLICE_XYZ = (0, 0, 0)
# Internal array indices remain unchanged. Native synthetic files store time last;
# the real PCD view uses X/Y/Z as xline/inline/timeline (A2 is a stated convention).
SYNTHETIC_AXIS_NAMES = {'X': 'timeline', 'Y': 'inline', 'Z': 'xline'}
REAL_AXIS_NAMES = {'X': 'xline', 'Y': 'inline', 'Z': 'timeline'}
PLANE_AXES = {'XY': ('X', 'Y'), 'YZ': ('Y', 'Z'), 'XZ': ('X', 'Z')}


def section_titles(xyz, axis_names):
    positions = dict(zip(('X', 'Y', 'Z'), xyz))
    fixed = {'XY': 'Z', 'YZ': 'X', 'XZ': 'Y'}
    sections = {'timeline': 'Time slice', 'inline': 'Inline section', 'xline': 'Xline section'}
    return {plane: f'{sections[axis_names[axis]]} ({axis_names[axis]} = {positions[axis]})'
            for plane, axis in fixed.items()}


def axis_title(name):
    return f'{name} (sample)' if name == 'timeline' else f'{name} (index)'


def read_float_volume(path, shape):
    values = np.fromfile(path, dtype=np.float32)
    if values.size != int(np.prod(shape)):
        raise ValueError(f'Wrong float32 volume size: {path}: {values.size}, expected {np.prod(shape)}')
    result = values.reshape(shape)
    if not np.isfinite(result).all():
        raise ValueError(f'Non-finite input values: {path}')
    return result


def resolve_seismic(data_root, sample_id, foreground):
    """Verify global synthetic IDs against the original same-name fault mask."""
    if not sample_id.startswith('syn_') or not sample_id[4:].isdigit():
        raise ValueError('Expected a synthetic sample ID, for example syn_0200')
    number = int(sample_id[4:])
    train_ids = sorted(int(path.stem) for path in (data_root / 'train/seis').glob('*.dat'))
    if not train_ids or train_ids != list(range(len(train_ids))):
        raise ValueError('Original train/seis file IDs must be contiguous from zero')
    train_count = len(train_ids)
    folder, source_id = ('train', number) if number < train_count else ('validation', number - train_count)
    seismic_path = data_root / folder / 'seis' / f'{source_id}.dat'
    fault_path = data_root / folder / 'fault' / f'{source_id}.dat'
    seismic = read_float_volume(seismic_path, foreground.shape)
    original_fault = read_float_volume(fault_path, foreground.shape) > .5
    if not np.array_equal(original_fault, foreground):
        mismatch = int(np.count_nonzero(original_fault != foreground))
        raise ValueError(f'Seismic/fault-to-prediction alignment failed: {fault_path}; {mismatch} voxels differ')
    return seismic, dict(seismic_file=str(seismic_path.resolve()),
                         original_fault_file=str(fault_path.resolve()), source_dataset=folder,
                         source_id=source_id, original_train_count=train_count,
                         foreground_match=True, mismatch_voxels=0)


def extract_planes(volume, xyz):
    """Rows/columns: XY=[Y,X], YZ=[Z,Y], XZ=[Z,X]."""
    x, y, z = xyz
    return {'XY': volume[z, :, :], 'YZ': volume[:, :, x], 'XZ': volume[:, y, :]}


def plane_coordinates(shape, xyz):
    depth, height, width = shape
    x, y, z = xyz
    xx, yy = np.meshgrid(np.arange(width), np.arange(height))
    yy2, zz2 = np.meshgrid(np.arange(height), np.arange(depth))
    xx3, zz3 = np.meshgrid(np.arange(width), np.arange(depth))
    return {'XY': (xx, yy, np.full_like(xx, z)),
            'YZ': (np.full_like(yy2, x), yy2, zz2),
            'XZ': (xx3, np.full_like(xx3, y), zz3)}


def background_geometry(seismic, gap):
    """Rear faces for the X-positive/Y-negative view with downward Z.

    Texture samples come from actual boundary voxels. Panels meet at the
    volume boundary by default; an optional gap only changes their display.
    """
    depth, height, _ = seismic.shape
    source_xyz = (0, height-1, depth-1)
    display_xyz = (-gap, height-1+gap, depth-1+gap)
    return (extract_planes(seismic, source_xyz),
            plane_coordinates(seismic.shape, display_xyz), source_xyz, display_xyz)


def surface_index(shape, step):
    # Include the last voxel so display sampling covers the complete slice.
    return np.ix_(*[np.unique(np.r_[np.arange(0, length, step), length-1]) for length in shape])


def rgba_labels(labels, foreground, palette, opacity):
    rgba = np.zeros((*labels.shape, 4), dtype=np.float32)
    for label in np.unique(labels[foreground]):
        mask = foreground & (labels == label)
        rgba[mask, :3] = palette[int(label)]
        rgba[mask, 3] = opacity
    return rgba


def thicken_slice_labels(labels, foreground, radius=0):
    """Expand only the display overlay, preserving all original foreground labels."""
    if radius <= 0 or not foreground.any():
        return labels, foreground
    from scipy.ndimage import distance_transform_edt
    distance, nearest = distance_transform_edt(~foreground, return_indices=True)
    display_mask = distance <= radius
    display_labels = labels.copy()
    added = display_mask & ~foreground
    display_labels[added] = labels[tuple(nearest[:, added])]
    return display_labels, display_mask


def configure_fonts():
    for filename in ('times.ttf', 'timesbd.ttf', 'timesi.ttf'):
        font_manager.fontManager.addfont(str(Path('C:/Windows/Fonts') / filename))
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titlesize': 11})


def add_static_3d(ax, labels, foreground, palette, selected, seismic_planes,
                  coordinates, norm, plane_opacity, surface_step, background_gap,
                  axis_names=SYNTHETIC_AXIS_NAMES):
    # Render highlighted fault points above the slice planes for visibility.
    for name, image in seismic_planes.items():
        xs, ys, zs = coordinates[name]
        step = surface_index(image.shape, surface_step)
        ax.plot_surface(xs[step], ys[step], zs[step],
                        facecolors=plt.get_cmap('gray')(norm(image[step])),
                        rstride=1, cstride=1, shade=False, antialiased=False,
                        linewidth=0, alpha=plane_opacity, zorder=1, rasterized=True)
        # Outline each background panel; no seismic samples are extrapolated.
        corners = np.array([[xs[0, 0], ys[0, 0], zs[0, 0]],
                            [xs[0, -1], ys[0, -1], zs[0, -1]],
                            [xs[-1, -1], ys[-1, -1], zs[-1, -1]],
                            [xs[-1, 0], ys[-1, 0], zs[-1, 0]],
                            [xs[0, 0], ys[0, 0], zs[0, 0]]])
        ax.plot(*corners.T, color='#687681', linewidth=.55, alpha=.75, zorder=2)
    z, y, x = np.unravel_index(selected, foreground.shape)
    point_colors = np.array([palette[int(label)] for label in labels.ravel()[selected]])
    ax.scatter(x, y, z, c=point_colors, s=.22, depthshade=False, linewidths=0,
               alpha=1.0, zorder=3, rasterized=True)
    depth, height, width = labels.shape
    ax.set(xlabel=axis_names['X'], ylabel=axis_names['Y'], zlabel=axis_names['Z'],
           xlim=(-background_gap, width-1), ylim=(0, height-1+background_gap),
           zlim=(depth-1+background_gap, 0))
    ax.set_xticks([0, 32, 64, 96, width-1])
    ax.set_yticks([0, 32, 64, 96, height-1])
    ax.set_zticks([0, 32, 64, 96, depth-1])
    ax.set_box_aspect((width, height, depth))
    ax.view_init(elev=24, azim=-55)
    ax.tick_params(labelsize=8, pad=0)
    ax.xaxis.labelpad = ax.yaxis.labelpad = ax.zaxis.labelpad = 0
    ax.grid(False)


def save_static(path, sample, volumes, foreground, stage_maps, selected, seismic,
                xyz, vlim, args, stages, save_pdf=True):
    configure_fonts()
    nrows = len(stages)
    fig = plt.figure(figsize=(16.4, 4.7*nrows), layout='constrained')
    grid = fig.add_gridspec(nrows, 4, wspace=.14, hspace=.08)
    seismic_planes = extract_planes(seismic, xyz)
    background_seismic_planes, coordinates, _, _ = background_geometry(seismic, args.background_gap)
    foreground_planes = extract_planes(foreground, xyz)
    norm = colors.Normalize(vmin=-vlim, vmax=vlim, clip=True)
    all_axes = []
    axis_names = getattr(args, 'axis_names', SYNTHETIC_AXIS_NAMES)
    titles = section_titles(xyz, axis_names)
    for row, (key, stage_title) in enumerate(stages):
        labels, palette = volumes[key], stage_maps[key]
        count = len(np.unique(labels[labels > 0]))
        ax = fig.add_subplot(grid[row, 0], projection='3d', computed_zorder=False)
        add_static_3d(ax, labels, foreground, palette, selected, background_seismic_planes,
                      coordinates, norm, args.plane_opacity, args.surface_step, args.background_gap, axis_names)
        ax.set_title(f'{stage_title}: 3D view ({count} instances)', pad=9)
        all_axes.append(ax)
        label_planes = extract_planes(labels, xyz)
        for column, name in enumerate(('XY', 'YZ', 'XZ'), 1):
            panel = fig.add_subplot(grid[row, column])
            panel.imshow(seismic_planes[name], cmap='gray', norm=norm,
                         origin='upper', interpolation='bilinear')
            panel.imshow(rgba_labels(label_planes[name], foreground_planes[name], palette, args.overlay_alpha),
                         origin='upper', interpolation='nearest')
            horizontal, vertical = [axis_names[axis] for axis in PLANE_AXES[name]]
            panel.set(title=f'{stage_title}: {titles[name]}', xlabel=axis_title(horizontal), ylabel=axis_title(vertical))
            panel.set_xticks([0, 32, 64, 96, seismic_planes[name].shape[1]-1])
            panel.set_yticks([0, 32, 64, 96, seismic_planes[name].shape[0]-1])
            panel.tick_params(labelsize=8, length=2)
            all_axes.append(panel)
    sm = plt.cm.ScalarMappable(norm=norm, cmap='gray')
    colorbar = fig.colorbar(sm, ax=all_axes, shrink=.82, pad=.012, aspect=38)
    colorbar.set_label('Seismic amplitude', fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    legend_map = stage_maps[stages[0][0]]
    legend = [Line2D([], [], linestyle='', marker='o', color=c, markersize=5,
                     label='Unassigned' if label == 0 else f'Instance {label}')
              for label, c in sorted(legend_map.items())]
    if len(legend) <= 12:
        fig.legend(handles=legend, loc='outside lower center', ncol=min(6, len(legend)), frameon=False, fontsize=9)
    else:
        fig.legend(handles=[legend[0]], loc='outside lower center', frameon=False, fontsize=9,
                   title='Colors distinguish instances; IDs are available in the interactive view.')
    fig.suptitle(f'{args.run_name} | {sample} | seismic slices and fault instances', fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.png'), dpi=args.dpi)
    if save_pdf:
        fig.savefig(path.with_suffix('.pdf'), dpi=args.dpi)
    plt.close(fig)


def discrete_overlay(labels, foreground, palette):
    ids = sorted(palette)
    encoded = np.full(labels.shape, np.nan)
    scale = []
    for rank, label in enumerate(ids):
        encoded[foreground & (labels == label)] = rank
        rgb = tuple(round(channel*255) for channel in palette[label])
        scale.extend([(rank/len(ids), f'rgb{rgb}'), ((rank+1)/len(ids), f'rgb{rgb}')])
    return encoded, scale, len(ids)


def save_interactive(path, sample, volumes, foreground, stage_maps, selected, seismic, xyz, vlim, args,
                     stages=STAGES):
    axis_names = getattr(args, 'axis_names', SYNTHETIC_AXIS_NAMES)
    sections = section_titles(xyz, axis_names)
    names = ['3D view']+[sections[plane] for plane in ('XY', 'YZ', 'XZ')]
    nrows = len(stages)
    titles = [f'{title}: {name}' for _, title in stages for name in names]
    fig = make_subplots(rows=nrows, cols=4, specs=[[{'type': 'scene'}, {}, {}, {}]]*nrows,
                        subplot_titles=titles, horizontal_spacing=.035, vertical_spacing=.10)
    foreground_planes = extract_planes(foreground, xyz)
    seismic_planes = extract_planes(seismic, xyz) if seismic is not None else {}
    if seismic is not None:
        background_seismic_planes, coordinates, source_xyz, _ = background_geometry(seismic, args.background_gap)
    else:
        background_seismic_planes, coordinates, source_xyz = {}, {}, xyz
    z, y, x = np.unravel_index(selected, foreground.shape)
    for row, (key, title) in enumerate(stages, 1):
        labels, palette = volumes[key], stage_maps[key]
        for name, image in background_seismic_planes.items():
            xs, ys, zs = coordinates[name]
            step = surface_index(image.shape, args.surface_step)
            fig.add_trace(go.Surface(x=xs[step], y=ys[step], z=zs[step], surfacecolor=image[step],
                                    colorscale=GRAY_SCALE, cmin=-vlim, cmax=vlim,
                                    lighting=dict(ambient=1, diffuse=0, specular=0, fresnel=0, roughness=1),
                                    opacity=args.plane_opacity, showscale=False,
                                    name=f'{title}: background {name}', hoverinfo='skip',
                                    meta=dict(background_plane=name,
                                              source_slice={'XY': source_xyz[2], 'YZ': source_xyz[0], 'XZ': source_xyz[1]}[name])), row=row, col=1)
        values = labels.ravel()[selected]
        for label in np.unique(values):
            mask = values == label
            rgb = tuple(round(channel*255) for channel in palette[int(label)])
            fig.add_trace(go.Scatter3d(x=x[mask], y=y[mask], z=z[mask], mode='markers',
                                      marker=dict(size=.8, color=f'rgb{rgb}', opacity=1),
                                      name=f'{title}: {"unassigned" if label == 0 else "instance "+str(label)}',
                                      hovertemplate=axis_names['X']+'=%{x}, '+axis_names['Y']+'=%{y}, '+axis_names['Z']+'=%{z}<extra>%{fullData.name}</extra>'), row=row, col=1)
        label_planes = extract_planes(labels, xyz)
        for col, name in enumerate(('XY', 'YZ', 'XZ'), 2):
            horizontal, vertical = [axis_names[axis] for axis in PLANE_AXES[name]]
            image = seismic_planes[name] if seismic is not None else foreground_planes[name]
            if seismic is not None:
                fig.add_trace(go.Heatmap(z=image, coloraxis='coloraxis',
                                        hovertemplate=horizontal+'=%{x}, '+vertical+'=%{y}<br>Amplitude=%{z:.3f}<extra></extra>'), row=row, col=col)
            line_radius = getattr(args, 'slice_line_radius', 0)
            display_labels, display_mask = thicken_slice_labels(label_planes[name], foreground_planes[name], line_radius)
            encoded, scale, count = discrete_overlay(display_labels, display_mask, palette)
            instance_hover = 'Original voxel instance' if line_radius else 'Instance'
            fig.add_trace(go.Heatmap(z=encoded, zmin=-.5, zmax=count-.5, colorscale=scale,
                                    showscale=False, opacity=args.overlay_alpha, customdata=label_planes[name],
                                    meta=dict(display_line_radius=line_radius),
                                    hovertemplate=horizontal+'=%{x}, '+vertical+'=%{y}<br>'+instance_hover+'=%{customdata}<extra></extra>'), row=row, col=col)
            fig.update_xaxes(title_text=axis_title(horizontal), range=[-.5, image.shape[1]-.5], constrain='domain', row=row, col=col)
            axis_reference = fig.get_subplot(row, col).xaxis.plotly_name.replace('axis', '')
            fig.update_yaxes(title_text=axis_title(vertical), range=[image.shape[0]-.5, -.5],
                             scaleanchor=axis_reference, scaleratio=1, constrain='domain', row=row, col=col)
    scenes = ['scene' if row == 1 else f'scene{row}' for row in range(1, nrows+1)]
    for scene in scenes:
        fig.update_layout(**{scene: dict(aspectmode='data', camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2)),
                                         xaxis=dict(title=axis_names['X'], range=[-args.background_gap, foreground.shape[2]-1]),
                                         yaxis=dict(title=axis_names['Y'], range=[0, foreground.shape[1]-1+args.background_gap]),
                                         zaxis=dict(title=axis_names['Z'], range=[foreground.shape[0]-1+args.background_gap, 0]))})
    title_prefix = 'aligned seismic slices and ' if seismic is not None else ''
    fig.update_layout(title=f'{args.run_name} | {sample} | {title_prefix}fault instances',
                      height=930 if nrows == 2 else 550, margin=dict(l=25, r=30, t=70, b=95),
                      coloraxis=dict(colorscale=GRAY_SCALE, cmin=-vlim, cmax=vlim,
                                     showscale=seismic is not None,
                                     colorbar=dict(title='Amplitude', len=.8)),
                      legend=dict(orientation='h', y=-.12, font=dict(size=9)),
                      showlegend=sum(len(stage_maps[key]) for key, _ in stages) <= 20)
    sync = """
    const gd=document.getElementById('{plot_id}'); let busy=false;
    gd.on('plotly_relayout',e=>{
      if(busy)return; const key=Object.keys(e).find(k=>/^scene\\d*\\.camera$/.test(k));
      if(!key)return; busy=true; const update={};
      SCENE_IDS.forEach(s=>{update[s+'.camera']=e[key];});
      const eye=e[key].eye || {x:1.5,y:-1.5,z:1.2};
      const indices=[], visible=[];
      gd.data.forEach((t,i)=>{
        const plane=t.meta && t.meta.background_plane;
        if(!plane)return; indices.push(i);
        visible.push(plane==='XY' ? eye.z>=0 : plane==='YZ' ? eye.x>=0 : eye.y<=0);
      });
      Promise.all([Plotly.relayout(gd,update),indices.length ? Plotly.restyle(gd,{visible:visible},indices) : Promise.resolve()])
        .then(()=>busy=false,()=>busy=false);
    });
    """
    fig.write_html(path, include_plotlyjs=True, post_script=sync.replace('SCENE_IDS', json.dumps(scenes)))


def self_test():
    z, y, x = np.indices((3, 4, 5))
    volume = 100*z + 10*y + x
    planes = extract_planes(volume, (2, 1, 2))
    assert planes['XY'].shape == (4, 5) and planes['XY'][3, 4] == 234
    assert planes['YZ'].shape == (3, 4) and planes['YZ'][2, 3] == 232
    assert planes['XZ'].shape == (3, 5) and planes['XZ'][2, 4] == 214
    for name, (xs, ys, zs) in plane_coordinates(volume.shape, (2, 1, 2)).items():
        assert np.array_equal(volume[zs, ys, xs], planes[name])
        index = surface_index(planes[name].shape, 2)
        assert index[0][-1, 0] == planes[name].shape[0]-1
        assert index[1][0, -1] == planes[name].shape[1]-1
    boundary_coordinates = plane_coordinates(volume.shape, DEFAULT_SLICE_XYZ)
    assert not boundary_coordinates['XY'][2].any()
    assert not boundary_coordinates['YZ'][0].any()
    assert not boundary_coordinates['XZ'][1].any()
    for name, (xs, ys, zs) in boundary_coordinates.items():
        assert np.array_equal(volume[zs, ys, xs], extract_planes(volume, DEFAULT_SLICE_XYZ)[name])
    background_images, background_coords, source_xyz, display_xyz = background_geometry(volume, 2)
    assert source_xyz == (0, 3, 2) and display_xyz == (-2, 5, 4)
    assert np.array_equal(background_images['XY'], volume[2])
    assert np.array_equal(background_images['XZ'], volume[:, 3, :])
    assert np.array_equal(background_images['YZ'], volume[:, :, 0])
    assert np.all(background_coords['XY'][2] == 4)
    assert np.all(background_coords['XZ'][1] == 5)
    assert np.all(background_coords['YZ'][0] == -2)
    palette = {0: (.5, .5, .5), 7: (1, 0, 0)}
    label = np.array([[0, 7], [0, 0]])
    foreground = np.array([[False, True], [True, False]])
    rgba = rgba_labels(label, foreground, palette, .8)
    assert rgba[0, 0, 3] == 0 and np.isclose(rgba[1, 0, 3], .8)
    assert np.array_equal(rgba[0, 1, :3], [1, 0, 0])
    encoded, _, count = discrete_overlay(label, foreground, palette)
    assert np.isnan(encoded[0, 0]) and encoded[0, 1] == 1 and count == 2
    print('PASS: asymmetric axis orientation, texture-to-plane coordinates, background and unassigned handling')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-id', default='syn_0200')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--results-root', type=Path, default=RUN/'visualizations_20260924_pca15_4')
    parser.add_argument('--output', type=Path, default=RUN/'seismic_visualizations_background_no_gap_20261009')
    parser.add_argument('--run-name', default='hard0125')
    parser.add_argument('--slices', type=int, nargs=3, metavar=('X', 'Y', 'Z'),
                        help='2D slice positions; default 0 0 0. 3D textures remain on the rear background walls.')
    parser.add_argument('--overlay-alpha', type=float, default=.85)
    parser.add_argument('--plane-opacity', type=float, default=.35)
    parser.add_argument('--background-gap', type=int, default=0,
                        help='Optional outward display gap, in voxel-coordinate units; default 0 makes panels meet.')
    parser.add_argument('--surface-step', type=int, default=1)
    parser.add_argument('--dpi', type=int, default=180)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 0 < args.overlay_alpha <= 1 or not 0 < args.plane_opacity <= 1:
        parser.error('Overlay and plane opacities must be in (0,1]')
    if args.surface_step < 1 or args.dpi < 1 or args.background_gap < 0:
        parser.error('Invalid surface step, DPI or background gap')
    source_folder = args.results_root / args.split / args.sample_id
    archive_path = source_folder/'volumes.npz'
    with np.load(archive_path, allow_pickle=False) as archive:
        binary = archive['binary'].copy()
        volumes = {key: archive[key].copy() for key, _ in STAGES}
    foreground = binary > 0
    if binary.ndim != 3 or not np.isin(binary, [0, 1]).all():
        raise ValueError('Saved binary must be a 3D binary volume')
    for labels in volumes.values():
        if labels.shape != binary.shape or not np.isfinite(labels).all() or (labels < 0).any():
            raise ValueError('Invalid saved instance volume')
        if not np.equal(labels, np.floor(labels)).all() or labels[~foreground].any():
            raise ValueError('Instance labels must be integers supported by the foreground')
    expected_binary = read_float_volume(args.data_root/'dsr_fis/binary'/f'{args.sample_id}.dat', binary.shape) > .5
    if not np.array_equal(expected_binary, foreground):
        raise ValueError('Saved prediction binary does not match the dataset binary')
    seismic, alignment = resolve_seismic(args.data_root, args.sample_id, foreground)
    xyz = tuple(args.slices or DEFAULT_SLICE_XYZ)
    if any(index < 0 or index >= limit for index, limit in zip(xyz, binary.shape[::-1])):
        parser.error('Slice indices are out of bounds; order is X Y Z')
    vlim = float(np.percentile(np.abs(seismic), 99))
    if vlim <= 0:
        raise ValueError('Seismic amplitude contrast is zero')
    before, after, mapping = palettes(volumes['pre_pca'], volumes['post_pca'])
    stage_maps = {'pre_pca': before, 'post_pca': after}
    selected = np.flatnonzero(foreground)
    assert len(selected) == int(foreground.sum())
    output_folder = args.output/args.split/args.sample_id
    output_folder.mkdir(parents=True, exist_ok=True)
    save_static(output_folder/'seismic_comparison', args.sample_id, volumes, foreground,
                stage_maps, selected, seismic, xyz, vlim, args, STAGES)
    save_static(output_folder/'post_pca_seismic', args.sample_id, volumes, foreground,
                stage_maps, selected, seismic, xyz, vlim, args, [STAGES[1]], save_pdf=False)
    save_interactive(output_folder/'seismic_views.html', args.sample_id, volumes, foreground,
                     stage_maps, selected, seismic, xyz, vlim, args)
    source_manifest = args.results_root/'manifest.json'
    provenance = json.loads(source_manifest.read_text(encoding='utf-8')) if source_manifest.exists() else {}
    seismic_path = Path(alignment['seismic_file'])
    _, _, background_source, background_display = background_geometry(seismic, args.background_gap)
    info = dict(sample_id=args.sample_id, split=args.split, run_name=args.run_name,
                saved_prediction_file=str(archive_path.resolve()), alignment=alignment,
                shape=list(binary.shape), axes='array[Z,Y,X]; X=axis2, Y=axis1, Z=axis0',
                plot_axis_names=SYNTHETIC_AXIS_NAMES, plot_axis_unit='sample/trace index; not milliseconds or survey line numbers',
                slice_indices=dict(X=xyz[0], Y=xyz[1], Z=xyz[2]), slice_type='co-located true slices, not projections',
                three_d_texture_plane_indices=dict(X=background_source[0], Y=background_source[1], Z=background_source[2]),
                three_d_texture_planes=dict(XY=f'Z={background_display[2]}', XZ=f'Y={background_display[1]}', YZ=f'X={background_display[0]}'),
                background_gap=args.background_gap,
                three_d_texture_geometry='Rear display panels; texture samples come from actual boundary slices.',
                interactive_occlusion_policy='Hide background panels if camera rotation moves them to the foreground.',
                amplitude_clip_percentile=99, amplitude_limits=[-vlim, vlim],
                overlay_alpha=args.overlay_alpha, texture_plane_opacity=args.plane_opacity,
                texture_surface_step=args.surface_step, displayed_foreground_points=len(selected),
                foreground_sampling=False,
                foreground_voxels=int(foreground.sum()), full_resolution_2d=True,
                instance_counts={key: len(np.unique(volume[volume>0])) for key, volume in volumes.items()},
                unassigned_voxels={key:int(np.count_nonzero(foreground & (volume==0))) for key, volume in volumes.items()},
                colors_pre=before, colors_post=after, post_to_pre_voxel_counts=mapping,
                checkpoint=provenance.get('checkpoint'), checkpoint_epoch=provenance.get('checkpoint_epoch'),
                checkpoint_sha256=provenance.get('checkpoint_sha256'),
                pca_angle=provenance.get('pca_angle'), pca_distance=provenance.get('pca_distance'),
                seismic_sha256=hashlib.sha256(seismic_path.read_bytes()).hexdigest(),
                saved_prediction_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                new_inference_run=False)
    (output_folder/'seismic_metadata.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key:info[key] for key in ('sample_id', 'alignment', 'slice_indices', 'three_d_texture_planes',
                                              'displayed_foreground_points', 'foreground_voxels', 'instance_counts', 'checkpoint_epoch')},
                     ensure_ascii=False, indent=2))
    print(f'DONE: {output_folder}')


if __name__ == '__main__':
    main()

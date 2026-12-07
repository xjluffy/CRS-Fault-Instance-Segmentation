"""A/B与训练代码严格共识核心的交互三联图；不读取clean、不修改数据。"""
from __future__ import annotations

import argparse
import colorsys
import json
import sys
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code' / '3D_single_net'))
from dsr_analyze_pseudo_consensus import read_binary, read_instance_labels
from dsr_pair_sampler import build_strict_consensus_core_mask


def partition(a, b, foreground, threshold):
    # 直接调用训练函数，保留各来源单独有效域上的IoU分母定义。
    core = build_strict_consensus_core_mask(
        torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(foreground),
        minimum_iou=threshold,
    ).numpy()
    labels = np.zeros(a.shape, dtype=np.int64)
    pairs, inverse = np.unique(np.column_stack((a[core], b[core])),
                               axis=0, return_inverse=True)
    labels[core] = inverse + 1
    return labels, pairs


def color(index):
    rgb = colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.70, 0.85)
    return 'rgb(%d,%d,%d)' % tuple(round(x * 255) for x in rgb)


def visualize(args):
    manifest = args.data_root / 'splits.json'
    shape = args.shape
    if shape is None:
        if not manifest.exists():
            raise ValueError('没有splits.json，请用 --shape D H W 指定尺寸')
        shape = json.loads(manifest.read_text(encoding='utf-8'))['volume_shape']
    foreground = read_binary(args.data_root / 'binary' / f'{args.sample_id}.dat', shape)
    a = read_instance_labels(args.data_root / 'pseudo_a' / f'{args.sample_id}.dat', shape)
    b = read_instance_labels(args.data_root / 'pseudo_b' / f'{args.sample_id}.dat', shape)
    core, matches = partition(a, b, foreground, args.min_iou)
    # DAT只保存编号，不保存颜色：各面板直接按自身原始/核心编号着色，
    # 不再根据A/B匹配结果重排颜色。跨图同色不代表实例对应。
    maps = [{0: '#bbbbbb'}, {0: '#bbbbbb'}, {0: '#cccccc'}]
    for volume, mapping in zip((a, b, core), maps):
        for label in np.unique(volume[foreground]):
            if int(label) not in mapping:
                mapping[int(label)] = color(int(label))
    indices = np.flatnonzero(foreground)
    full_count = len(indices)
    if args.max_points and len(indices) > args.max_points:
        indices = np.sort(np.random.default_rng(args.seed).choice(
            indices, args.max_points, replace=False))
    xyz = np.column_stack(np.unravel_index(indices, shape))
    fig = make_subplots(rows=1, cols=3, specs=[[{'type': 'scene'}] * 3],
                        subplot_titles=['伪标签 A', '伪标签 B', '严格共识核心（非真值保证）'])
    values = [volume.ravel()[indices] for volume in (a, b, core)]
    for column, (labels, mapping) in enumerate(zip(values, maps), 1):
        for positive in (True, False):
            mask = labels > 0 if positive else labels == 0
            coords = xyz[mask]
            if not len(coords):
                continue
            custom = np.column_stack((values[0][mask], values[1][mask], values[2][mask]))
            fig.add_trace(go.Scatter3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2], mode='markers',
                marker=dict(size=args.point_size,
                            color=[mapping[int(v)] for v in labels[mask]],
                            opacity=1 if positive else 0.12),
                name=('实例' if positive else ('核心外前景' if column == 3 else '无有效标签前景')),
                showlegend=not positive,
                customdata=custom,
                hovertemplate='坐标=(%{x},%{y},%{z})<br>A=%{customdata[0]}'
                              '<br>B=%{customdata[1]}<br>核心ID=%{customdata[2]}<extra></extra>',
            ), row=1, col=column)
    coverage = np.count_nonzero(core) / max(full_count, 1)
    fig.update_layout(
        title=f'{args.sample_id} | 核心/全部前景={coverage:.1%} | IoU≥{args.min_iou:g}'
              f' | 显示 {len(indices):,}/{full_count:,} 前景点',
        height=780, margin=dict(l=0, r=0, b=95, t=90),
        annotations=list(fig.layout.annotations) + [dict(
            text='A/B按各自原始编号着色；核心按识别后编号着色。跨图同色不表示匹配或正确性。灰色：未标注或核心外前景。'
                 '<br>拖动任一视图同步视角；图例可隐藏灰色点。仅显示抽样，核心计算使用全部体素。',
            x=0.5, y=-0.07, xref='paper', yref='paper', showarrow=False)],
    )
    for k in range(1, 4):
        scene = 'scene' if k == 1 else f'scene{k}'
        fig.update_layout(**{scene: dict(
            aspectmode='data', camera=dict(eye=dict(x=1.4, y=1.4, z=1.2)),
            xaxis=dict(title='voxel 1', range=[0, shape[0]-1]),
            yaxis=dict(title='voxel 2', range=[0, shape[1]-1]),
            zaxis=dict(title='voxel 3', range=[0, shape[2]-1]))})
    sync = """
    const gd = document.getElementById('{plot_id}');
    let syncing = false;
    gd.on('plotly_relayout', function(event) {
      if (syncing) return;
      const key = Object.keys(event).find(k => /^scene[23]?\\.camera$/.test(k));
      if (!key) return;
      const update = {};
      ['scene','scene2','scene3'].forEach(s => {update[s+'.camera'] = event[key];});
      syncing = true;
      Plotly.relayout(gd, update).then(() => {syncing=false;}, () => {syncing=false;});
    });
    """
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f'{args.sample_id}_ab_core.html'
    fig.write_html(path, include_plotlyjs=True, post_script=sync)
    report = dict(sample_id=args.sample_id, shape=list(shape), foreground_points=full_count,
                  displayed_points=len(indices), strict_core_points=int(np.count_nonzero(core)),
                  strict_core_coverage=coverage, min_iou=args.min_iou,
                  pseudo_a_unlabelled=int(np.count_nonzero(foreground & (a == 0))),
                  pseudo_b_unlabelled=int(np.count_nonzero(foreground & (b == 0))),
                  matches=[dict(core_id=k, pseudo_a=int(ai), pseudo_b=int(bi),
                                points=int(np.count_nonzero(core == k)))
                           for k, (ai, bi) in enumerate(matches, 1)])
    path.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    print(f'核心覆盖率: {coverage:.2%}; 匹配实例: {len(matches)}; HTML: {path}', flush=True)
    if not args.no_open:
        webbrowser.open(path.resolve().as_uri())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-id', help='例如syn_0180；省略时在终端交互输入')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data' / 'dsr_fis')
    parser.add_argument('--output', type=Path, default=ROOT / 'net_result' / 'PSEUDO_AB_CORE_VIEW')
    parser.add_argument('--shape', type=int, nargs=3)
    parser.add_argument('--min-iou', type=float, default=0.5)
    parser.add_argument('--max-points', type=int, default=60000, help='仅限制显示点数；0显示全部')
    parser.add_argument('--point-size', type=float, default=2)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    args.sample_id = (args.sample_id or input('输入样本名（如syn_0180）：')).strip()
    if not args.sample_id or Path(args.sample_id).name != args.sample_id or any(
            c in args.sample_id for c in '/\\:'):
        parser.error('请输入样本名，而不是路径')
    if not 0 < args.min_iou <= 1 or args.max_points < 0 or args.point_size <= 0:
        parser.error('IoU需在(0,1]，显示点数非负，点大小为正')
    if args.shape is not None and any(s <= 0 for s in args.shape):
        parser.error('体积尺寸必须为正')
    visualize(args)


if __name__ == '__main__':
    main()

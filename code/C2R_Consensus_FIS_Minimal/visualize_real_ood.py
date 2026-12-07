"""Render saved OOD binary/pre-PCA/post-PCA volumes using the shared full-point visualizer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from plotly.offline import get_plotlyjs
from visualize_predictions import save_panel, interactive, palettes

ROOT = Path(__file__).resolve().parents[2]


def read_volume(path, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f'Source hash mismatch: {path}')
    values = np.fromfile(path, dtype='<f4').reshape(128,128,128)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.rint(values)):
        raise ValueError(f'Invalid labels: {path}')
    return values.astype(np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'net_result/C2R_Consensus_FIS_Minimal/runs/hard0125/ood_zhenshi_128_pca15_4')
    args = parser.parse_args()
    report = json.loads((args.results/'report.json').read_text(encoding='utf-8'))
    dataset = Path(report['dataset'])
    manifest_path = dataset/'manifest.json'
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != report['dataset_manifest_sha256']:
        raise ValueError('Dataset manifest differs from inference')
    dataset_info = json.loads(manifest_path.read_text(encoding='utf-8'))
    records = {v['sample_id']:v for v in report['samples']}
    assert set(records) == {v['sample_id'] for v in dataset_info['samples']}
    output = args.results/'visualizations'
    output.mkdir(parents=True, exist_ok=True)
    (output/'plotly.min.js').write_text(get_plotlyjs(),encoding='utf-8')
    entries, rows = [], []
    for number, record in enumerate(dataset_info['samples'],1):
        sample = record['sample_id']; prediction = records[sample]
        binary = read_volume(dataset/record['binary'],record['binary_sha256'])
        assert set(np.unique(binary)) <= {0,1}
        pre, post = [read_volume(Path(prediction[stage]['path']),prediction[stage]['sha256']) for stage in ('pre_pca','post_pca')]
        foreground = binary > 0
        assert not np.any(pre[~foreground]) and not np.any(post[~foreground])
        selected = np.flatnonzero(foreground)
        before, after, mapping = palettes(pre,post)
        input_map = {0:(.65,.65,.65),1:(.17,.23,.31)}
        folder = output/'ood'/sample
        folder.mkdir(parents=True,exist_ok=True)
        paths = (output/'binary/ood'/f'{sample}.png',folder/'pre_pca.png',folder/'post_pca.png')
        for volume, palette, path, stage in zip((binary,pre,post),(input_map,before,after),paths,('Binary input','Before PCA','After PCA')):
            save_panel(path,sample,stage,volume,foreground,palette,selected,150)
        interactive(folder/'views.html',sample,(binary,pre,post),foreground,(input_map,before,after),selected)
        entry = dict(**record,display_points=len(selected),pre_instances=len(before)-1,post_instances=len(after)-1,
                     colors_pre=before,colors_post=after,post_to_pre_voxel_counts=mapping)
        (folder/'metadata.json').write_text(json.dumps(entry,indent=2),encoding='utf-8')
        entries.append(entry)
        rows.append(f'<tr><td>{sample}</td><td>{record["start_zyx"]}</td><td>{record["valid_shape_zyx"]}</td><td><a href="ood/{sample}/views.html">Interactive 3D + projections</a></td><td><a href="binary/ood/{sample}.png">Binary</a></td><td><a href="ood/{sample}/pre_pca.png">Before ({len(before)-1})</a></td><td><a href="ood/{sample}/post_pca.png">After ({len(after)-1})</a></td></tr>')
        print(f'[{number}/{len(records)}] {sample}: {len(selected)} points, {len(before)-1} -> {len(after)-1}',flush=True)
    config = report['config']
    angle = config['inference_pca_merge_max_normal_angle_degrees']
    distance = config['inference_pca_merge_max_centroid_normal_projection']
    (output/'manifest.json').write_text(json.dumps(dict(inference_report=str((args.results/'report.json').resolve()),
        checkpoint_sha256=report['checkpoint_sha256'],max_display_points=0,volumes=entries),indent=2),encoding='utf-8')
    (output/'index.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>hard0125 OOD visualization</title><style>body{font:15px Arial;margin:24px}td,th{padding:8px;border-bottom:1px solid #ddd}a{color:#1657a0}</style></head><body>'
        f'<h1>hard0125 OOD | epoch {report["checkpoint_epoch"]} | PCA {angle} degrees / {distance} voxels</h1>'
        '<p>全部前景点，不抽样。每块提供二值输入、PCA 前后分区的三维及 XY/XZ/YZ 投影。坐标为块内体素索引；起点及有效尺寸按 [Z,Y,X] 记录，边缘补零区域保留。</p>'
        '<p>实例编号与颜色仅在块内有意义，未做跨块拼接。灰色为未分配实例的前景；二维投影显示低索引方向遇到的第一个前景体素。无人工参考标签，不据此报告分割精度。</p>'
        '<table><tr><th>Block</th><th>Start ZYX</th><th>Valid shape ZYX</th><th>Interactive</th><th>Input</th><th>Pre-PCA</th><th>Post-PCA</th></tr>'
        +''.join(rows)+'</table></body></html>',encoding='utf-8')
    print(f'DONE: {output / "index.html"}',flush=True)


if __name__ == '__main__':
    main()

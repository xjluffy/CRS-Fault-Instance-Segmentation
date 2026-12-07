"""Redraw all previously visualized test partitions with seismic backgrounds.

Read saved predictions only. Keep every input foreground point and the
original partitions, using the shared no-gap seismic visualization functions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import time
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

from visualize_predictions import color, palettes
import visualize_seismic_instances as visual

ROOT = visual.ROOT
DEFAULT_OUTPUT = ROOT/'net_result/seismic_test_visualizations_20261009'
SAMPLES = [f'syn_{i:04d}' for i in range(200, 220)]
SHAPE = (128, 128, 128)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def discover_jobs(output):
    manifests = [ROOT/'net_result/C2R_Consensus_FIS_Minimal/runs/hard0125/visualizations_20260924_pca15_4/manifest.json']
    manifests += sorted((ROOT/'net_result/baseline_test_visualizations_20260924').rglob('manifest.json'))
    manifests += sorted((ROOT/'net_result/Seed_RANSAC_MLS').rglob('visualization_manifest.json'))
    manifests += sorted((ROOT/'net_result/Morphology_MLS_WPCA').rglob('visualization_manifest.json'))
    jobs = []
    for manifest_path in manifests:
        manifest = read_json(manifest_path)
        if 'checkpoint_epoch' in manifest:
            group, kind = 'hard0125', 'pca'
        elif 'prediction_directory' in manifest:
            method = manifest_path.parents[2].name
            group, kind = method+'__'+manifest_path.parents[1].name, 'reference_prediction'
        else:
            group, kind = manifest['name'], 'partition'
        records = {item['sample_id']: item for item in manifest['volumes']
                   if item.get('split', 'test') == 'test'}
        if set(records) != set(SAMPLES):
            raise ValueError(f'Incomplete or unexpected test samples: {manifest_path}')
        for sample in SAMPLES:
            if kind == 'pca':
                source = manifest_path.parent/'test'/sample/'volumes.npz'
            elif kind == 'reference_prediction':
                source = Path(manifest['prediction_directory'])/'predictions'/f'{sample}.dat'
            else:
                source = Path(records[sample]['source'])
            if not source.is_file():
                raise FileNotFoundError(source)
            jobs.append(dict(group=group, kind=kind, sample=sample, source=str(source),
                             manifest=str(manifest_path), source_record=records[sample],
                             output=str(output/group/'test'/sample)))
    # Explicit MeanShift baselines exported from their completed test protocol.
    # These manifests use prediction/prediction_sha256 rather than source keys.
    matched_baselines = (
        ('DSR_CORE_CONSENSUS', ROOT/'net_result/DSR_CORE_CONSENSUS/core01/evaluation_after150_20261015/visualization/visualization_index.json'),
        ('DSR_HUNGARIAN_ONLY', ROOT/'net_result/DSR_HUNGARIAN_ONLY/hungarian01/visualization/visualization_index.json'),
    )
    for group, manifest_path in matched_baselines:
        if not manifest_path.is_file():
            continue
        manifest = read_json(manifest_path)
        if (manifest.get('status') != 'complete'
                or not manifest.get('metrics_match_reference_test')
                or manifest.get('partition_backend') != 'mean_shift'
                or manifest.get('refinement_enabled')):
            raise ValueError(f'Incomplete or incompatible MeanShift visualization: {manifest_path}')
        if digest(manifest['checkpoint']) != manifest['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed after visualization: {manifest_path}')
        records = {item['sample_id']: item for item in manifest['volumes']}
        if set(records) != set(SAMPLES):
            raise ValueError(f'Incomplete or unexpected test samples: {manifest_path}')
        for sample in SAMPLES:
            source = Path(records[sample]['prediction'])
            if not source.is_file():
                raise FileNotFoundError(source)
            source_record = dict(records[sample], source_sha256=records[sample]['prediction_sha256'])
            jobs.append(dict(group=group, kind='partition', sample=sample, source=str(source),
                             manifest=str(manifest_path), source_record=source_record,
                             output=str(output/group/'test'/sample)))
    return jobs


def instance_volume(path, foreground):
    values = visual.read_float_volume(Path(path), foreground.shape)
    if (values < 0).any() or not np.allclose(values, np.rint(values), atol=1e-4, rtol=0):
        raise ValueError(f'Invalid instance IDs: {path}')
    labels = np.rint(values).astype(np.int32)
    if labels[~foreground].any():
        raise ValueError(f'Instance labels outside the input foreground: {path}')
    return labels


def original_display_alignment(clean, prediction, alignment):
    """Reuse saved Hungarian display IDs; never recompute or alter partitions."""
    gt_ids = np.unique(clean[clean > 0])
    pred_ids = np.unique(prediction[prediction > 0])
    if len(gt_ids) != alignment['ground_truth_instances'] or len(pred_ids) != alignment['prediction_instances']:
        raise ValueError('Saved display mapping does not match original label counts')
    gt_map = {int(label): rank+1 for rank, label in enumerate(gt_ids)}
    pred_map = {item['prediction_id']: item['display_id'] for item in alignment['hungarian_matches']}
    for item in alignment['hungarian_matches']:
        if gt_map[item['ground_truth_id']] != item['display_id']:
            raise ValueError('Inconsistent ground-truth display mapping')
    next_id = len(gt_ids)+1
    for label in pred_ids:
        if int(label) not in pred_map:
            pred_map[int(label)] = next_id
            next_id += 1
    if len(set(pred_map.values())) != len(pred_ids) or set(pred_map) != set(pred_ids.tolist()):
        raise ValueError('Display mapping is not a bijective instance renaming')
    def remap(labels, mapping):
        ids = np.r_[0, sorted(mapping)]
        values = np.array([0]+[mapping[int(label)] for label in ids[1:]], dtype=np.int32)
        return values[np.searchsorted(ids, labels)]
    return remap(clean, gt_map), remap(prediction, pred_map)


def render_job(job, code_hash):
    started = time.monotonic()
    sample, group = job['sample'], job['group']
    output = Path(job['output'])
    source = Path(job['source'])
    source_hash = digest(source)
    recorded_hash = job['source_record'].get('source_sha256')
    if recorded_hash and recorded_hash != source_hash:
        raise ValueError(f'Source changed since the original visualization: {source}')
    meta_path = output/'seismic_metadata.json'
    required = ['seismic_comparison.png', 'seismic_comparison.pdf', 'prediction_seismic.png', 'seismic_views.html']
    if meta_path.exists():
        previous = read_json(meta_path)
        if (previous.get('visualizer_code_sha256') == code_hash
                and previous.get('saved_prediction_sha256') == source_hash
                and all((output/name).is_file() for name in required)):
            return dict(group=group, sample=sample, output=str(output), reused=True,
                        foreground_points=previous['foreground_voxels'],
                        instance_counts=previous['instance_counts'])
    foreground = visual.read_float_volume(ROOT/'data/dsr_fis/binary'/f'{sample}.dat', SHAPE) > .5
    seismic, alignment = visual.resolve_seismic(ROOT/'data', sample, foreground)
    manifest = read_json(job['manifest'])
    extra_sources = {}
    if job['kind'] == 'pca':
        with np.load(source, allow_pickle=False) as archive:
            if not np.array_equal(archive['binary'] > 0, foreground):
                raise ValueError('Saved foreground differs from the original input')
            volumes = {key: archive[key].copy() for key, _ in visual.STAGES}
        stages = visual.STAGES
        before, after, _ = palettes(volumes['pre_pca'], volumes['post_pca'])
        stage_maps = dict(pre_pca=before, post_pca=after)
    else:
        prediction = instance_volume(source, foreground)
        if job['kind'] == 'reference_prediction':
            clean_path = ROOT/'data/dsr_fis/clean'/f'{sample}.dat'
            mapping_path = Path(job['manifest']).parent/sample/'display_alignment.json'
            clean = instance_volume(clean_path, foreground)
            clean, prediction = original_display_alignment(clean, prediction, read_json(mapping_path))
            volumes, stages = dict(clean=clean, prediction=prediction), [('clean', 'Clean reference'), ('prediction', 'Prediction')]
            extra_sources = {str(path): digest(path) for path in (clean_path, mapping_path)}
        else:
            volumes, stages = dict(prediction=prediction), [('prediction', 'Clean reference' if group == 'Ground_Truth_clean' else 'Prediction')]
        ids = np.unique(np.concatenate([np.unique(labels) for labels in volumes.values()]))
        palette = {int(label): color(label) for label in ids if label > 0}
        palette[0] = (.65, .65, .65)
        stage_maps = {key: palette for key in volumes}
    for labels in volumes.values():
        if labels.shape != foreground.shape or (labels < 0).any() or labels[~foreground].any() or not np.equal(labels, np.rint(labels)).all():
            raise ValueError('Invalid saved partition')
    selected = np.flatnonzero(foreground)
    args = SimpleNamespace(run_name=group, background_gap=0, plane_opacity=.35,
                           surface_step=1, overlay_alpha=.85, dpi=180)
    xyz = (0, 0, 0)
    vlim = float(np.percentile(np.abs(seismic), 99))
    if vlim <= 0:
        raise ValueError('Zero seismic amplitude contrast')
    output.mkdir(parents=True, exist_ok=True)
    visual.save_static(output/'seismic_comparison', sample, volumes, foreground,
                       stage_maps, selected, seismic, xyz, vlim, args, stages)
    if len(stages) == 1:
        shutil.copyfile(output/'seismic_comparison.png', output/'prediction_seismic.png')
    else:
        visual.save_static(output/'prediction_seismic', sample, volumes, foreground,
                           stage_maps, selected, seismic, xyz, vlim, args, [stages[-1]], save_pdf=False)
    visual.save_interactive(output/'seismic_views.html', sample, volumes, foreground,
                            stage_maps, selected, seismic, xyz, vlim, args, stages)
    if digest(source) != source_hash or any(digest(path) != value for path, value in extra_sources.items()):
        raise ValueError('A source file changed during visualization')
    info = dict(group=group, sample_id=sample, split='test', shape=list(SHAPE),
                saved_prediction_file=str(source), saved_prediction_sha256=source_hash,
                original_manifest=job['manifest'], original_manifest_sha256=digest(job['manifest']),
                source_recorded_hash_matches=bool(recorded_hash), additional_source_hashes=extra_sources,
                visualizer_code_sha256=code_hash, alignment=alignment,
                seismic_sha256=digest(alignment['seismic_file']),
                axes='array[Z,Y,X]; X=axis2, Y=axis1, Z=axis0',
                plot_axis_names=visual.SYNTHETIC_AXIS_NAMES,
                plot_axis_unit='sample/trace index; not milliseconds or survey line numbers',
                slice_indices=dict(X=0, Y=0, Z=0),
                three_d_texture_plane_indices=dict(X=0, Y=127, Z=127),
                three_d_texture_planes=dict(XY='Z=127', XZ='Y=127', YZ='X=0'),
                background_gap=0, texture_plane_opacity=.35, texture_surface_step=1,
                amplitude_limits=[-vlim, vlim], amplitude_clip_percentile=99,
                foreground_voxels=len(selected), displayed_foreground_points=len(selected),
                foreground_sampling=False, full_resolution_2d=True,
                instance_counts={key: int(len(np.unique(volume[volume > 0]))) for key, volume in volumes.items()},
                unassigned_voxels={key: int(np.count_nonzero(foreground & (volume == 0))) for key, volume in volumes.items()},
                stage_names=stages, colors={key: palette for key, palette in stage_maps.items()},
                original_provenance={key: value for key, value in manifest.items() if key != 'volumes'},
                display_alignment_only=job['kind'] == 'reference_prediction',
                new_inference_run=False, additional_postprocessing=False,
                elapsed_seconds=round(time.monotonic()-started, 2))
    meta_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    return dict(group=group, sample=sample, output=str(output), reused=False,
                foreground_points=len(selected), instance_counts=info['instance_counts'], elapsed_seconds=info['elapsed_seconds'])


def write_catalog(output, jobs, results, failures, code_hash, catalog_stem=None):
    done = {(item['group'], item['sample']) for item in results}
    report = dict(expected=len(jobs), completed=len(results), failures=failures,
                  all_completed=len(done) == len(jobs) and not failures,
                  visualizer_code_sha256=code_hash, records=sorted(results, key=lambda r: (r['group'], r['sample'])))
    manifest_name = f'{catalog_stem}_manifest.json' if catalog_stem else 'batch_manifest.json'
    index_name = f'{catalog_stem}_index.html' if catalog_stem else 'index.html'
    (output/manifest_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    groups = sorted({job['group'] for job in jobs})
    sections = []
    for group in groups:
        rows = []
        for job in jobs:
            if job['group'] != group:
                continue
            relative = Path(job['output']).relative_to(output).as_posix()
            status = '完成' if (group, job['sample']) in done else '待完成'
            rows.append(f'<tr><td>{job["sample"]}</td><td>{status}</td><td><a href="{relative}/prediction_seismic.png">预测图</a></td><td><a href="{relative}/seismic_comparison.png">完整对照</a></td><td><a href="{relative}/seismic_comparison.pdf">PDF</a></td><td><a href="{relative}/seismic_views.html">交互图</a></td></tr>')
        sections.append(f'<h2>{html.escape(group)}</h2><table><tr><th>测试体</th><th>状态</th><th colspan="4">输出</th></tr>{"".join(rows)}</table>')
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>全部测试集地震背景可视化</title><style>body{font-family:Arial,sans-serif;max-width:1000px;margin:30px auto}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px}h2{margin-top:32px}</style><h1>全部测试集地震背景可视化</h1><p>各方法沿用已保存分区；全部输入前景点；背侧与底侧纹理，无缝相接；二维为真实同位置切片。没有重新训练、推理或调整参数。Seed 与 Morphology 的人工参考仅用于保留原显示颜色对应。</p>'+''.join(sections)+'</html>'
    (output/index_name).write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--methods', nargs='+', help='Optional group IDs to redraw')
    parser.add_argument('--samples', nargs='+', help='Optional sample IDs to redraw')
    parser.add_argument('--catalog-stem', help='Separate catalog filename stem; preserves the existing batch catalog')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    if args.catalog_stem and not all(c.isascii() and (c.isalnum() or c in '_-') for c in args.catalog_stem):
        parser.error('catalog-stem must use ASCII letters, numbers, hyphens or underscores')
    jobs = discover_jobs(args.output)
    if args.methods:
        jobs = [job for job in jobs if job['group'] in args.methods]
    if args.samples:
        jobs = [job for job in jobs if job['sample'] in args.samples]
    if not jobs:
        parser.error('No matching saved test results')
    args.output.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256((Path(__file__).read_bytes()+Path(visual.__file__).read_bytes())).hexdigest()
    print(f'START: {len(jobs)} saved test partitions; {args.workers} workers', flush=True)
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(render_job, job, code_hash): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f'[{len(results)}/{len(jobs)}] {result["group"]} {result["sample"]}: {result["foreground_points"]:,} points; {result["instance_counts"]}', flush=True)
            except Exception:
                failures.append(dict(group=job['group'], sample=job['sample'], error=traceback.format_exc()))
                print(f'FAILED: {job["group"]} {job["sample"]}\n{failures[-1]["error"]}', flush=True)
            write_catalog(args.output, jobs, results, failures, code_hash, args.catalog_stem)
    print(f'DONE: {len(results)}/{len(jobs)}; failures={len(failures)}; {args.output}', flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Voxelize integer-grid PCDs, export non-overlapping 128^3 blocks, then infer hard0125."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from consensus_config import CFG
from c2r_infer import _predict_volume_graph, _torch_load, load_inference_model

ROOT = Path(__file__).resolve().parents[2]
FILES = ('earthquake_A2_cropped.pcd', 'f3d.pcd')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_pcd(path):
    # These inputs use uncompressed binary XYZ float32. Path.open supports Windows Unicode paths.
    header = {}
    with path.open('rb') as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f'Missing PCD DATA header: {path}')
            parts = line.decode('ascii').strip().split()
            if not parts or parts[0].startswith('#'):
                continue
            header[parts[0]] = parts[1:]
            if parts[0] == 'DATA':
                break
        expected = {'FIELDS':['x','y','z'], 'SIZE':['4','4','4'],
                    'TYPE':['F','F','F'], 'COUNT':['1','1','1'], 'DATA':['binary']}
        if any(header.get(k)!=v for k,v in expected.items()):
            raise ValueError(f'Expected uncompressed binary XYZ float32 PCD: {path}')
        points = np.fromfile(stream,dtype='<f4')
        if points.size != int(header['POINTS'][0])*3:
            raise ValueError(f'PCD point count mismatch: {path}')
        return points.reshape(-1,3)


def voxelize(points):
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('PCD must contain finite XYZ points')
    if not np.allclose(points, np.rint(points), atol=1e-5, rtol=0):
        raise ValueError('Non-integer coordinates: specify a scientifically justified voxel scale before using this program')
    xyz = np.rint(points).astype(np.int64)
    origin = xyz.min(axis=0)
    xyz -= origin
    shape = tuple((xyz.max(axis=0)+1)[::-1])
    volume = np.zeros(shape, dtype=np.uint8)
    volume[xyz[:, 2], xyz[:, 1], xyz[:, 0]] = 1
    return volume, origin


def blocks(volume):
    for z in range(0, volume.shape[0], 128):
        for y in range(0, volume.shape[1], 128):
            for x in range(0, volume.shape[2], 128):
                crop = volume[z:z+128, y:y+128, x:x+128]
                block = np.zeros((128, 128, 128), dtype='<f4')
                block[:crop.shape[0], :crop.shape[1], :crop.shape[2]] = crop
                yield (z, y, x), crop.shape, block


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def self_test():
    points = np.array([[10, 20, 30], [138, 21, 31], [138, 21, 31]])
    volume, origin = voxelize(points)
    assert volume.shape == (2, 2, 129) and volume.sum() == 2
    recovered = np.zeros_like(volume)
    for (z, y, x), (d, h, w), block in blocks(volume):
        assert block.shape == (128,128,128) and set(np.unique(block)) <= {0,1}
        recovered[z:z+d,y:y+h,x:x+w] = block[:d,:h,:w]
    assert np.array_equal(recovered, volume) and np.array_equal(origin,[10,20,30])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/dsr_fis/zhenshi')
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/dsr_fis/ood_zhenshi_128')
    parser.add_argument('--output', type=Path, default=CFG.output_root/'runs/hard0125/ood_zhenshi_128_pca15_4')
    parser.add_argument('--checkpoint', type=Path, default=CFG.output_root/'runs/hard0125/best_model.pth')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    self_test()
    source_hashes = {name: sha256(args.input/name) for name in FILES}
    manifest_path = args.dataset/'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['source_sha256'] != source_hashes:
            raise ValueError('Source files changed: choose a new --dataset directory')
    (args.dataset/'binary').mkdir(parents=True, exist_ok=True)
    manifest = dict(split='ood', volume_shape=[128,128,128], dtype='little-endian float32',
        order='C', axes='array[Z,Y,X] = PCD[z,y,x]', voxel_spacing_xyz=[1,1,1],
        stride=128, padding='zero at high-index borders', clean_labels_available=False,
        source_sha256=source_hashes, sources=[], samples=[])
    for filename in FILES:
        path = args.input/filename
        points = read_pcd(path)
        volume, origin = voxelize(points)
        source = dict(name=path.stem, path=str(path.resolve()), point_count=len(points),
            occupied_voxels=int(volume.sum()), duplicate_points=int(len(points)-volume.sum()),
            shape_zyx=list(volume.shape), origin_xyz=origin.tolist())
        total_foreground = 0
        for start, valid_shape, binary in blocks(volume):
            z,y,x = start
            sample = f'{path.stem}_z{z:04d}_y{y:04d}_x{x:04d}'
            target = args.dataset/'binary'/f'{sample}.dat'
            binary.tofile(target)
            count = int(binary.sum()); total_foreground += count
            manifest['samples'].append(dict(sample_id=sample, source=path.stem,
                binary=f'binary/{sample}.dat', start_zyx=list(start), valid_shape_zyx=list(valid_shape),
                foreground_voxels=count, binary_sha256=sha256(target)))
        assert total_foreground == int(volume.sum())
        manifest['sources'].append(source)
        print(f'Prepared {path.stem}: shape ZYX={volume.shape}, foreground={total_foreground}', flush=True)
    write_json(manifest_path, manifest)
    if args.prepare_only:
        return
    config = CFG.with_updates(inference_pca_merge_max_normal_angle_degrees=15.,
                              inference_pca_merge_max_centroid_normal_projection=4.)
    saved = _torch_load(args.checkpoint, torch.device('cpu'))
    if saved['config']['consensus_design_version'] != config.consensus_design_version:
        raise ValueError('Checkpoint consensus design mismatch')
    report = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256(args.checkpoint),
        checkpoint_epoch=int(saved['epoch']), dataset=str(args.dataset.resolve()),
        dataset_manifest_sha256=sha256(manifest_path), config=config.as_serializable_dict(),
        note='Unlabeled OOD inference, not accuracy evaluation. IDs are independent per block. No cross-block stitching.',
        samples=[])
    del saved
    report_path = args.output/'report.json'
    if report_path.exists():
        old = json.loads(report_path.read_text(encoding='utf-8'))
        for key in ('checkpoint_sha256','dataset_manifest_sha256','config'):
            if json.loads(json.dumps(old[key])) != json.loads(json.dumps(report[key])):
                raise ValueError(f'Output provenance differs: {key}; choose a new --output directory')
    for stage in ('pre_pca','post_pca'):
        (args.output/stage).mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_inference_model(args.checkpoint, device, config)
    for number, record in enumerate(manifest['samples'],1):
        binary = np.fromfile(args.dataset/record['binary'],dtype='<f4').reshape(128,128,128)
        started = time.perf_counter()
        if record['foreground_voxels']:
            with torch.inference_mode():
                post, pre, _, _ = _predict_volume_graph(model, torch.from_numpy(binary)[None,None], device, config)
        else:
            post = pre = np.zeros_like(binary, dtype=np.int32)
        entry = dict(sample_id=record['sample_id'], foreground_voxels=record['foreground_voxels'])
        for stage, labels in (('pre_pca',pre),('post_pca',post)):
            assert labels.shape == binary.shape and np.isfinite(labels).all()
            assert np.all(labels>=0) and np.all(labels==np.rint(labels)) and not np.any(labels[binary==0])
            target = args.output/stage/f'{record["sample_id"]}.dat'
            labels.astype('<f4').tofile(target)
            entry[stage] = dict(path=str(target.resolve()), sha256=sha256(target),
                instances=int(len(np.unique(labels[labels>0]))),
                unassigned_foreground=int(np.count_nonzero((binary>0)&(labels==0))))
        entry['elapsed_seconds'] = time.perf_counter()-started
        report['samples'].append(entry)
        write_json(report_path,report)
        print(f'[{number}/{len(manifest["samples"])}] {record["sample_id"]}: {entry["pre_pca"]["instances"]} -> {entry["post_pca"]["instances"]}',flush=True)
    print(f'DONE: {report_path}',flush=True)


if __name__ == '__main__':
    main()

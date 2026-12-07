"""Infer overlapping 128-cube PCD blocks and stitch instance IDs in original coordinates."""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from consensus_config import CFG
from c2r_infer import _predict_volume_graph, _torch_load, load_inference_model
from run_real_ood import read_pcd, voxelize, write_json

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT/'net_result/C2R_Consensus_FIS_Minimal/runs/hard0125/overlap_real_20261009'
SOURCES = {'f3d': 'f3d/f3d.pcd', 'A2': 'A2/earthquake_A2_z50.pcd'}
BLOCK_SIZE = 128


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def axis_starts(length, stride):
    if length <= BLOCK_SIZE:
        return [0]
    positions = list(range(0, length-BLOCK_SIZE+1, stride))
    if positions[-1] != length-BLOCK_SIZE:
        positions.append(length-BLOCK_SIZE)
    return positions


def block_records(shape, overlap):
    starts = [axis_starts(length, BLOCK_SIZE-overlap) for length in shape]
    return [dict(id=index, start_zyx=list(start),
                 valid_shape_zyx=[min(BLOCK_SIZE, length-pos) for length, pos in zip(shape, start)])
            for index, start in enumerate(product(*starts))]


def crop_slices(record):
    return tuple(slice(start, start+length) for start, length in zip(record['start_zyx'], record['valid_shape_zyx']))


def local_valid_slices(record):
    return tuple(slice(0, length) for length in record['valid_shape_zyx'])


def make_block(volume, record):
    block = np.zeros((BLOCK_SIZE,)*3, dtype=np.uint8)
    block[local_valid_slices(record)] = volume[crop_slices(record)]
    return block


def intersection_slices(first, second):
    start = np.maximum(first['start_zyx'], second['start_zyx'])
    end = np.minimum(np.array(first['start_zyx'])+first['valid_shape_zyx'],
                     np.array(second['start_zyx'])+second['valid_shape_zyx'])
    if np.any(end <= start):
        return None
    return [tuple(slice(int(low-pos), int(high-pos)) for low, high, pos in zip(start, end, record['start_zyx']))
            for record in (first, second)]


class InstanceUnion:
    def __init__(self, nodes):
        self.parent = {node: node for node in nodes}
        self.blocks = {node: {node[0]} for node in nodes}

    def find(self, node):
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != node:
            previous = self.parent[node]
            self.parent[node] = root
            node = previous
        return root

    def join(self, first, second):
        first, second = self.find(first), self.find(second)
        if first == second:
            return 'already_linked'
        # Do not indirectly collapse two different instances from the same block.
        if self.blocks[first] & self.blocks[second]:
            return 'same_block_conflict'
        if len(self.blocks[first]) < len(self.blocks[second]):
            first, second = second, first
        self.parent[second] = first
        self.blocks[first].update(self.blocks.pop(second))
        return 'merged'


def pair_matches(first, second, minimum_iou, minimum_shared):
    """One-to-one correspondence using IoU restricted to the shared spatial domain."""
    a_ids, a_sizes = np.unique(first[first > 0], return_counts=True)
    b_ids, b_sizes = np.unique(second[second > 0], return_counts=True)
    if not len(a_ids) or not len(b_ids):
        return []
    intersections = np.zeros((len(a_ids), len(b_ids)), dtype=np.int64)
    valid = (first > 0) & (second > 0)
    if not valid.any():
        return []
    pairs, counts = np.unique(np.stack((first[valid], second[valid]), axis=1), axis=0, return_counts=True)
    intersections[np.searchsorted(a_ids, pairs[:, 0]), np.searchsorted(b_ids, pairs[:, 1])] = counts
    unions = a_sizes[:, None]+b_sizes[None, :]-intersections
    iou = intersections/np.maximum(unions, 1)
    eligible = (iou >= minimum_iou) & (intersections >= minimum_shared)
    # Threshold before assignment so an ineligible pair cannot displace a valid match.
    rows, cols = linear_sum_assignment(-np.where(eligible, iou, 0))
    return [dict(left_label=int(a_ids[row]), right_label=int(b_ids[col]),
                 overlap_iou=float(iou[row, col]), shared_voxels=int(intersections[row, col]))
            for row, col in zip(rows, cols) if eligible[row, col]]


def center_weight(record, shape):
    weight = np.full(record['valid_shape_zyx'], BLOCK_SIZE, dtype=np.uint16)
    for axis, (length, total) in enumerate(zip(record['valid_shape_zyx'], shape)):
        if total <= BLOCK_SIZE:
            continue
        distance = np.minimum(np.arange(length)+1, length-np.arange(length))
        view = [1, 1, 1]
        view[axis] = length
        weight = np.minimum(weight, distance.reshape(view))
    return weight


def stitch(volume, records, predictions, minimum_iou=.5, minimum_shared=32):
    nodes = [(record['id'], int(label)) for record, labels in zip(records, predictions)
             for label in np.unique(labels) if label > 0]
    forest = InstanceUnion(nodes)
    candidates = []
    compared_pairs = 0
    for left, right in combinations(range(len(records)), 2):
        overlap = intersection_slices(records[left], records[right])
        if overlap is None:
            continue
        compared_pairs += 1
        matches = pair_matches(predictions[left][overlap[0]], predictions[right][overlap[1]],
                               minimum_iou, minimum_shared)
        for match in matches:
            candidates.append(dict(left_block=records[left]['id'], right_block=records[right]['id'], **match))
    candidates.sort(key=lambda match: (-match['overlap_iou'], -match['shared_voxels'],
                                      match['left_block'], match['right_block'], match['left_label'], match['right_label']))
    for match in candidates:
        match['decision'] = forest.join((match['left_block'], match['left_label']),
                                        (match['right_block'], match['right_label']))
    roots = sorted({forest.find(node) for node in nodes})
    root_ids = {node: index+1 for index, node in enumerate(roots)}
    global_ids = {node: root_ids[forest.find(node)] for node in nodes}
    labels = np.zeros(volume.shape, dtype=np.int32)
    weights = np.zeros(volume.shape, dtype=np.uint16)
    coverage = np.zeros(volume.shape, dtype=np.uint16)
    conflict_min = np.zeros(volume.shape, dtype=np.int32)
    conflict_max = np.zeros(volume.shape, dtype=np.int32)
    mappings = []
    for record, prediction in zip(records, predictions):
        target = crop_slices(record)
        local = prediction[local_valid_slices(record)]
        ids = np.unique(local)
        renamed_ids = [global_ids[(record['id'], int(label))] if label > 0 else 0 for label in ids]
        renamed = np.asarray(renamed_ids, dtype=np.int32)[np.searchsorted(ids, local)]
        weight = center_weight(record, volume.shape)
        positive = renamed > 0
        current, best_weight = labels[target], weights[target]
        replace = positive & ((current == 0) | (weight > best_weight))
        current[replace] = renamed[replace]
        best_weight[replace] = weight[replace]
        coverage[target] += volume[target]
        low, high = conflict_min[target], conflict_max[target]
        low[positive] = np.where(low[positive] == 0, renamed[positive], np.minimum(low[positive], renamed[positive]))
        high[positive] = np.maximum(high[positive], renamed[positive])
        mappings.append(dict(block_id=record['id'], local_to_stitched={str(int(label)): int(global_ids[(record['id'], int(label))])
                                                                      for label in ids if label > 0}))
    assert np.all(coverage[volume > 0] > 0) and not labels[volume == 0].any()
    present = np.unique(labels[labels > 0])
    lookup = np.zeros(len(roots)+1, dtype=np.int32)
    lookup[present] = np.arange(1, len(present)+1)
    labels = lookup[labels]
    for mapping in mappings:
        mapping['local_to_final'] = {key: int(lookup[value]) for key, value in mapping['local_to_stitched'].items()}
    report = dict(overlapping_block_pairs=compared_pairs, candidate_matches=len(candidates),
                  accepted_merges=sum(match['decision'] == 'merged' for match in candidates),
                  rejected_same_block_conflicts=sum(match['decision'] == 'same_block_conflict' for match in candidates),
                  local_instances=len(nodes), stitched_components=len(roots), final_instances=len(present),
                  foreground_voxels=int(volume.sum()), overlap_foreground_voxels=int(np.count_nonzero(coverage > 1)),
                  unresolved_overlap_conflict_voxels=int(np.count_nonzero((conflict_min > 0) & (conflict_min != conflict_max))),
                  unassigned_foreground_voxels=int(np.count_nonzero((volume > 0) & (labels == 0))),
                  minimum_overlap_iou=minimum_iou, minimum_shared_voxels=minimum_shared,
                  conflict_resolution='Prefer positive predictions; greatest distance from tiled-axis block boundaries; ties use earlier block.',
                  mappings=mappings, matches=candidates)
    return labels, coverage, report


def write_labeled_pcd(path, points, labels):
    dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('label', '<u4')])
    result = np.empty(len(points), dtype=dtype)
    for index, name in enumerate(('x', 'y', 'z')):
        result[name] = points[:, index]
    result['label'] = labels
    header = ('# .PCD v0.7\nVERSION 0.7\nFIELDS x y z label\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n'
              f'WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA binary\n')
    with Path(path).open('wb') as stream:
        stream.write(header.encode('ascii'))
        result.tofile(stream)


def self_test():
    shape = (12, 24, 201)
    records = block_records(shape, 32)
    volume = np.zeros(shape, dtype=np.uint8)
    volume[5, 3:19, :] = 1
    predictions = []
    for record, label in zip(records, [7, 19]):
        predictions.append(make_block(volume, record).astype(np.int32)*label)
    result, coverage, report = stitch(volume, records, predictions)
    assert report['final_instances'] == 1 and np.all(result[volume > 0] == 1)
    assert np.array_equal(result > 0, volume > 0) and coverage.max() == 2
    assert axis_starts(512, 96) == [0, 96, 192, 288, 384]
    assert axis_starts(384, 96) == [0, 96, 192, 256]
    assert axis_starts(50, 96) == [0]
    first = np.array([1]*40+[2]*40)
    second = np.array([8]*40+[9]*40)
    matches = pair_matches(first, second, .5, 32)
    assert len(matches) == 2 and {m['left_label'] for m in matches} == {1, 2}
    assert pair_matches(np.ones(4, int), np.ones(4, int), .5, 32) == []
    forest = InstanceUnion([(0, 1), (0, 2), (1, 3), (2, 4)])
    assert forest.join((0, 1), (1, 3)) == 'merged'
    assert forest.join((1, 3), (2, 4)) == 'merged'
    assert forest.join((2, 4), (0, 2)) == 'same_block_conflict'
    isolated = [prediction.copy() for prediction in predictions]
    isolated[0].fill(0)
    result, _, _ = stitch(volume, records, isolated)
    assert np.all(result[volume == 0] == 0) and (result[volume > 0] == 0).any()
    print('PASS: edge coverage, padding, ID renaming, overlap merging, minimum support, same-block conflict veto, and unassigned handling.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/prediction')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'net_result/C2R_Consensus_FIS_Minimal/runs/hard0125/best_model.pth')
    parser.add_argument('--datasets', choices=list(SOURCES), nargs='+', default=list(SOURCES))
    parser.add_argument('--overlap', type=int, default=32)
    parser.add_argument('--match-iou', type=float, default=.5)
    parser.add_argument('--min-shared', type=int, default=32)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--stitch-only', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    if not 0 < args.overlap < BLOCK_SIZE or not 0 < args.match_iou <= 1 or args.min_shared < 1:
        parser.error('Invalid overlap or matching thresholds')
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = sha256(args.checkpoint)
    config = CFG.with_updates(inference_pca_merge_max_normal_angle_degrees=15.,
                              inference_pca_merge_max_centroid_normal_projection=4.)
    saved = _torch_load(args.checkpoint, torch.device('cpu'))
    if saved['config']['consensus_design_version'] != config.consensus_design_version:
        raise ValueError('Checkpoint design version differs from the inference code')
    epoch = int(saved['epoch'])
    del saved
    device = torch.device(args.device)
    model = None if args.prepare_only or args.stitch_only else load_inference_model(args.checkpoint, device, config)
    for name in args.datasets:
        started = time.perf_counter()
        pcd_path = args.input/SOURCES[name]
        points = read_pcd(pcd_path)
        volume, origin = voxelize(points)
        records = block_records(volume.shape, args.overlap)
        folder = args.output/name
        folder.mkdir(parents=True, exist_ok=True)
        identity = dict(source_pcd=str(pcd_path.resolve()), source_sha256=sha256(pcd_path),
                        checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
                        checkpoint_epoch=epoch, shape_zyx=list(volume.shape), origin_xyz=origin.tolist(),
                        point_count=len(points), foreground_voxels=int(volume.sum()),
                        duplicate_points=len(points)-int(volume.sum()), block_size=BLOCK_SIZE,
                        requested_overlap=args.overlap, stride=BLOCK_SIZE-args.overlap,
                        axes='array[Z,Y,X] = original PCD[z,y,x] minus origin',
                        config=config.as_serializable_dict())
        manifest_path = folder/'manifest.json'
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text(encoding='utf-8'))
            if any(old.get(key) != json.loads(json.dumps(value, default=str)) for key, value in identity.items()):
                raise ValueError(f'Existing output provenance differs; use another --output: {folder}')
        write_json(manifest_path, dict(**identity, blocks=records))
        np.save(folder/'binary.npy', volume)
        predictions = []
        for record in records:
            block = make_block(volume, record)
            block_folder = folder/'blocks'/f'{record["id"]:04d}'
            block_folder.mkdir(parents=True, exist_ok=True)
            np.save(block_folder/'binary.npy', block)
            target = block_folder/'post_pca.npy'
            provenance_path = block_folder/'metadata.json'
            block_hash = hashlib.sha256(block.tobytes()).hexdigest()
            cache_identity = dict(binary_sha256=block_hash, checkpoint_sha256=checkpoint_hash,
                                  config=config.as_serializable_dict())
            if args.prepare_only:
                continue
            if target.exists() and provenance_path.exists():
                prior = json.loads(provenance_path.read_text(encoding='utf-8'))
                if any(prior.get(key) != json.loads(json.dumps(value, default=str)) for key, value in cache_identity.items()):
                    raise ValueError('Cached block inference provenance differs')
                post = np.load(target)
                if sha256(target) != prior['post_pca_sha256']:
                    raise ValueError('Cached block labels changed')
                elapsed = prior['elapsed_seconds']
            else:
                if args.stitch_only:
                    raise FileNotFoundError(target)
                tick = time.perf_counter()
                if block.any():
                    with torch.inference_mode():
                        post, pre, graph, diagnostics = _predict_volume_graph(model, torch.from_numpy(block.astype(np.float32))[None, None], device, config)
                    del graph
                else:
                    post = pre = np.zeros_like(block, dtype=np.int32)
                    diagnostics = {}
                elapsed = time.perf_counter()-tick
                np.save(target, post.astype(np.int32))
                np.save(block_folder/'pre_pca.npy', pre.astype(np.int32))
                write_json(provenance_path, dict(**cache_identity, **record, elapsed_seconds=elapsed,
                                                post_pca_sha256=sha256(target),
                                                foreground_voxels=int(block.sum()),
                                                diagnostics=diagnostics))
            if post.shape != block.shape or (post < 0).any() or post[block == 0].any() or not np.equal(post, np.rint(post)).all():
                raise ValueError('Invalid block prediction')
            predictions.append(post.astype(np.int32))
            print(f'{name} [{record["id"]+1}/{len(records)}] {record["start_zyx"]}: {int(block.sum()):,} points, {len(np.unique(post[post > 0]))} instances, {elapsed:.1f}s', flush=True)
        if args.prepare_only:
            print(f'PREPARED {name}: {len(records)} blocks', flush=True)
            continue
        labels, coverage, report = stitch(volume, records, predictions, args.match_iou, args.min_shared)
        np.save(folder/'labels.npy', labels)
        np.save(folder/'coverage.npy', coverage)
        xyz = np.rint(points).astype(np.int64)-origin
        point_labels = labels[xyz[:, 2], xyz[:, 1], xyz[:, 0]]
        np.save(folder/'point_labels.npy', point_labels)
        write_labeled_pcd(folder/(pcd_path.stem+'_instances.pcd'), points, point_labels)
        assert sha256(pcd_path) == identity['source_sha256'] and sha256(args.checkpoint) == checkpoint_hash
        report.update(dataset=name, source_sha256=identity['source_sha256'], checkpoint_sha256=checkpoint_hash,
                      original_point_order_preserved=True, original_coordinates_preserved=True,
                      all_input_foreground_preserved=True, accuracy_reference_available=False,
                      labels_sha256=sha256(folder/'labels.npy'),
                      elapsed_seconds=time.perf_counter()-started)
        write_json(folder/'stitch_report.json', report)
        print(f'DONE {name}: {report["local_instances"]} block-local IDs -> {report["final_instances"]} global instances; {report["accepted_merges"]} accepted links; {report["unassigned_foreground_voxels"]:,} unassigned foreground', flush=True)


if __name__ == '__main__':
    main()

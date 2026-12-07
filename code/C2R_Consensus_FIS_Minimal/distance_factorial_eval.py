"""Validation scoring for the fixed-epoch relation-distance factorial."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict

import numpy as np
from scipy.ndimage import binary_dilation
import torch

from c2r_data import C2RVolumeDataset
from c2r_infer import _predict_volume_graph, load_inference_model
from c2r_reuse import InstanceMetricEvaluator

METRICS = ("hungarian_miou", "ari", "ami", "homogeneity", "completeness",
           "assigned_fraction", "instances", "fragments_per_ref",
           "crossing_false_merge_rate", "crossing_assigned_pair_fraction")
CONTRASTS = {
    "B-A": {"B": 1, "A": -1}, "D-C": {"D": 1, "C": -1},
    "C-A": {"C": 1, "A": -1}, "D-B": {"D": 1, "B": -1},
    "interaction": {"D": 1, "C": -1, "B": -1, "A": 1},
}
ALLOCATION_COLUMNS = (
    "positive_count", "negative_count", "positive_swaps", "negative_swaps", "fixed_crossing",
)


def adjacent(shape, axis):
    left = tuple(slice(None, -1) if ax == axis else slice(None) for ax in range(len(shape)))
    right = tuple(slice(1, None) if ax == axis else slice(None) for ax in range(len(shape)))
    return left, right


def crossing_edges(reference, valid):
    directions = np.zeros(reference.shape, np.uint8)
    neighbors = []
    for axis in range(3):
        left, right = adjacent(reference.shape, axis)
        different = valid[left] & valid[right] & (reference[left] != reference[right])
        directions[left] |= different.astype(np.uint8) << axis
        directions[right] |= different.astype(np.uint8) << axis
        neighbors.append((left, right, different))
    multi_axis = (directions != 0) & ((directions & (directions - 1)) != 0)
    halo = binary_dilation(multi_axis) & valid
    return [(left, right, different & (halo[left] | halo[right]))
            for left, right, different in neighbors]


def extra_metrics(prediction, reference, valid, foreground, edges):
    counts = []
    for label in np.unique(reference[valid]):
        values = prediction[valid & (reference == label)]
        _, count = np.unique(values[values > 0], return_counts=True)
        minimum = max(8, int(np.ceil(.05 * len(values))))
        counts.append(np.count_nonzero(count >= minimum))
    assigned, merged, total = 0, 0, 0
    for left, right, mask in edges:
        a, b = prediction[left][mask], prediction[right][mask]
        both = (a > 0) & (b > 0)
        assigned += int(both.sum())
        merged += int((both & (a == b)).sum())
        total += len(a)
    return dict(
        assigned_fraction=float(np.mean(prediction[foreground] > 0)),
        instances=int(np.unique(prediction[prediction > 0]).size),
        fragments_per_ref=float(np.mean(counts)) if counts else None,
        crossing_false_merge_rate=merged / assigned if assigned else None,
        crossing_assigned_pair_fraction=assigned / total if total else None,
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_training_audit(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["epoch"], row["sample_id"])
            if key in records:
                raise ValueError(f"Duplicate training audit entry {key}: {path}")
            if row["total_pairs"] != 12288:
                raise ValueError(f"Unexpected training budget at {key}: {path}")
            records[key] = (row["bucket_sha256"], *(row[field] for field in ALLOCATION_COLUMNS))
    return records


@torch.inference_mode()
def score_checkpoint(checkpoint, config, device, limit=0):
    model = load_inference_model(checkpoint, device, config)
    dataset = C2RVolumeDataset("val", config)
    evaluator = InstanceMetricEvaluator()
    for index in range(min(limit or len(dataset), len(dataset))):
        sample = dataset[index]
        ref = sample["clean"].numpy()
        valid = sample["clean_valid_mask"].numpy()
        foreground = sample["foreground_mask"].numpy()
        edges = crossing_edges(ref, valid)
        initial = []

        def save_core(graph, labels):
            volume = np.zeros(ref.size, np.int32)
            volume[graph.linear_indices] = labels
            initial.append(volume.reshape(ref.shape))

        post, pre, _, _ = _predict_volume_graph(
            model, sample["binary"], device, config, on_core_partition=save_core
        )
        for stage, prediction in (("grouping", initial[0]), ("pre_pca", pre), ("post_pca", post)):
            metrics = evaluator.evaluate(prediction, ref, valid)
            yield dict(
                sample_id=sample["sample_id"], stage=stage,
                **{key: float(metrics[key]) for key in METRICS[:5]},
                **extra_metrics(prediction, ref, valid, foreground, edges)
            )


def evaluate(args, config):
    arm_suffix = "" if set(args.arms) == {"A", "B", "C", "D"} else "_" + "".join(sorted(args.arms))
    limit_suffix = f"_first{args.limit}" if args.limit else ""
    result = args.output / f"validation_s{args.seed}{arm_suffix}{limit_suffix}"
    if result.exists():
        raise FileExistsError(f"Evaluation output already exists: {result}")
    device = torch.device(args.device)
    rows = []
    provenance = {}
    reference_audit = None
    for arm in args.arms:
        run = args.output / f"{arm}_s{args.seed}"
        protocol = json.loads((run / "distance_protocol.json").read_text(encoding="utf-8"))
        expected = dict(protocol="paired_distance_v1", arm=arm, seed=args.seed, epochs=args.epochs)
        if any(protocol.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected run protocol: {run}")
        checkpoint = run / "latest_training_checkpoint.pth"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if int(saved["epoch"]) != args.epochs:
            raise ValueError(f"Checkpoint is not at fixed epoch {args.epochs}: {checkpoint}")
        del saved
        audit = read_training_audit(run / "distance_pair_audit.jsonl")
        if len(audit) != args.epochs * config.train_size:
            raise ValueError(f"Incomplete training audit: {run}")
        if reference_audit is None:
            reference_audit = audit
        elif audit != reference_audit:
            raise ValueError(f"Pair plans differ between training arms: {run}")
        provenance[arm] = dict(path=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        rows.extend(dict(arm=arm, **record) for record in score_checkpoint(checkpoint, config, device, args.limit))
        print(f"Scored {arm}", flush=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["arm"], row["stage"]].append(row)
    summary = []
    for (arm, stage), group in grouped.items():
        for metric in METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            summary.append(dict(arm=arm, stage=stage, metric=metric, volumes=len(values),
                                mean=float(np.mean(values)) if values else None))
    indexed = {(row["arm"], row["sample_id"], row["stage"]): row for row in rows}
    contrasts = []
    deltas = []
    for name, weights in CONTRASTS.items():
        if not set(weights).issubset(args.arms):
            continue
        for stage in ("grouping", "pre_pca", "post_pca"):
            for metric in METRICS:
                paired = []
                samples = sorted({row["sample_id"] for row in rows})
                for sample in samples:
                    values = [indexed[arm, sample, stage][metric] for arm in weights]
                    if any(value is None for value in values):
                        continue
                    delta = sum(weight * value for weight, value in zip(weights.values(), values))
                    paired.append(delta)
                    deltas.append(dict(contrast=name, stage=stage, metric=metric, sample_id=sample, delta=delta))
                contrasts.append(dict(
                    contrast=name, stage=stage, metric=metric, volumes=len(paired),
                    mean_delta=float(np.mean(paired)) if paired else None,
                    sd_delta=float(np.std(paired, ddof=1)) if len(paired) > 1 else None,
                    increased=sum(x > 1e-10 for x in paired), unchanged=sum(abs(x) <= 1e-10 for x in paired),
                    decreased=sum(x < -1e-10 for x in paired),
                ))
    result.mkdir(parents=True)
    write_csv(result / "per_volume.csv", rows)
    write_csv(result / "summary.csv", summary)
    write_csv(result / "paired_deltas.csv", deltas)
    write_csv(result / "contrasts.csv", contrasts)
    allocation = []
    for column, field in enumerate(ALLOCATION_COLUMNS, start=1):
        counts = [record[column] for record in reference_audit.values()]
        allocation.append(dict(field=field, volume_epochs=len(counts), minimum=min(counts),
                               mean=float(np.mean(counts)), maximum=max(counts),
                               zero=sum(count == 0 for count in counts)))
    write_csv(result / "training_allocations.csv", allocation)
    (result / "provenance.json").write_text(json.dumps(
        dict(split="val", fixed_epoch=args.epochs, checkpoints=provenance,
             inference=config.as_serializable_dict()), indent=2, ensure_ascii=False), encoding="utf-8")



"""Compare pseudo-A/pseudo-B pair relations with clean instance labels.

The comparison is invariant to instance-ID permutations: only the binary
relation "same instance / different instance" is evaluated.  The program
uses the 40 identically named volumes in pseudo_a, pseudo_b and clean and
reports the relation families that are relevant to C2R_Consensus_FIS:

* all valid six-neighbour pairs;
* A/B consensus-same, consensus-different and two conflict directions;
* Hungarian-IoU matched strict-core pairs;
* strict-core crossing negatives, ordinary negatives and boundary-adjacent
  positives used by the late sampler;
* random global pairs;
* targeted long-range A/B/strict-core same and different pairs.

Default run::

    python consensus_analyze_pair_relations.py

Quick run::

    python consensus_analyze_pair_relations.py --sample-ids syn_0180 \
        --global-pairs 10000 --long-pairs-per-category 5000

Self-test::

    python consensus_analyze_pair_relations.py self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


CODE_DIR = Path(__file__).resolve().parent
SINGLE_NET_DIR = CODE_DIR.parent / "3D_single_net"
if str(SINGLE_NET_DIR) not in sys.path:
    sys.path.insert(0, str(SINGLE_NET_DIR))

from dsr_analyze_pseudo_consensus import (  # noqa: E402
    build_strict_consensus_partition,
    load_split_mapping,
    read_instance_labels,
)
from dsr_config import CFG  # noqa: E402


COUNT_FIELDS = (
    "pair_count",
    "clean_same",
    "clean_different",
    "a_same_clean_same",
    "a_same_clean_different",
    "a_different_clean_same",
    "a_different_clean_different",
    "b_same_clean_same",
    "b_same_clean_different",
    "b_different_clean_same",
    "b_different_clean_different",
    "consensus_same_correct",
    "consensus_same_wrong",
    "consensus_different_correct",
    "consensus_different_wrong",
    "conflict_a_correct",
    "conflict_b_correct",
)

IDENTITY_FIELDS = (
    "sample_id",
    "split",
    "scope",
    "category",
    "expected_relation",
    "sampling",
)

METRIC_FIELDS = (
    "category_accuracy",
    "clean_same_rate",
    "a_accuracy",
    "a_balanced_accuracy",
    "a_same_precision",
    "a_same_recall",
    "a_different_precision",
    "a_different_recall",
    "b_accuracy",
    "b_balanced_accuracy",
    "b_same_precision",
    "b_same_recall",
    "b_different_precision",
    "b_different_recall",
    "ab_consensus_coverage",
    "ab_consensus_accuracy",
    "ab_consensus_same_accuracy",
    "ab_consensus_different_accuracy",
    "ab_conflict_rate",
    "conflict_a_accuracy",
    "conflict_b_accuracy",
)


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def _finite_mean(values: Iterable[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else float("nan")


def _relation_counts(
    relation_a: np.ndarray,
    relation_b: np.ndarray,
    relation_clean: np.ndarray,
) -> Dict[str, int]:
    relation_a = np.asarray(relation_a, dtype=bool).reshape(-1)
    relation_b = np.asarray(relation_b, dtype=bool).reshape(-1)
    relation_clean = np.asarray(relation_clean, dtype=bool).reshape(-1)
    if not (
        relation_a.shape == relation_b.shape == relation_clean.shape
    ):
        raise ValueError("A/B/clean relation arrays must have identical shapes")

    a_different = ~relation_a
    b_different = ~relation_b
    clean_different = ~relation_clean
    consensus = relation_a == relation_b
    consensus_same = consensus & relation_a
    consensus_different = consensus & a_different
    conflict = ~consensus

    def count(mask: np.ndarray) -> int:
        return int(np.count_nonzero(mask))

    return {
        "pair_count": int(relation_clean.size),
        "clean_same": count(relation_clean),
        "clean_different": count(clean_different),
        "a_same_clean_same": count(relation_a & relation_clean),
        "a_same_clean_different": count(relation_a & clean_different),
        "a_different_clean_same": count(a_different & relation_clean),
        "a_different_clean_different": count(a_different & clean_different),
        "b_same_clean_same": count(relation_b & relation_clean),
        "b_same_clean_different": count(relation_b & clean_different),
        "b_different_clean_same": count(b_different & relation_clean),
        "b_different_clean_different": count(b_different & clean_different),
        "consensus_same_correct": count(consensus_same & relation_clean),
        "consensus_same_wrong": count(consensus_same & clean_different),
        "consensus_different_correct": count(
            consensus_different & clean_different
        ),
        "consensus_different_wrong": count(
            consensus_different & relation_clean
        ),
        "conflict_a_correct": count(
            conflict & (relation_a == relation_clean)
        ),
        "conflict_b_correct": count(
            conflict & (relation_b == relation_clean)
        ),
    }


def _metrics_from_counts(
    counts: Mapping[str, int],
    expected_relation: str,
) -> Dict[str, float]:
    n = int(counts["pair_count"])
    clean_same = int(counts["clean_same"])
    clean_different = int(counts["clean_different"])

    a_tp = int(counts["a_same_clean_same"])
    a_fp = int(counts["a_same_clean_different"])
    a_fn = int(counts["a_different_clean_same"])
    a_tn = int(counts["a_different_clean_different"])
    b_tp = int(counts["b_same_clean_same"])
    b_fp = int(counts["b_same_clean_different"])
    b_fn = int(counts["b_different_clean_same"])
    b_tn = int(counts["b_different_clean_different"])

    consensus_same = (
        int(counts["consensus_same_correct"])
        + int(counts["consensus_same_wrong"])
    )
    consensus_different = (
        int(counts["consensus_different_correct"])
        + int(counts["consensus_different_wrong"])
    )
    consensus_count = consensus_same + consensus_different
    conflict_count = n - consensus_count

    if expected_relation == "same":
        category_accuracy = _safe_div(clean_same, n)
    elif expected_relation == "different":
        category_accuracy = _safe_div(clean_different, n)
    else:
        category_accuracy = float("nan")

    a_same_recall = _safe_div(a_tp, a_tp + a_fn)
    a_different_recall = _safe_div(a_tn, a_tn + a_fp)
    b_same_recall = _safe_div(b_tp, b_tp + b_fn)
    b_different_recall = _safe_div(b_tn, b_tn + b_fp)
    return {
        "category_accuracy": category_accuracy,
        "clean_same_rate": _safe_div(clean_same, n),
        "a_accuracy": _safe_div(a_tp + a_tn, n),
        "a_balanced_accuracy": _finite_mean(
            (a_same_recall, a_different_recall)
        ),
        "a_same_precision": _safe_div(a_tp, a_tp + a_fp),
        "a_same_recall": a_same_recall,
        "a_different_precision": _safe_div(a_tn, a_tn + a_fn),
        "a_different_recall": a_different_recall,
        "b_accuracy": _safe_div(b_tp + b_tn, n),
        "b_balanced_accuracy": _finite_mean(
            (b_same_recall, b_different_recall)
        ),
        "b_same_precision": _safe_div(b_tp, b_tp + b_fp),
        "b_same_recall": b_same_recall,
        "b_different_precision": _safe_div(b_tn, b_tn + b_fn),
        "b_different_recall": b_different_recall,
        "ab_consensus_coverage": _safe_div(consensus_count, n),
        "ab_consensus_accuracy": _safe_div(
            int(counts["consensus_same_correct"])
            + int(counts["consensus_different_correct"]),
            consensus_count,
        ),
        "ab_consensus_same_accuracy": _safe_div(
            int(counts["consensus_same_correct"]), consensus_same
        ),
        "ab_consensus_different_accuracy": _safe_div(
            int(counts["consensus_different_correct"]), consensus_different
        ),
        "ab_conflict_rate": _safe_div(conflict_count, n),
        "conflict_a_accuracy": _safe_div(
            int(counts["conflict_a_correct"]), conflict_count
        ),
        "conflict_b_accuracy": _safe_div(
            int(counts["conflict_b_correct"]), conflict_count
        ),
    }


def _make_record(
    sample_id: str,
    split: str,
    scope: str,
    category: str,
    expected_relation: str,
    sampling: str,
    flat_a: np.ndarray,
    flat_b: np.ndarray,
    flat_clean: np.ndarray,
    index_i: np.ndarray,
    index_j: np.ndarray,
) -> Dict[str, Any]:
    index_i = np.asarray(index_i, dtype=np.int64)
    index_j = np.asarray(index_j, dtype=np.int64)
    counts = _relation_counts(
        flat_a[index_i] == flat_a[index_j],
        flat_b[index_i] == flat_b[index_j],
        flat_clean[index_i] == flat_clean[index_j],
    )
    return {
        "sample_id": sample_id,
        "split": split,
        "scope": scope,
        "category": category,
        "expected_relation": expected_relation,
        "sampling": sampling,
        **counts,
        **_metrics_from_counts(counts, expected_relation),
    }


def _local_edges(
    valid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = valid.shape
    linear = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    edges_i: List[np.ndarray] = []
    edges_j: List[np.ndarray] = []
    axes: List[np.ndarray] = []
    for axis in range(3):
        left_slices = [slice(None)] * 3
        right_slices = [slice(None)] * 3
        left_slices[axis] = slice(0, -1)
        right_slices[axis] = slice(1, None)
        left = tuple(left_slices)
        right = tuple(right_slices)
        mask = valid[left] & valid[right]
        edges_i.append(linear[left][mask])
        edges_j.append(linear[right][mask])
        axes.append(np.full(int(mask.sum()), axis, dtype=np.int8))
    if not edges_i:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy(), np.empty(0, dtype=np.int8)
    return np.concatenate(edges_i), np.concatenate(edges_j), np.concatenate(axes)


def _subset_record(
    records: List[Dict[str, Any]],
    mask: np.ndarray,
    *,
    sample_id: str,
    split: str,
    category: str,
    expected_relation: str,
    flat_a: np.ndarray,
    flat_b: np.ndarray,
    flat_clean: np.ndarray,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
) -> None:
    records.append(_make_record(
        sample_id, split, "local", category, expected_relation,
        "all valid six-neighbour edges",
        flat_a, flat_b, flat_clean, edge_i[mask], edge_j[mask],
    ))


def _local_relation_records(
    sample_id: str,
    split: str,
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
    clean: np.ndarray,
    strict_core: np.ndarray,
) -> List[Dict[str, Any]]:
    flat_a = pseudo_a.reshape(-1)
    flat_b = pseudo_b.reshape(-1)
    flat_clean = clean.reshape(-1)
    flat_core = strict_core.reshape(-1)
    valid = (pseudo_a > 0) & (pseudo_b > 0) & (clean > 0)
    edge_i, edge_j, axes = _local_edges(valid)
    relation_a = flat_a[edge_i] == flat_a[edge_j]
    relation_b = flat_b[edge_i] == flat_b[edge_j]
    consensus_same = relation_a & relation_b
    consensus_different = (~relation_a) & (~relation_b)
    conflict_a_same = relation_a & (~relation_b)
    conflict_b_same = (~relation_a) & relation_b
    core_valid = (flat_core[edge_i] > 0) & (flat_core[edge_j] > 0)
    strict_same = core_valid & (flat_core[edge_i] == flat_core[edge_j])
    strict_different = core_valid & (flat_core[edge_i] != flat_core[edge_j])

    direction_bits = np.zeros(flat_core.size, dtype=np.uint8)
    for axis in range(3):
        mask = strict_different & (axes == axis)
        bit = np.uint8(1 << axis)
        np.bitwise_or.at(direction_bits, edge_i[mask], bit)
        np.bitwise_or.at(direction_bits, edge_j[mask], bit)
    bit_count = np.asarray((0, 1, 1, 2, 1, 2, 2, 3), dtype=np.uint8)
    crossing_nodes = bit_count[direction_bits] >= 2
    strict_crossing = strict_different & (
        crossing_nodes[edge_i] | crossing_nodes[edge_j]
    )
    strict_ordinary_different = strict_different & (~strict_crossing)
    strict_boundary_nodes = np.zeros(flat_core.size, dtype=bool)
    strict_boundary_nodes[edge_i[strict_different]] = True
    strict_boundary_nodes[edge_j[strict_different]] = True
    strict_boundary_adjacent_same = strict_same & (
        strict_boundary_nodes[edge_i] | strict_boundary_nodes[edge_j]
    )

    records: List[Dict[str, Any]] = []
    categories = (
        (np.ones(edge_i.size, dtype=bool), "local_all_valid", "mixed"),
        (relation_a, "local_a_same", "same"),
        (~relation_a, "local_a_different", "different"),
        (relation_b, "local_b_same", "same"),
        (~relation_b, "local_b_different", "different"),
        (consensus_same, "local_ab_consensus_same", "same"),
        (consensus_different, "local_ab_consensus_different", "different"),
        (conflict_a_same, "local_conflict_a_same_b_different", "mixed"),
        (conflict_b_same, "local_conflict_a_different_b_same", "mixed"),
        (strict_same, "local_strict_core_same", "same"),
        (strict_different, "local_strict_core_different", "different"),
        (strict_crossing, "local_strict_crossing_different", "different"),
        (
            strict_ordinary_different,
            "local_strict_ordinary_different",
            "different",
        ),
        (
            strict_boundary_adjacent_same,
            "local_strict_boundary_adjacent_same",
            "same",
        ),
    )
    for mask, category, expected in categories:
        _subset_record(
            records, mask, sample_id=sample_id, split=split,
            category=category, expected_relation=expected,
            flat_a=flat_a, flat_b=flat_b, flat_clean=flat_clean,
            edge_i=edge_i, edge_j=edge_j,
        )
    return records


def _draw_group_values(
    groups: Sequence[np.ndarray],
    choices: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    output = np.empty(choices.size, dtype=np.int64)
    for group_index in np.unique(choices):
        mask = choices == group_index
        group = groups[int(group_index)]
        output[mask] = group[rng.integers(0, group.size, int(mask.sum()))]
    return output


def _far_enough(
    index_i: np.ndarray,
    index_j: np.ndarray,
    shape: Sequence[int],
    local_radius: int,
) -> np.ndarray:
    coordinates_i = np.column_stack(np.unravel_index(index_i, tuple(shape)))
    coordinates_j = np.column_stack(np.unravel_index(index_j, tuple(shape)))
    return np.max(np.abs(coordinates_i - coordinates_j), axis=1) > local_radius


def _sample_targeted_pairs(
    labels: np.ndarray,
    valid: np.ndarray,
    relation: str,
    number_of_pairs: int,
    local_radius: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    flat_labels = labels.reshape(-1)
    flat_valid = valid.reshape(-1) & (flat_labels > 0)
    groups = [
        np.flatnonzero(flat_valid & (flat_labels == label_id))
        for label_id in np.unique(flat_labels[flat_valid])
    ]
    groups = [group for group in groups if group.size > 0]
    if relation == "same":
        eligible = [group for group in groups if group.size >= 2]
        groups = eligible
    if not groups or (relation == "different" and len(groups) < 2):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()

    requested = max(0, int(number_of_pairs))
    accepted_i: List[np.ndarray] = []
    accepted_j: List[np.ndarray] = []
    accepted_count = 0
    attempts = 0
    while accepted_count < requested and attempts < 40:
        attempts += 1
        draw_count = max(1024, 2 * (requested - accepted_count))
        choices_i = rng.integers(0, len(groups), draw_count)
        if relation == "same":
            choices_j = choices_i
        elif relation == "different":
            offsets = rng.integers(1, len(groups), draw_count)
            choices_j = (choices_i + offsets) % len(groups)
        else:
            raise ValueError(f"unknown relation: {relation}")
        index_i = _draw_group_values(groups, choices_i, rng)
        index_j = _draw_group_values(groups, choices_j, rng)
        keep = (index_i != index_j) & _far_enough(
            index_i, index_j, labels.shape, local_radius
        )
        if np.any(keep):
            remaining = requested - accepted_count
            accepted_i.append(index_i[keep][:remaining])
            accepted_j.append(index_j[keep][:remaining])
            accepted_count += min(int(keep.sum()), remaining)
    if not accepted_i:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()
    return np.concatenate(accepted_i), np.concatenate(accepted_j)


def _sample_global_pairs(
    valid: np.ndarray,
    number_of_pairs: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    indices = np.flatnonzero(valid.reshape(-1))
    if indices.size < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()
    count = max(0, int(number_of_pairs))
    positions_i = rng.integers(0, indices.size, count)
    positions_j = rng.integers(0, indices.size - 1, count)
    positions_j += positions_j >= positions_i
    return indices[positions_i], indices[positions_j]


def _sampled_relation_records(
    sample_id: str,
    split: str,
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
    clean: np.ndarray,
    strict_core: np.ndarray,
    global_pairs: int,
    long_pairs_per_category: int,
    local_radius: int,
    seed: int,
) -> List[Dict[str, Any]]:
    flat_a = pseudo_a.reshape(-1)
    flat_b = pseudo_b.reshape(-1)
    flat_clean = clean.reshape(-1)
    valid = (pseudo_a > 0) & (pseudo_b > 0) & (clean > 0)
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []

    global_i, global_j = _sample_global_pairs(valid, global_pairs, rng)
    relation_a = flat_a[global_i] == flat_a[global_j]
    relation_b = flat_b[global_i] == flat_b[global_j]
    global_categories = (
        (np.ones(global_i.size, dtype=bool), "global_random_all", "mixed"),
        (relation_a & relation_b, "global_ab_consensus_same", "same"),
        ((~relation_a) & (~relation_b), "global_ab_consensus_different", "different"),
        (relation_a & (~relation_b), "global_conflict_a_same_b_different", "mixed"),
        ((~relation_a) & relation_b, "global_conflict_a_different_b_same", "mixed"),
    )
    for mask, category, expected in global_categories:
        records.append(_make_record(
            sample_id, split, "global", category, expected,
            "uniform random clean-valid pairs with replacement",
            flat_a, flat_b, flat_clean, global_i[mask], global_j[mask],
        ))

    definitions = (
        (pseudo_a, "long_a_same", "same"),
        (pseudo_a, "long_a_different", "different"),
        (pseudo_b, "long_b_same", "same"),
        (pseudo_b, "long_b_different", "different"),
        (strict_core, "long_strict_core_same", "same"),
        (strict_core, "long_strict_core_different", "different"),
    )
    for labels, category, expected in definitions:
        pair_i, pair_j = _sample_targeted_pairs(
            labels, valid, expected, long_pairs_per_category,
            local_radius, rng,
        )
        records.append(_make_record(
            sample_id, split, "long", category, expected,
            f"group-balanced Monte Carlo; Chebyshev distance > {local_radius}",
            flat_a, flat_b, flat_clean, pair_i, pair_j,
        ))
    return records


def _sample_ids(
    data_root: Path,
    requested: Optional[Sequence[str]],
) -> List[str]:
    directories = {
        name: data_root / name for name in ("pseudo_a", "pseudo_b", "clean")
    }
    for directory in directories.values():
        if not directory.is_dir():
            raise FileNotFoundError(directory)
    id_sets = {
        name: {path.stem for path in directory.glob("*.dat")}
        for name, directory in directories.items()
    }
    if requested:
        ids = sorted(dict.fromkeys(str(value) for value in requested))
        missing = {
            name: sorted(set(ids) - values)
            for name, values in id_sets.items()
            if set(ids) - values
        }
        if missing:
            raise FileNotFoundError(f"requested samples are incomplete: {missing}")
        return ids
    clean_ids = id_sets["clean"]
    missing_a = sorted(clean_ids - id_sets["pseudo_a"])
    missing_b = sorted(clean_ids - id_sets["pseudo_b"])
    if missing_a or missing_b:
        raise FileNotFoundError(
            f"clean samples missing pseudo labels: pseudo_a={missing_a}, "
            f"pseudo_b={missing_b}"
        )
    if not clean_ids:
        raise RuntimeError("clean directory contains no .dat volumes")
    return sorted(clean_ids)


def _infer_split(sample_id: str, split_mapping: Mapping[str, str]) -> str:
    if sample_id in split_mapping:
        return str(split_mapping[sample_id])
    try:
        number = int(sample_id.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return "unknown"
    if 180 <= number <= 199:
        return "val"
    if 200 <= number <= 219:
        return "test"
    return "unknown"


def _analyze_volume(
    sample_id: str,
    split: str,
    data_root: Path,
    shape: Sequence[int],
    minimum_ab_iou: float,
    global_pairs: int,
    long_pairs_per_category: int,
    local_radius: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    pseudo_a = read_instance_labels(
        data_root / "pseudo_a" / f"{sample_id}.dat", shape
    )
    pseudo_b = read_instance_labels(
        data_root / "pseudo_b" / f"{sample_id}.dat", shape
    )
    clean = read_instance_labels(
        data_root / "clean" / f"{sample_id}.dat", shape
    )
    if not np.any(clean > 0):
        raise ValueError(f"{sample_id}: clean contains no foreground instances")
    matching_foreground = (pseudo_a > 0) | (pseudo_b > 0) | (clean > 0)
    strict = build_strict_consensus_partition(
        pseudo_a, pseudo_b, matching_foreground, minimum_ab_iou
    )
    sample_number = 0
    try:
        sample_number = int(sample_id.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        pass
    sample_seed = int(seed + 1_000_003 * sample_number)
    records = _local_relation_records(
        sample_id, split, pseudo_a, pseudo_b, clean, strict.labels
    )
    records.extend(_sampled_relation_records(
        sample_id, split, pseudo_a, pseudo_b, clean, strict.labels,
        global_pairs, long_pairs_per_category, local_radius, sample_seed,
    ))
    metadata = {
        "sample_id": sample_id,
        "split": split,
        "clean_foreground_voxels": int(np.count_nonzero(clean > 0)),
        "joint_valid_voxels": int(np.count_nonzero(
            (pseudo_a > 0) & (pseudo_b > 0) & (clean > 0)
        )),
        "pseudo_a_instances": int(np.unique(pseudo_a[pseudo_a > 0]).size),
        "pseudo_b_instances": int(np.unique(pseudo_b[pseudo_b > 0]).size),
        "clean_instances": int(np.unique(clean[clean > 0]).size),
        "strict_core_instances": int(np.unique(
            strict.labels[strict.labels > 0]
        ).size),
        "strict_core_voxels": int(np.count_nonzero(strict.labels > 0)),
        "strict_core_clean_coverage": float(
            np.count_nonzero((strict.labels > 0) & (clean > 0))
            / max(np.count_nonzero(clean > 0), 1)
        ),
        "accepted_ab_matches": strict.number_of_accepted_matches,
        "mean_accepted_ab_iou": strict.mean_accepted_iou,
    }
    return records, metadata


def _aggregate_records(
    records: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for aggregate_split in ("all", "val", "test", "unknown"):
        selected = [
            row for row in records
            if aggregate_split == "all" or row["split"] == aggregate_split
        ]
        if not selected:
            continue
        categories = sorted({str(row["category"]) for row in selected})
        for category in categories:
            rows = [row for row in selected if row["category"] == category]
            counts = {
                field: int(sum(int(row[field]) for row in rows))
                for field in COUNT_FIELDS
            }
            expected = str(rows[0]["expected_relation"])
            metrics = _metrics_from_counts(counts, expected)
            macro_accuracy = _finite_mean(
                float(row["category_accuracy"]) for row in rows
            )
            output.append({
                "aggregate_split": aggregate_split,
                "scope": rows[0]["scope"],
                "category": category,
                "expected_relation": expected,
                "volume_count": len(rows),
                **counts,
                **metrics,
                "macro_category_accuracy": macro_accuracy,
            })
    return output


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _format_percent(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{100.0 * number:.2f}%" if math.isfinite(number) else "—"


def _write_report(
    path: Path,
    sample_ids: Sequence[str],
    aggregate_rows: Sequence[Mapping[str, Any]],
    metadata_rows: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
) -> None:
    all_rows = [row for row in aggregate_rows if row["aggregate_split"] == "all"]
    lines = [
        "# A/B伪标签点对关系与clean对比报告",
        "",
        f"- 数据目录：`{args.data_root}`",
        f"- 样本数：{len(sample_ids)}",
        f"- 体数据形状：{tuple(args.volume_shape)}",
        f"- A/B严格实例匹配最低IoU：{args.min_ab_iou}",
        f"- 每体全局随机点对：{args.global_pairs}",
        f"- 每体每类长程点对：{args.long_pairs_per_category}",
        f"- 长程定义：Chebyshev距离 > {args.local_radius}",
        "",
        "## 全部40个体的汇总",
        "",
        "| 点对类别 | 预期关系 | 点对数 | 类别正确率（micro） | 类别正确率（macro） | A正确率 | B正确率 | A/B共识正确率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in all_rows:
        lines.append(
            f"| `{row['category']}` | {row['expected_relation']} | "
            f"{int(row['pair_count']):,} | "
            f"{_format_percent(row['category_accuracy'])} | "
            f"{_format_percent(row['macro_category_accuracy'])} | "
            f"{_format_percent(row['a_accuracy'])} | "
            f"{_format_percent(row['b_accuracy'])} | "
            f"{_format_percent(row['ab_consensus_accuracy'])} |"
        )
    coverage = _finite_mean(
        float(row["strict_core_clean_coverage"]) for row in metadata_rows
    )
    lines.extend([
        "",
        "## 阅读原则",
        "",
        f"严格核心对clean前景的平均覆盖率为 {_format_percent(coverage)}。",
        "",
        "- `same`类别的正确率等于clean也判为同实例的比例；",
        "- `different`类别的正确率等于clean也判为异实例的比例；",
        "- `mixed`类别没有单一预期答案，应阅读A/B正确率、共识率和冲突率；",
        "- `local_*`穷举所有有效六邻接边，最接近训练期局部关系与图切割；",
        "- `long_*`按实例组均衡抽样并排除局部邻域，避免大实例完全支配结果；",
        "- `strict_crossing_different`复现当前采样器的多方向cannot-link定义；",
        "- 所有判断只比较同/异实例关系，不比较A、B、clean的实例编号；",
        "- 全局与长程结果是固定随机种子的Monte Carlo估计，局部结果是精确统计。",
        "",
        "## 输出文件",
        "",
        "- `aggregate_pair_metrics.csv`：总体以及val/test分组汇总；",
        "- `per_volume_pair_metrics.csv`：每个体、每类点对的详细结果；",
        "- `per_volume_metadata.csv`：实例数、严格核心覆盖率和A/B匹配情况；",
        "- `summary.json`：包含配置、计数和全部机器可读指标。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_analysis(args: argparse.Namespace) -> None:
    shape = tuple(int(value) for value in args.volume_shape)
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError("--volume-shape must contain three positive integers")
    if not 0.0 <= args.min_ab_iou <= 1.0:
        raise ValueError("--min-ab-iou must be in [0,1]")
    if args.global_pairs <= 0 or args.long_pairs_per_category <= 0:
        raise ValueError("pair sample counts must be positive")
    if args.local_radius < 1:
        raise ValueError("--local-radius must be at least 1")

    sample_ids = _sample_ids(args.data_root, args.sample_ids)
    split_mapping = load_split_mapping(args.data_root)
    all_records: List[Dict[str, Any]] = []
    metadata_rows: List[Dict[str, Any]] = []
    for position, sample_id in enumerate(sample_ids, start=1):
        split = _infer_split(sample_id, split_mapping)
        records, metadata = _analyze_volume(
            sample_id, split, args.data_root, shape, args.min_ab_iou,
            args.global_pairs, args.long_pairs_per_category,
            args.local_radius, args.seed,
        )
        all_records.extend(records)
        metadata_rows.append(metadata)
        print(
            f"[{position:02d}/{len(sample_ids):02d}] {sample_id} "
            f"strict-coverage={metadata['strict_core_clean_coverage']:.4f} "
            f"categories={len(records)}"
        )

    aggregate_rows = _aggregate_records(all_records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "per_volume_pair_metrics.csv", all_records)
    _write_csv(args.output_dir / "aggregate_pair_metrics.csv", aggregate_rows)
    _write_csv(args.output_dir / "per_volume_metadata.csv", metadata_rows)
    summary = {
        "configuration": {
            "data_root": str(args.data_root),
            "output_dir": str(args.output_dir),
            "volume_shape": list(shape),
            "minimum_ab_iou": float(args.min_ab_iou),
            "global_pairs_per_volume": int(args.global_pairs),
            "long_pairs_per_category_per_volume": int(
                args.long_pairs_per_category
            ),
            "local_radius": int(args.local_radius),
            "random_seed": int(args.seed),
            "relation_definition": "instance-ID invariant same/different",
        },
        "number_of_volumes": len(sample_ids),
        "sample_ids": list(sample_ids),
        "metadata": metadata_rows,
        "aggregate": aggregate_rows,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(_json_value(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_report(
        args.output_dir / "pair_relation_report.md",
        sample_ids, aggregate_rows, metadata_rows, args,
    )
    print(f"Analysis complete: {args.output_dir}")


def run_self_test() -> None:
    shape = (8, 8, 8)
    clean = np.zeros(shape, dtype=np.int64)
    clean[:4] = 1
    clean[4:] = 2
    pseudo_a = clean.copy()
    pseudo_b = clean.copy()
    pseudo_b[:4, 4:] = 3  # shared foreground, but B over-segments clean instance 1.
    strict = build_strict_consensus_partition(
        pseudo_a, pseudo_b, clean > 0, minimum_ab_iou=0.25
    )
    records = _local_relation_records(
        "synthetic", "test", pseudo_a, pseudo_b, clean, strict.labels
    )
    by_name = {row["category"]: row for row in records}
    if by_name["local_a_same"]["category_accuracy"] != 1.0:
        raise AssertionError(by_name["local_a_same"])
    conflict = by_name["local_conflict_a_same_b_different"]
    if conflict["pair_count"] <= 0 or conflict["conflict_a_accuracy"] != 1.0:
        raise AssertionError(conflict)
    rng = np.random.default_rng(7)
    pair_i, pair_j = _sample_targeted_pairs(
        strict.labels, clean > 0, "same", 1000, 1, rng
    )
    if pair_i.size != 1000:
        raise AssertionError(pair_i.size)
    clean_flat = clean.reshape(-1)
    if not np.all(clean_flat[pair_i] == clean_flat[pair_j]):
        raise AssertionError("strict same sampler generated a wrong clean relation")
    print("Pair-relation analysis self-test passed.")
    print("local categories:", len(records))
    print("synthetic conflict pairs:", conflict["pair_count"])
    print("sampled long same pairs:", pair_i.size)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare pseudo-A/B point-pair relations with clean labels"
    )
    parser.add_argument(
        "command", nargs="?", default="run", choices=("run", "self-test")
    )
    parser.add_argument("--data-root", type=Path, default=CFG.data_root)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            CFG.project_root
            / "net_result"
            / "C2R_PSEUDO_PAIR_RELATION_ANALYSIS"
        ),
    )
    parser.add_argument("--sample-ids", nargs="*", default=None)
    parser.add_argument(
        "--volume-shape", nargs=3, type=int, default=CFG.volume_shape,
        metavar=("D", "H", "W"),
    )
    parser.add_argument("--min-ab-iou", type=float, default=0.5)
    parser.add_argument(
        "--global-pairs", type=int, default=100_000,
        help="uniform random point pairs per volume",
    )
    parser.add_argument(
        "--long-pairs-per-category", type=int, default=20_000,
        help="targeted long-range pairs per source/relation category/volume",
    )
    parser.add_argument(
        "--local-radius", type=int, default=2,
        help="Chebyshev distance at or below this value is not long-range",
    )
    parser.add_argument("--seed", type=int, default=CFG.random_seed)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        run_self_test()
    else:
        run_analysis(args)


if __name__ == "__main__":
    main()

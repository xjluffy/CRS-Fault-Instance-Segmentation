"""
比较 pseudo_a、pseudo_b 的双源实例共识与 clean 人工标签。

这里的“共识”不比较实例编号是否相等，而是先根据三维实例区域
IoU 对 A/B 实例做 Hungarian 匹配，再取可靠匹配实例的空间交集
作为严格共识核心。同时对随机全局点对和六邻域局部点对计算
“A/B 关系一致时是否与 clean 关系一致”，避免实例编号置换影响。

默认读取：
    data/dsr_fis/pseudo_a/*.dat
    data/dsr_fis/pseudo_b/*.dat
    data/dsr_fis/clean/*.dat
    data/dsr_fis/binary/*.dat

输出：
    per_volume_metrics.csv
    summary.json
    metric_definitions.txt
    summary.png
    cases/<sample_id>_consensus.png

运行：
    python dsr_analyze_pseudo_consensus.py

快速试跑：
    python dsr_analyze_pseudo_consensus.py --sample-ids syn_0180

自检：
    python dsr_analyze_pseudo_consensus.py self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment

from dsr_config import CFG
from dsr_metrics import InstanceMetricEvaluator, METRIC_KEYS


ORIENTATION_NAMES = ("Depth", "Height", "Width")

PALETTE = {
    "blue": "#1473E6",
    "blue_dark": "#0B4A8B",
    "orange": "#E87521",
    "gold": "#C89B2C",
    "pink": "#B84A8B",
    "ink": "#252525",
    "muted": "#747474",
    "light": "#D9D9D9",
    "xlight": "#F2F2F2",
    "white": "#FFFFFF",
}


@dataclass(frozen=True)
class ConsensusPartition:
    """A/B 区域匹配后得到的严格共识核心。"""

    labels: np.ndarray
    matched_pairs: Tuple[Dict[str, float], ...]
    number_of_a_instances: int
    number_of_b_instances: int
    number_of_accepted_matches: int
    mean_accepted_iou: float


def validate_shape(values: Sequence[int]) -> Tuple[int, int, int]:
    if len(values) != 3:
        raise argparse.ArgumentTypeError("volume shape 必须包含三个整数")
    shape = tuple(int(value) for value in values)
    if min(shape) <= 0:
        raise argparse.ArgumentTypeError("volume shape 各维必须大于0")
    return shape


def read_float32_volume(path: Path, shape: Sequence[int]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    values = np.fromfile(path, dtype=np.float32)
    expected = int(np.prod(tuple(shape)))
    if values.size != expected:
        raise ValueError(
            f"{path} 体素数错误：应为 {expected}，实际为 {values.size}"
        )
    volume = values.reshape(tuple(shape))
    if not np.isfinite(volume).all():
        raise ValueError(f"{path} 包含 NaN 或 Inf")
    return volume


def read_binary(path: Path, shape: Sequence[int]) -> np.ndarray:
    volume = read_float32_volume(path, shape)
    valid = np.isclose(volume, 0.0, atol=1e-6) | np.isclose(
        volume, 1.0, atol=1e-6
    )
    if not valid.all():
        examples = np.unique(volume[~valid])[:10]
        raise ValueError(f"{path} 不是严格0/1二值体：{examples}")
    return volume > 0.5


def read_instance_labels(path: Path, shape: Sequence[int]) -> np.ndarray:
    volume = read_float32_volume(path, shape)
    rounded = np.rint(volume)
    maximum_error = float(np.max(np.abs(volume - rounded)))
    if maximum_error > 1e-4:
        raise ValueError(
            f"{path} 包含非整数实例标签，最大误差 {maximum_error}"
        )
    if np.any(rounded < 0):
        raise ValueError(f"{path} 包含负实例编号")
    return rounded.astype(np.int64, copy=False)


def common_sample_ids(
    data_root: Path,
    requested: Optional[Sequence[str]],
) -> List[str]:
    directory_names = ("pseudo_a", "pseudo_b", "clean", "binary")
    id_sets = []
    for name in directory_names:
        directory = data_root / name
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        id_sets.append({path.stem for path in directory.glob("*.dat")})

    common = set.intersection(*id_sets)
    if requested:
        missing = sorted(set(requested) - common)
        if missing:
            raise FileNotFoundError(
                "以下样本没有同时出现在 binary/pseudo_a/pseudo_b/clean："
                + ", ".join(missing)
            )
        return sorted(dict.fromkeys(str(value) for value in requested))

    sample_ids = sorted(common)
    if not sample_ids:
        raise RuntimeError("没有找到四个文件夹同名的 .dat 样本")
    return sample_ids


def load_split_mapping(data_root: Path) -> Dict[str, str]:
    manifest_path = data_root / "splits.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}
    for split in ("train", "val", "test"):
        for record in manifest.get("splits", {}).get(split, []):
            sample_id = record.get("sample_id")
            if sample_id:
                mapping[str(sample_id)] = split
    return mapping


def compact_positive_labels(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ids, inverse = np.unique(values[values > 0], return_inverse=True)
    return ids.astype(np.int64, copy=False), inverse.astype(np.int64, copy=False)


def contingency_iou(
    labels_left: np.ndarray,
    labels_right: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回实例ID、交集矩阵和区域IoU；实例编号只作为索引使用。"""
    valid = (
        valid_mask.astype(bool, copy=False)
        & (labels_left > 0)
        & (labels_right > 0)
    )
    left_values = labels_left[valid]
    right_values = labels_right[valid]
    left_ids = np.unique(left_values)
    right_ids = np.unique(right_values)
    intersections = np.zeros((len(left_ids), len(right_ids)), dtype=np.float64)
    if left_values.size and left_ids.size and right_ids.size:
        left_positions = np.searchsorted(left_ids, left_values)
        right_positions = np.searchsorted(right_ids, right_values)
        np.add.at(intersections, (left_positions, right_positions), 1.0)

    left_sizes = np.asarray(
        [np.sum(valid & (labels_left == label_id)) for label_id in left_ids],
        dtype=np.float64,
    )
    right_sizes = np.asarray(
        [np.sum(valid & (labels_right == label_id)) for label_id in right_ids],
        dtype=np.float64,
    )
    unions = left_sizes[:, None] + right_sizes[None, :] - intersections
    iou = np.divide(
        intersections,
        unions,
        out=np.zeros_like(intersections),
        where=unions > 0,
    )
    return left_ids, right_ids, intersections, iou


def build_strict_consensus_partition(
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
    foreground_mask: np.ndarray,
    minimum_ab_iou: float,
) -> ConsensusPartition:
    """
    用 A/B 三维实例区域 IoU 做一对一匹配，再取匹配区域交集。

    如果 A/B 仅实例编号不同但空间分区相同，得到完整共识；如果
    一方发生分裂、合并或边界偏移，只保留双方真正重叠的核心。
    """
    valid = foreground_mask & (pseudo_a > 0) & (pseudo_b > 0)
    a_ids, b_ids, intersections, iou = contingency_iou(
        pseudo_a, pseudo_b, valid
    )
    if iou.size:
        rows, columns = linear_sum_assignment(-iou)
    else:
        rows = np.empty(0, dtype=np.int64)
        columns = np.empty(0, dtype=np.int64)

    labels = np.zeros_like(pseudo_a, dtype=np.int64)
    matches: List[Dict[str, float]] = []
    accepted_iou: List[float] = []
    consensus_id = 1
    for row, column in zip(rows.tolist(), columns.tolist()):
        match_iou = float(iou[row, column])
        accepted = bool(
            match_iou >= minimum_ab_iou and intersections[row, column] > 0
        )
        a_id = int(a_ids[row])
        b_id = int(b_ids[column])
        overlap = valid & (pseudo_a == a_id) & (pseudo_b == b_id)
        matches.append(
            {
                "pseudo_a_id": float(a_id),
                "pseudo_b_id": float(b_id),
                "iou": match_iou,
                "intersection_voxels": float(intersections[row, column]),
                "accepted": float(accepted),
            }
        )
        if not accepted:
            continue
        labels[overlap] = consensus_id
        consensus_id += 1
        accepted_iou.append(match_iou)

    return ConsensusPartition(
        labels=labels,
        matched_pairs=tuple(matches),
        number_of_a_instances=int(len(a_ids)),
        number_of_b_instances=int(len(b_ids)),
        number_of_accepted_matches=int(len(accepted_iou)),
        mean_accepted_iou=(
            float(np.mean(accepted_iou)) if accepted_iou else float("nan")
        ),
    )


def safe_partition_metrics(
    evaluator: InstanceMetricEvaluator,
    prediction: np.ndarray,
    clean: np.ndarray,
    valid_mask: np.ndarray,
) -> Dict[str, float]:
    if int(valid_mask.sum()) == 0:
        return {key: float("nan") for key in METRIC_KEYS}
    return evaluator.evaluate(
        prediction=prediction,
        ground_truth=clean,
        foreground_mask=valid_mask,
    )


def label_invariant_region_scores(
    prediction: np.ndarray,
    clean: np.ndarray,
    clean_valid: np.ndarray,
) -> Dict[str, float]:
    """Hungarian匹配后的已覆盖区域纯度、clean召回率和F1。"""
    valid = clean_valid.astype(bool, copy=False)
    covered = valid & (prediction > 0)
    gt_ids, pred_ids, intersections, _ = contingency_iou(
        clean, prediction, valid
    )
    if intersections.size:
        rows, columns = linear_sum_assignment(-intersections)
        matched_voxels = float(intersections[rows, columns].sum())
    else:
        matched_voxels = 0.0
    covered_count = int(covered.sum())
    clean_count = int(valid.sum())
    precision = matched_voxels / max(covered_count, 1)
    recall = matched_voxels / max(clean_count, 1)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "coverage": covered_count / max(clean_count, 1),
        "matched_voxel_precision": precision,
        "matched_clean_recall": recall,
        "matched_voxel_f1": f1,
        "matched_voxels": matched_voxels,
        "covered_voxels": float(covered_count),
        "clean_voxels": float(clean_count),
        "clean_instances": float(len(gt_ids)),
        "predicted_instances": float(len(pred_ids)),
    }


def relation_summary(
    relation_a: np.ndarray,
    relation_b: np.ndarray,
    relation_clean: np.ndarray,
) -> Dict[str, float]:
    if not (
        relation_a.shape == relation_b.shape == relation_clean.shape
    ):
        raise ValueError("三套点对关系形状不一致")
    number_of_pairs = int(relation_a.size)
    if number_of_pairs == 0:
        return {
            "number_of_pairs": 0.0,
            "consensus_coverage": float("nan"),
            "consensus_accuracy": float("nan"),
            "consensus_balanced_accuracy": float("nan"),
            "consensus_same_accuracy": float("nan"),
            "consensus_different_accuracy": float("nan"),
            "conflict_rate": float("nan"),
            "conflict_a_accuracy": float("nan"),
            "conflict_b_accuracy": float("nan"),
        }

    consensus = relation_a == relation_b
    conflict = ~consensus
    same_consensus = consensus & relation_a
    different_consensus = consensus & ~relation_a

    def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
        return float(values[mask].mean()) if np.any(mask) else float("nan")

    same_accuracy = masked_mean(relation_clean, same_consensus)
    different_accuracy = masked_mean(~relation_clean, different_consensus)
    valid_balanced = [
        value
        for value in (same_accuracy, different_accuracy)
        if math.isfinite(value)
    ]
    return {
        "number_of_pairs": float(number_of_pairs),
        "consensus_coverage": float(consensus.mean()),
        "consensus_accuracy": masked_mean(
            relation_a == relation_clean, consensus
        ),
        "consensus_balanced_accuracy": (
            float(np.mean(valid_balanced))
            if valid_balanced
            else float("nan")
        ),
        "consensus_same_accuracy": same_accuracy,
        "consensus_different_accuracy": different_accuracy,
        "conflict_rate": float(conflict.mean()),
        "conflict_a_accuracy": masked_mean(
            relation_a == relation_clean, conflict
        ),
        "conflict_b_accuracy": masked_mean(
            relation_b == relation_clean, conflict
        ),
    }


def sampled_global_relation_metrics(
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
    clean: np.ndarray,
    valid_mask: np.ndarray,
    number_of_samples: int,
    seed: int,
) -> Dict[str, float]:
    valid_indices = np.flatnonzero(
        valid_mask.reshape(-1)
        & (pseudo_a.reshape(-1) > 0)
        & (pseudo_b.reshape(-1) > 0)
        & (clean.reshape(-1) > 0)
    )
    number_of_points = int(valid_indices.size)
    if number_of_points < 2:
        return relation_summary(
            np.empty(0, dtype=bool),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=bool),
        )

    rng = np.random.default_rng(seed)
    sample_count = max(1, int(number_of_samples))
    positions_i = rng.integers(0, number_of_points, size=sample_count)
    positions_j = rng.integers(0, number_of_points - 1, size=sample_count)
    positions_j += positions_j >= positions_i
    indices_i = valid_indices[positions_i]
    indices_j = valid_indices[positions_j]

    a_flat = pseudo_a.reshape(-1)
    b_flat = pseudo_b.reshape(-1)
    clean_flat = clean.reshape(-1)
    return relation_summary(
        a_flat[indices_i] == a_flat[indices_j],
        b_flat[indices_i] == b_flat[indices_j],
        clean_flat[indices_i] == clean_flat[indices_j],
    )


def local_six_neighbour_relation_metrics(
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
    clean: np.ndarray,
    valid_mask: np.ndarray,
) -> Dict[str, float]:
    relations_a: List[np.ndarray] = []
    relations_b: List[np.ndarray] = []
    relations_clean: List[np.ndarray] = []
    valid = (
        valid_mask
        & (pseudo_a > 0)
        & (pseudo_b > 0)
        & (clean > 0)
    )
    for axis in range(3):
        left_slices = [slice(None)] * 3
        right_slices = [slice(None)] * 3
        left_slices[axis] = slice(0, -1)
        right_slices[axis] = slice(1, None)
        left = tuple(left_slices)
        right = tuple(right_slices)
        pair_valid = valid[left] & valid[right]
        if not np.any(pair_valid):
            continue
        relations_a.append(
            (pseudo_a[left][pair_valid] == pseudo_a[right][pair_valid])
        )
        relations_b.append(
            (pseudo_b[left][pair_valid] == pseudo_b[right][pair_valid])
        )
        relations_clean.append(
            (clean[left][pair_valid] == clean[right][pair_valid])
        )
    if not relations_a:
        empty = np.empty(0, dtype=bool)
        return relation_summary(empty, empty, empty)
    return relation_summary(
        np.concatenate(relations_a),
        np.concatenate(relations_b),
        np.concatenate(relations_clean),
    )


def add_prefix(values: Mapping[str, float], prefix: str) -> Dict[str, float]:
    return {f"{prefix}{key}": float(value) for key, value in values.items()}


def contiguous_display_labels(
    labels: np.ndarray,
) -> Tuple[np.ndarray, Dict[int, int]]:
    output = np.zeros_like(labels, dtype=np.int64)
    mapping: Dict[int, int] = {}
    for display_id, source_id in enumerate(
        np.unique(labels[labels > 0]).tolist(), start=1
    ):
        mapping[int(source_id)] = int(display_id)
        output[labels == int(source_id)] = int(display_id)
    return output, mapping


def align_to_clean_for_display(
    prediction: np.ndarray,
    clean: np.ndarray,
    clean_valid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    clean_display, clean_mapping = contiguous_display_labels(clean)
    gt_ids, pred_ids, _, iou = contingency_iou(
        clean, prediction, clean_valid
    )
    if iou.size:
        rows, columns = linear_sum_assignment(-iou)
    else:
        rows = np.empty(0, dtype=np.int64)
        columns = np.empty(0, dtype=np.int64)
    prediction_mapping: Dict[int, int] = {}
    for row, column in zip(rows.tolist(), columns.tolist()):
        prediction_mapping[int(pred_ids[column])] = clean_mapping[int(gt_ids[row])]
    next_display = len(clean_mapping) + 1
    for pred_id in np.unique(prediction[prediction > 0]).tolist():
        pred_id = int(pred_id)
        if pred_id not in prediction_mapping:
            prediction_mapping[pred_id] = next_display
            next_display += 1
    prediction_display = np.zeros_like(prediction, dtype=np.int64)
    for pred_id, display_id in prediction_mapping.items():
        prediction_display[prediction == pred_id] = display_id
    return clean_display, prediction_display


def instance_colormap(number_of_labels: int) -> ListedColormap:
    colors: List[Tuple[float, float, float, float]] = [
        (0.0, 0.0, 0.0, 1.0)
    ]
    hsv = plt.get_cmap("hsv")
    golden = 0.6180339887498949
    for index in range(1, number_of_labels + 1):
        red, green, blue, _ = hsv((index * golden) % 1.0)
        colors.append((float(red), float(green), float(blue), 1.0))
    return ListedColormap(colors)


def extract_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.rot90(np.take(volume, indices=index, axis=axis))


def informative_slice(
    clean_valid: np.ndarray,
    status: np.ndarray,
    axis: int,
) -> int:
    reduction_axes = tuple(value for value in range(3) if value != axis)
    foreground_counts = clean_valid.sum(axis=reduction_axes)
    difficult_counts = ((status == 2) | (status == 3)).sum(axis=reduction_axes)
    score = foreground_counts.astype(np.float64) + 2.0 * difficult_counts
    return int(np.argmax(score))


def render_case(
    sample_id: str,
    split: str,
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
    consensus: np.ndarray,
    clean: np.ndarray,
    clean_valid: np.ndarray,
    binary: np.ndarray,
    metrics: Mapping[str, Any],
    output_path: Path,
    dpi: int,
) -> None:
    clean_display, a_display = align_to_clean_for_display(
        pseudo_a, clean, clean_valid
    )
    _, b_display = align_to_clean_for_display(pseudo_b, clean, clean_valid)
    _, consensus_display = align_to_clean_for_display(
        consensus, clean, clean_valid
    )
    status = np.zeros_like(clean, dtype=np.int8)
    covered = clean_valid & (consensus > 0)
    status[covered & (consensus_display == clean_display)] = 1
    status[covered & (consensus_display != clean_display)] = 2
    status[clean_valid & ~covered] = 3
    status[binary & ~clean_valid] = 4

    maximum_label = int(
        max(
            clean_display.max(),
            a_display.max(),
            b_display.max(),
            consensus_display.max(),
            1,
        )
    )
    label_cmap = instance_colormap(maximum_label)
    status_cmap = ListedColormap(
        [
            "#000000",
            PALETTE["blue"],
            PALETTE["orange"],
            PALETTE["pink"],
            PALETTE["muted"],
        ]
    )

    figure, axes = plt.subplots(
        3,
        5,
        figsize=(18.0, 11.0),
        constrained_layout=True,
    )
    columns = (
        "Clean instances",
        "Pseudo A (aligned colors)",
        "Pseudo B (aligned colors)",
        "Strict A/B consensus",
        "Consensus status",
    )
    volumes = (
        clean_display,
        a_display,
        b_display,
        consensus_display,
        status,
    )
    for axis in range(3):
        slice_index = informative_slice(clean_valid, status, axis)
        for column, volume in enumerate(volumes):
            image_axis = axes[axis, column]
            panel = extract_slice(volume, axis, slice_index)
            if column < 4:
                image_axis.imshow(
                    panel,
                    cmap=label_cmap,
                    vmin=0,
                    vmax=maximum_label,
                    interpolation="nearest",
                )
            else:
                image_axis.imshow(
                    panel,
                    cmap=status_cmap,
                    vmin=0,
                    vmax=4,
                    interpolation="nearest",
                )
            if axis == 0:
                image_axis.set_title(columns[column], fontsize=10)
            if column == 0:
                image_axis.set_ylabel(
                    f"{ORIENTATION_NAMES[axis]}\nslice {slice_index}",
                    fontsize=9,
                )
            image_axis.set_xticks([])
            image_axis.set_yticks([])

    title = (
        f"{sample_id} ({split}) | strict coverage "
        f"{float(metrics['consensus_coverage']):.3f} | region precision "
        f"{float(metrics['consensus_matched_voxel_precision']):.3f} | "
        f"full ARI {float(metrics['consensus_full_ari']):.3f} | "
        f"full HmIoU {float(metrics['consensus_full_hungarian_miou']):.3f} | "
        f"local relation accuracy "
        f"{float(metrics['local_consensus_accuracy']):.3f}"
    )
    figure.suptitle(title, fontsize=12)
    figure.legend(
        handles=(
            Patch(facecolor=PALETTE["blue"], label="Consensus core matches clean"),
            Patch(facecolor=PALETTE["orange"], label="Consensus core assigned to wrong clean instance"),
            Patch(facecolor=PALETTE["pink"], label="No trusted strict A/B consensus"),
            Patch(facecolor=PALETTE["muted"], label="Binary foreground ignored by clean"),
        ),
        loc="outside lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def finite_mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    values = np.asarray(
        [float(row.get(key, float("nan"))) for row in rows],
        dtype=np.float64,
    )
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def finite_std(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    values = np.asarray(
        [float(row.get(key, float("nan"))) for row in rows],
        dtype=np.float64,
    )
    values = values[np.isfinite(values)]
    return float(values.std(ddof=0)) if values.size else float("nan")


def build_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "number_of_volumes": len(rows),
        "sample_ids": [str(row["sample_id"]) for row in rows],
        "macro": {},
    }
    keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if key not in {"sample_id", "split"}
            and isinstance(value, (int, float, np.integer, np.floating))
        }
    )
    for key in keys:
        summary["macro"][key] = finite_mean(rows, key)
        summary["macro"][f"{key}_std"] = finite_std(rows, key)
    return summary


def render_summary(
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    output_path: Path,
    dpi: int,
) -> None:
    macro = summary["macro"]
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(15.5, 10.5),
        constrained_layout=True,
    )

    metric_labels = ("ARI", "AMI", "Homogeneity", "Completeness", "HmIoU")
    methods = (
        ("Pseudo A", "a", PALETTE["blue"], "//"),
        ("Pseudo B", "b", PALETTE["orange"], "\\\\"),
        ("Consensus: full clean", "consensus_full", PALETTE["gold"], "xx"),
        ("Consensus: covered core", "consensus_covered", PALETTE["ink"], ".."),
    )
    metric_keys = ("ari", "ami", "homogeneity", "completeness", "hungarian_miou")
    x = np.arange(len(metric_keys), dtype=np.float64)
    width = 0.19
    for method_index, (label, prefix, color, hatch) in enumerate(methods):
        values = [float(macro[f"{prefix}_{key}"]) for key in metric_keys]
        axes[0, 0].bar(
            x + (method_index - 1.5) * width,
            values,
            width=width,
            label=label,
            color=color,
            edgecolor=PALETTE["ink"],
            linewidth=0.5,
            hatch=hatch,
        )
    axes[0, 0].set_title("Partition similarity to clean", loc="left", fontsize=12)
    axes[0, 0].set_ylabel("Macro score")
    axes[0, 0].set_ylim(0.0, 1.0)
    axes[0, 0].set_xticks(x, metric_labels, rotation=15, ha="right")
    axes[0, 0].grid(axis="y", color=PALETTE["light"], linewidth=0.6)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)

    split_styles = {
        "val": (PALETTE["blue"], "o"),
        "test": (PALETTE["orange"], "s"),
        "unknown": (PALETTE["muted"], "^")
    }
    for split in sorted({str(row.get("split", "unknown")) for row in rows}):
        split_rows = [row for row in rows if str(row.get("split", "unknown")) == split]
        color, marker = split_styles.get(split, split_styles["unknown"])
        axes[0, 1].scatter(
            [float(row["consensus_coverage"]) for row in split_rows],
            [float(row["consensus_matched_voxel_precision"]) for row in split_rows],
            label=split,
            color=color,
            marker=marker,
            edgecolor=PALETTE["ink"],
            linewidth=0.45,
            alpha=0.85,
            s=42,
        )
    worst_rows = sorted(
        rows,
        key=lambda row: float(row["consensus_matched_voxel_f1"]),
    )[: min(3, len(rows))]
    for row in worst_rows:
        axes[0, 1].annotate(
            str(row["sample_id"]),
            (
                float(row["consensus_coverage"]),
                float(row["consensus_matched_voxel_precision"]),
            ),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            color=PALETTE["ink"],
        )
    axes[0, 1].set_title(
        "Strict consensus coverage vs matched-region precision",
        loc="left",
        fontsize=12,
    )
    axes[0, 1].set_xlabel("Clean foreground coverage")
    axes[0, 1].set_ylabel("Hungarian-matched voxel precision")
    axes[0, 1].set_xlim(0.0, 1.02)
    axes[0, 1].set_ylim(0.0, 1.02)
    axes[0, 1].grid(color=PALETTE["light"], linewidth=0.6)
    axes[0, 1].legend(frameon=False, fontsize=8)

    relation_metrics = (
        ("Consensus coverage", "consensus_coverage"),
        ("Consensus accuracy", "consensus_accuracy"),
        ("Balanced accuracy", "consensus_balanced_accuracy"),
    )
    relation_x = np.arange(len(relation_metrics), dtype=np.float64)
    relation_width = 0.34
    for index, (label, prefix, color, hatch) in enumerate(
        (
            ("Random global pairs", "global", PALETTE["blue"], "//"),
            ("Six-neighbour local pairs", "local", PALETTE["orange"], "\\\\"),
        )
    ):
        values = [
            float(macro[f"{prefix}_{metric_key}"])
            for _, metric_key in relation_metrics
        ]
        bars = axes[1, 0].bar(
            relation_x + (index - 0.5) * relation_width,
            values,
            width=relation_width,
            label=label,
            color=color,
            edgecolor=PALETTE["ink"],
            linewidth=0.5,
            hatch=hatch,
        )
        axes[1, 0].bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    axes[1, 0].set_title(
        "A/B relation consensus compared with clean",
        loc="left",
        fontsize=12,
    )
    axes[1, 0].set_ylabel("Macro score")
    axes[1, 0].set_ylim(0.0, 1.08)
    axes[1, 0].set_xticks(
        relation_x,
        [label for label, _ in relation_metrics],
        rotation=12,
        ha="right",
    )
    axes[1, 0].grid(axis="y", color=PALETTE["light"], linewidth=0.6)
    axes[1, 0].legend(frameon=False, fontsize=8)

    ordered = sorted(rows, key=lambda row: float(row["consensus_coverage"]))
    positions = np.arange(len(ordered))
    coverage = np.asarray(
        [float(row["consensus_coverage"]) for row in ordered]
    )
    precision = np.asarray(
        [float(row["consensus_matched_voxel_precision"]) for row in ordered]
    )
    axes[1, 1].plot(
        positions,
        coverage,
        color=PALETTE["blue"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        label="Coverage",
    )
    axes[1, 1].plot(
        positions,
        precision,
        color=PALETTE["orange"],
        marker="s",
        fillstyle="none",
        markersize=3,
        linewidth=1.2,
        label="Matched-region precision",
    )
    axes[1, 1].set_title(
        "Per-volume strict consensus quality",
        loc="left",
        fontsize=12,
    )
    axes[1, 1].set_xlabel("Volumes sorted by consensus coverage")
    axes[1, 1].set_ylabel("Score")
    axes[1, 1].set_ylim(0.0, 1.02)
    axes[1, 1].grid(axis="y", color=PALETTE["light"], linewidth=0.6)
    axes[1, 1].legend(frameon=False, fontsize=8)
    if len(ordered) <= 20:
        axes[1, 1].set_xticks(
            positions,
            [str(row["sample_id"]) for row in ordered],
            rotation=75,
            fontsize=7,
        )

    figure.suptitle(
        f"Pseudo A/B strict consensus vs clean | {len(rows)} volumes | "
        "instance IDs are permutation-invariant",
        fontsize=14,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def analyze_volume(
    sample_id: str,
    split: str,
    data_root: Path,
    shape: Sequence[int],
    minimum_ab_iou: float,
    pair_samples: int,
    seed: int,
    evaluator: InstanceMetricEvaluator,
    case_output_path: Optional[Path],
    dpi: int,
) -> Dict[str, Any]:
    binary = read_binary(data_root / "binary" / f"{sample_id}.dat", shape)
    pseudo_a = read_instance_labels(
        data_root / "pseudo_a" / f"{sample_id}.dat", shape
    )
    pseudo_b = read_instance_labels(
        data_root / "pseudo_b" / f"{sample_id}.dat", shape
    )
    clean = read_instance_labels(
        data_root / "clean" / f"{sample_id}.dat", shape
    )
    clean_valid = binary & (clean > 0)
    if not np.any(clean_valid):
        raise ValueError(f"{sample_id} 没有 clean 有效前景")

    consensus = build_strict_consensus_partition(
        pseudo_a=pseudo_a,
        pseudo_b=pseudo_b,
        foreground_mask=binary,
        minimum_ab_iou=minimum_ab_iou,
    )
    covered = clean_valid & (consensus.labels > 0)

    row: Dict[str, Any] = {
        "sample_id": sample_id,
        "split": split,
        "foreground_voxels": int(binary.sum()),
        "clean_valid_voxels": int(clean_valid.sum()),
        "clean_instances": int(np.unique(clean[clean_valid]).size),
        "pseudo_a_instances": int(np.unique(pseudo_a[pseudo_a > 0]).size),
        "pseudo_b_instances": int(np.unique(pseudo_b[pseudo_b > 0]).size),
        "ab_accepted_matches": consensus.number_of_accepted_matches,
        "ab_mean_accepted_iou": consensus.mean_accepted_iou,
        "minimum_ab_iou": float(minimum_ab_iou),
    }

    for prefix, prediction, mask in (
        ("a_", pseudo_a, clean_valid),
        ("b_", pseudo_b, clean_valid),
        ("consensus_full_", consensus.labels, clean_valid),
        ("consensus_covered_", consensus.labels, covered),
    ):
        row.update(
            add_prefix(
                safe_partition_metrics(evaluator, prediction, clean, mask),
                prefix,
            )
        )

    region_scores = label_invariant_region_scores(
        consensus.labels, clean, clean_valid
    )
    row.update(add_prefix(region_scores, "consensus_"))

    sample_offset = int(sample_id.split("_")[-1]) if "_" in sample_id else 0
    global_relations = sampled_global_relation_metrics(
        pseudo_a,
        pseudo_b,
        clean,
        clean_valid,
        number_of_samples=pair_samples,
        seed=seed + sample_offset * 1_000_003,
    )
    local_relations = local_six_neighbour_relation_metrics(
        pseudo_a, pseudo_b, clean, clean_valid
    )
    row.update(add_prefix(global_relations, "global_"))
    row.update(add_prefix(local_relations, "local_"))

    if case_output_path is not None:
        render_case(
            sample_id=sample_id,
            split=split,
            pseudo_a=pseudo_a,
            pseudo_b=pseudo_b,
            consensus=consensus.labels,
            clean=clean,
            clean_valid=clean_valid,
            binary=binary,
            metrics=row,
            output_path=case_output_path,
            dpi=dpi,
        )
    return row


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [key for key in ("sample_id", "split") if key in fieldnames]
    fieldnames = preferred + [key for key in fieldnames if key not in preferred]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(values: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(values, ensure_ascii=False, indent=2, allow_nan=True),
        encoding="utf-8",
    )


def write_metric_definitions(path: Path) -> None:
    text = """双源共识与 clean 对比指标说明

1. 实例编号不参与正确性判断。A/B、consensus 与 clean 均通过实例区域
   重叠或点对同/异关系比较，实例ID可任意置换。

2. Strict consensus partition：先用三维实例 IoU 对 A/B 做 Hungarian
   一对一匹配；只有 IoU 不低于 --min-ab-iou 的匹配被接受；最终共识
   实例取 A实例区域 ∩ B实例区域。未覆盖位置表示“不确定”，不是直接
   判为分割错误。

3. consensus_coverage：严格共识核心覆盖的 clean 有效前景比例。

4. consensus_matched_voxel_precision：把共识实例与 clean 实例做
   Hungarian 最大交集匹配后，匹配正确体素数 / 共识覆盖体素数。
   它回答“被A/B共同认可的区域有多纯”。

5. consensus_matched_clean_recall：匹配正确体素数 / clean有效前景数。
   它同时考虑共识覆盖不足。

6. consensus_full_*：在全部 clean 有效前景上评价严格共识，未覆盖点
   以 prediction=0 参与 ARI/AMI/Homogeneity/Completeness，并在
   Hungarian mIoU 中受到惩罚。

7. consensus_covered_*：只在共识已覆盖点上评价分区纯度。该组指标
   必须与 consensus_coverage 一起阅读，不能单独宣称整体性能。

8. global_*：从 clean 有效前景随机抽取点对。A/B都判断同实例或都
   判断不同实例时属于关系共识；比较该关系与clean关系是否一致。

9. local_*：对全部有效六邻域点对做同样计算，更关注实例边缘、断层
   接触和交叉附近的局部关系。

10. consensus_balanced_accuracy：共识同实例准确率与共识不同实例
    准确率的平均，避免随机全局点对被“不同实例”数量主导。
"""
    path.write_text(text, encoding="utf-8")


def run_analysis(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root).resolve()
    output_directory = Path(args.output_dir).resolve()
    shape = tuple(int(value) for value in args.volume_shape)
    if not 0.0 <= args.min_ab_iou <= 1.0:
        raise ValueError("--min-ab-iou 必须位于[0,1]")
    if args.pair_samples <= 0:
        raise ValueError("--pair-samples 必须大于0")

    sample_ids = common_sample_ids(data_root, args.sample_ids)
    split_mapping = load_split_mapping(data_root)
    evaluator = InstanceMetricEvaluator()
    rows: List[Dict[str, Any]] = []
    render_limit = len(sample_ids) if args.case_limit <= 0 else args.case_limit

    print(f"发现 {len(sample_ids)} 个 binary/A/B/clean 同名样本。")
    print(f"输出目录：{output_directory}")
    for index, sample_id in enumerate(sample_ids, start=1):
        render_case_figure = (
            not args.skip_case_figures and index <= render_limit
        )
        case_path = (
            output_directory / "cases" / f"{sample_id}_consensus.png"
            if render_case_figure
            else None
        )
        row = analyze_volume(
            sample_id=sample_id,
            split=split_mapping.get(sample_id, "unknown"),
            data_root=data_root,
            shape=shape,
            minimum_ab_iou=args.min_ab_iou,
            pair_samples=args.pair_samples,
            seed=args.seed,
            evaluator=evaluator,
            case_output_path=case_path,
            dpi=args.dpi,
        )
        rows.append(row)
        print(
            f"[{index:02d}/{len(sample_ids):02d}] {sample_id} "
            f"coverage={float(row['consensus_coverage']):.4f} "
            f"precision={float(row['consensus_matched_voxel_precision']):.4f} "
            f"full-ARI={float(row['consensus_full_ari']):.4f} "
            f"local-rel-acc={float(row['local_consensus_accuracy']):.4f}"
        )

    summary = build_summary(rows)
    summary.update(
        {
            "data_root": str(data_root),
            "volume_shape": list(shape),
            "minimum_ab_iou": float(args.min_ab_iou),
            "global_pair_samples_per_volume": int(args.pair_samples),
            "random_seed": int(args.seed),
            "strict_consensus_definition": (
                "Hungarian A/B instance IoU matching followed by accepted "
                "matched-region intersection"
            ),
        }
    )
    write_csv(rows, output_directory / "per_volume_metrics.csv")
    write_json(summary, output_directory / "summary.json")
    write_metric_definitions(output_directory / "metric_definitions.txt")
    render_summary(
        rows,
        summary,
        output_directory / "summary.png",
        dpi=args.dpi,
    )
    print("\n分析完成：")
    print(f"  汇总图：{output_directory / 'summary.png'}")
    print(f"  汇总JSON：{output_directory / 'summary.json'}")
    print(f"  逐体CSV：{output_directory / 'per_volume_metrics.csv'}")
    if not args.skip_case_figures:
        print(f"  逐体切片图：{output_directory / 'cases'}")


def run_self_test() -> None:
    shape = (8, 8, 8)
    foreground = np.zeros(shape, dtype=bool)
    foreground[1:7, 1:7, 1:7] = True
    clean = np.zeros(shape, dtype=np.int64)
    clean[1:4, 1:7, 1:7] = 3
    clean[4:7, 1:7, 1:7] = 9

    pseudo_a = np.zeros_like(clean)
    pseudo_a[1:4, 1:7, 1:7] = 1
    pseudo_a[4:7, 1:7, 1:7] = 2
    pseudo_b = np.zeros_like(clean)
    pseudo_b[1:4, 1:7, 1:7] = 17
    pseudo_b[4:7, 1:7, 1:7] = 29

    consensus = build_strict_consensus_partition(
        pseudo_a,
        pseudo_b,
        foreground,
        minimum_ab_iou=0.5,
    )
    if not np.array_equal(consensus.labels > 0, foreground):
        raise AssertionError("仅实例编号不同的A/B没有得到完整空间共识")
    evaluator = InstanceMetricEvaluator()
    metrics = evaluator.evaluate(consensus.labels, clean, foreground)
    if not all(abs(float(metrics[key]) - 1.0) < 1e-8 for key in METRIC_KEYS):
        raise AssertionError(f"置换不变完美分区指标错误：{metrics}")

    pseudo_b_merged = np.zeros_like(clean)
    pseudo_b_merged[foreground] = 7
    partial = build_strict_consensus_partition(
        pseudo_a,
        pseudo_b_merged,
        foreground,
        minimum_ab_iou=0.4,
    )
    scores = label_invariant_region_scores(partial.labels, clean, foreground)
    if not 0.45 <= scores["coverage"] <= 0.55:
        raise AssertionError(f"分裂/合并共识覆盖率异常：{scores}")
    if abs(scores["matched_voxel_precision"] - 1.0) > 1e-8:
        raise AssertionError(f"严格共识核心纯度应为1：{scores}")

    global_metrics = sampled_global_relation_metrics(
        pseudo_a,
        pseudo_b,
        clean,
        foreground,
        number_of_samples=10_000,
        seed=2025,
    )
    local_metrics = local_six_neighbour_relation_metrics(
        pseudo_a, pseudo_b, clean, foreground
    )
    if abs(global_metrics["consensus_accuracy"] - 1.0) > 1e-8:
        raise AssertionError(global_metrics)
    if abs(local_metrics["consensus_accuracy"] - 1.0) > 1e-8:
        raise AssertionError(local_metrics)

    print("dsr_analyze_pseudo_consensus self-test passed.")
    print("permutation-invariant full consensus :", float(metrics["ari"]))
    print("merge-case strict coverage          :", scores["coverage"])
    print("merge-case core precision           :", scores["matched_voxel_precision"])
    print("global relation consensus accuracy  :", global_metrics["consensus_accuracy"])
    print("local relation consensus accuracy   :", local_metrics["consensus_accuracy"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "以实例编号置换不变的方式，比较pseudo A/B严格共识与clean人工标签"
        )
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=("run", "self-test"),
    )
    parser.add_argument("--data-root", type=Path, default=CFG.data_root)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            CFG.project_root
            / "net_result"
            / "DSR_PSEUDO_CONSENSUS_CLEAN_ANALYSIS"
        ),
    )
    parser.add_argument(
        "--sample-ids",
        nargs="*",
        default=None,
        help="默认自动分析 binary/pseudo_a/pseudo_b/clean 中全部同名样本",
    )
    parser.add_argument(
        "--volume-shape",
        nargs=3,
        type=int,
        default=CFG.volume_shape,
        metavar=("D", "H", "W"),
    )
    parser.add_argument(
        "--min-ab-iou",
        type=float,
        default=0.5,
        help="A/B实例区域被接受为严格匹配的最低三维IoU",
    )
    parser.add_argument(
        "--pair-samples",
        type=int,
        default=100_000,
        help="每个体随机全局点对数量；六邻域点对始终全部计算",
    )
    parser.add_argument("--seed", type=int, default=CFG.random_seed)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--case-limit",
        type=int,
        default=0,
        help="最多输出多少个逐体图，0表示全部",
    )
    parser.add_argument(
        "--skip-case-figures",
        action="store_true",
        help="只计算CSV/JSON和总览图，不输出每个体的切片图",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        run_self_test()
    else:
        run_analysis(args)


if __name__ == "__main__":
    main()

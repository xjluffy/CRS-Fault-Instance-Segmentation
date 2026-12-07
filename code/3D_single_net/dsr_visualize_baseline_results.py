"""可视化 B1/B2/BF 在 clean 验证集和测试集上的三维实例分割结果。

程序先用最佳 Student 检查点和验证集选出的 MeanShift 带宽重新导出实例预测，
再通过 Hungarian 匹配消除预测实例编号的任意性。每个样本输出三组正交切片对比；
每个 split 另外输出最好/中位/最差案例总览和三维点云对比。
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment

from dsr_baseline_b1_b2 import (
    BASELINE_OUTPUT_ROOT,
    BaselineSpec,
    default_run_name,
    get_spec,
    load_best_model,
    resolve_best_checkpoint,
    resolve_device,
)
from dsr_baseline_simple_fusion import (
    FUSION_OUTPUT_ROOT,
    FUSION_SPEC,
)
from dsr_config import CFG
from dsr_dataset import DSRVolumeDataset, build_dataloader
from dsr_metrics import InstanceMetricEvaluator
from dsr_postprocess import MeanShiftInstanceClusterer
from dsr_predict import DSRInferenceEngine
from dsr_validate import write_json_atomic


VALID_SPLITS = ("val", "test")
ORIENTATION_NAMES = ("Axis 0", "Axis 1", "Axis 2")


def get_visualization_spec(name: str) -> BaselineSpec:
    """统一解析单源基线B1/B2和简单双源融合基线BF。"""
    normalized = str(name).lower()
    if normalized == "bf":
        return FUSION_SPEC
    return get_spec(normalized)


def baseline_output_root(spec: BaselineSpec) -> Path:
    if spec.baseline_id == FUSION_SPEC.baseline_id:
        return FUSION_OUTPUT_ROOT
    return BASELINE_OUTPUT_ROOT


def read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_run_directory(
    spec: BaselineSpec,
    run_directory: Optional[Path],
    run_name: Optional[str],
) -> Path:
    if run_directory is not None:
        return Path(run_directory).resolve()
    actual_name = run_name or default_run_name(
        learning_rate=CFG.learning_rate,
        weight_decay=CFG.weight_decay,
        seed=CFG.random_seed,
    )
    return (
        baseline_output_root(spec)
        / spec.directory_name
        / actual_name
    ).resolve()


def resolve_bandwidth(
    run_directory: Path,
    spec: BaselineSpec,
    override: Optional[float],
) -> float:
    if override is not None:
        if override <= 0:
            raise ValueError("MeanShift bandwidth 必须大于0")
        return float(override)
    selection = read_json(run_directory / "bandwidth_selection.json")
    if selection.get("baseline_id") != spec.baseline_id:
        raise ValueError("bandwidth_selection.json 与当前基线不一致")
    return float(selection["selected_bandwidth"])


def load_instance_dat(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    values = np.fromfile(path, dtype=np.float32)
    expected = int(np.prod(CFG.volume_shape))
    if values.size != expected:
        raise ValueError(
            f"{path} 体素数错误：应为 {expected}，实际为 {values.size}"
        )
    volume = values.reshape(CFG.volume_shape)
    if not np.isfinite(volume).all():
        raise ValueError(f"{path} 含 NaN 或 Inf")
    rounded = np.rint(volume)
    if float(np.max(np.abs(volume - rounded))) > 1e-4:
        raise ValueError(f"{path} 含非整数实例标签")
    if np.any(rounded < 0):
        raise ValueError(f"{path} 含负实例标签")
    return rounded.astype(np.int64)


def prediction_files_complete(
    prediction_directory: Path,
    sample_ids: Sequence[str],
) -> bool:
    return all(
        (prediction_directory / f"{sample_id}.dat").is_file()
        for sample_id in sample_ids
    )


def export_predictions(
    spec: BaselineSpec,
    run_directory: Path,
    visualization_directory: Path,
    checkpoint_path: Path,
    bandwidth: float,
    splits: Sequence[str],
    device: torch.device,
    recompute: bool,
) -> Dict[str, Dict[str, Any]]:
    """用统一的最佳模型和带宽导出 val/test 预测及重新计算的指标。"""
    model, checkpoint = load_best_model(spec, checkpoint_path, device)
    engine = DSRInferenceEngine(
        model=model,
        device=device,
        clusterer=MeanShiftInstanceClusterer(
            bandwidth=bandwidth,
            random_seed=CFG.random_seed,
        ),
        checkpoint_epoch=int(checkpoint["epoch"]),
        checkpoint_path=checkpoint_path,
        use_amp=CFG.use_amp,
    )
    reports: Dict[str, Dict[str, Any]] = {}
    for split in splits:
        split_output = visualization_directory / split
        report_path = split_output / f"{split}_metrics.json"
        dataset = DSRVolumeDataset(split=split, validate_files=True)
        sample_ids = [str(record["sample_id"]) for record in dataset.records]
        predictions_ready = prediction_files_complete(
            split_output / "predictions", sample_ids
        )
        if not recompute and report_path.is_file() and predictions_ready:
            print(f"[{split}] 使用已有预测：{split_output / 'predictions'}")
            reports[split] = read_json(report_path)
            continue
        print(
            f"[{split}] 正在用最佳 {spec.baseline_id} 模型生成 "
            f"{len(dataset)} 个预测……"
        )
        dataloader = build_dataloader(
            split=split, shuffle=False, validate_files=True
        )
        reports[split] = engine.evaluate_loader(
            dataloader=dataloader,
            split_name=split,
            output_directory=split_output,
        )
    return reports


def contiguous_display_labels(labels: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    output = np.zeros_like(labels, dtype=np.int64)
    mapping: Dict[int, int] = {}
    for display_id, source_id in enumerate(
        np.unique(labels[labels > 0]).tolist(), start=1
    ):
        mapping[int(source_id)] = int(display_id)
        output[labels == int(source_id)] = int(display_id)
    return output, mapping


def align_prediction_for_display(
    prediction: np.ndarray,
    clean: np.ndarray,
    clean_valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """用全体数据 Hungarian IoU 匹配，让 GT 与预测的颜色具有可比性。"""
    if not (
        prediction.shape == clean.shape == clean_valid_mask.shape
    ):
        raise ValueError("prediction、clean 和 clean_valid_mask 形状必须相同")
    valid = clean_valid_mask.astype(bool, copy=False)
    clean_display, gt_to_display = contiguous_display_labels(clean)
    gt_ids = np.unique(clean[valid & (clean > 0)])
    pred_ids = np.unique(prediction[valid & (prediction > 0)])

    intersections = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    gt_sizes = np.array(
        [np.sum(valid & (clean == gt_id)) for gt_id in gt_ids],
        dtype=np.float64,
    )
    pred_sizes = np.array(
        [np.sum(valid & (prediction == pred_id)) for pred_id in pred_ids],
        dtype=np.float64,
    )
    for gt_index, gt_id in enumerate(gt_ids):
        gt_mask = valid & (clean == gt_id)
        for pred_index, pred_id in enumerate(pred_ids):
            intersections[gt_index, pred_index] = np.sum(
                gt_mask & (prediction == pred_id)
            )
    if intersections.size:
        unions = gt_sizes[:, None] + pred_sizes[None, :] - intersections
        iou = np.divide(
            intersections,
            unions,
            out=np.zeros_like(intersections),
            where=unions > 0,
        )
        gt_rows, pred_columns = linear_sum_assignment(-iou)
    else:
        iou = np.zeros_like(intersections)
        gt_rows = np.empty(0, dtype=np.int64)
        pred_columns = np.empty(0, dtype=np.int64)

    pred_to_display: Dict[int, int] = {}
    matches = []
    for gt_row, pred_column in zip(gt_rows.tolist(), pred_columns.tolist()):
        gt_id = int(gt_ids[gt_row])
        pred_id = int(pred_ids[pred_column])
        display_id = int(gt_to_display[gt_id])
        pred_to_display[pred_id] = display_id
        matches.append(
            {
                "ground_truth_id": gt_id,
                "prediction_id": pred_id,
                "display_id": display_id,
                "iou": float(iou[gt_row, pred_column]),
            }
        )

    next_display_id = len(gt_to_display) + 1
    for pred_id in np.unique(prediction[prediction > 0]).tolist():
        pred_id = int(pred_id)
        if pred_id not in pred_to_display:
            pred_to_display[pred_id] = next_display_id
            next_display_id += 1

    prediction_display = np.zeros_like(prediction, dtype=np.int64)
    for pred_id, display_id in pred_to_display.items():
        prediction_display[prediction == pred_id] = display_id

    return clean_display, prediction_display, {
        "ground_truth_instances": len(gt_to_display),
        "prediction_instances": len(pred_to_display),
        "hungarian_matches": matches,
        "unmatched_prediction_instances": int(
            len(pred_to_display) - len(matches)
        ),
    }


def instance_colormap(number_of_labels: int) -> ListedColormap:
    """标签0固定为黑色，其余实例使用确定性的高区分度颜色。"""
    colors: List[Tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)]
    if number_of_labels > 0:
        hsv = plt.get_cmap("hsv")
        golden = 0.6180339887498949
        for index in range(1, number_of_labels + 1):
            red, green, blue, _ = hsv((index * golden) % 1.0)
            colors.append((float(red), float(green), float(blue), 1.0))
    return ListedColormap(colors)


def build_error_volume(
    foreground: np.ndarray,
    clean_valid: np.ndarray,
    clean_display: np.ndarray,
    prediction_display: np.ndarray,
) -> np.ndarray:
    # 0=背景，1=匹配正确，2=实例归属错误，3=人工忽略前景。
    error = np.zeros_like(clean_display, dtype=np.int8)
    valid = clean_valid.astype(bool, copy=False)
    error[valid & (prediction_display == clean_display)] = 1
    error[valid & (prediction_display != clean_display)] = 2
    error[foreground.astype(bool) & ~valid] = 3
    return error


def densest_slice(mask: np.ndarray, axis: int) -> int:
    reduction_axes = tuple(index for index in range(3) if index != axis)
    counts = mask.sum(axis=reduction_axes)
    return int(np.argmax(counts))


def extract_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    # 旋转只影响显示方向，不改变不同面板之间的像素对应关系。
    return np.rot90(np.take(volume, indices=index, axis=axis))


def metric_title(sample_id: str, metrics: Dict[str, Any]) -> str:
    return (
        f"{sample_id} | ARI {float(metrics['ari']):.3f} | "
        f"AMI {float(metrics['ami']):.3f} | "
        f"H {float(metrics['homogeneity']):.3f} | "
        f"C {float(metrics['completeness']):.3f} | "
        f"HmIoU {float(metrics['hungarian_miou']):.3f}"
    )


def render_case_slices(
    sample_id: str,
    split: str,
    binary: np.ndarray,
    clean_display: np.ndarray,
    prediction_display: np.ndarray,
    error: np.ndarray,
    clean_valid: np.ndarray,
    metrics: Dict[str, Any],
    baseline_id: str,
    output_path: Path,
    dpi: int,
) -> None:
    max_label = int(max(clean_display.max(), prediction_display.max(), 1))
    label_cmap = instance_colormap(max_label)
    error_cmap = ListedColormap(["#000000", "#2ca02c", "#d62728", "#808080"])
    figure, axes = plt.subplots(3, 4, figsize=(15.5, 11.0), constrained_layout=True)
    columns = (
        "Binary foreground",
        "Clean instances",
        f"{baseline_id} prediction",
        "Error map",
    )
    for axis in range(3):
        slice_index = densest_slice(clean_valid, axis)
        panels = (
            extract_slice(binary, axis, slice_index),
            extract_slice(clean_display, axis, slice_index),
            extract_slice(prediction_display, axis, slice_index),
            extract_slice(error, axis, slice_index),
        )
        for column, panel in enumerate(panels):
            image_axis = axes[axis, column]
            if column == 0:
                image_axis.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            elif column in (1, 2):
                image_axis.imshow(
                    panel,
                    cmap=label_cmap,
                    vmin=0,
                    vmax=max_label,
                    interpolation="nearest",
                )
            else:
                image_axis.imshow(
                    panel,
                    cmap=error_cmap,
                    vmin=0,
                    vmax=3,
                    interpolation="nearest",
                )
            if axis == 0:
                image_axis.set_title(columns[column], fontsize=11)
            if column == 0:
                image_axis.set_ylabel(
                    f"{ORIENTATION_NAMES[axis]}\nslice {slice_index}", fontsize=10
                )
            image_axis.set_xticks([])
            image_axis.set_yticks([])
    figure.suptitle(f"{split.upper()} | {metric_title(sample_id, metrics)}", fontsize=13)
    figure.legend(
        handles=(
            Patch(facecolor="#2ca02c", label="Correct matched instance"),
            Patch(facecolor="#d62728", label="Wrong/unmatched instance"),
            Patch(facecolor="#808080", label="Clean-ignored foreground"),
        ),
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def representative_ids(per_volume_metrics: Sequence[Dict[str, Any]]) -> List[str]:
    ordered = sorted(per_volume_metrics, key=lambda item: float(item["ari"]))
    if not ordered:
        return []
    positions = (0, len(ordered) // 2, len(ordered) - 1)
    selected: List[str] = []
    for position in positions:
        sample_id = str(ordered[position]["sample_id"])
        if sample_id not in selected:
            selected.append(sample_id)
    return selected


def best_orientation(mask: np.ndarray) -> Tuple[int, int]:
    candidates = []
    for axis in range(3):
        index = densest_slice(mask, axis)
        candidates.append((int(np.take(mask, index, axis=axis).sum()), axis, index))
    _, axis, index = max(candidates)
    return int(axis), int(index)


def render_representative_overview(
    split: str,
    cases: Sequence[Dict[str, Any]],
    baseline_id: str,
    output_path: Path,
    dpi: int,
) -> None:
    if not cases:
        return
    figure, axes = plt.subplots(
        len(cases), 4, figsize=(15.5, 3.8 * len(cases)), squeeze=False,
        constrained_layout=True,
    )
    columns = (
        "Binary",
        "Clean",
        f"{baseline_id} prediction",
        "Error",
    )
    rank_names = ("Worst", "Median", "Best")
    for row, case in enumerate(cases):
        axis, index = best_orientation(case["clean_valid"])
        max_label = int(max(case["clean"].max(), case["prediction"].max(), 1))
        label_cmap = instance_colormap(max_label)
        panels = (
            case["binary"], case["clean"], case["prediction"], case["error"]
        )
        for column, volume in enumerate(panels):
            panel = extract_slice(volume, axis, index)
            image_axis = axes[row, column]
            if column == 0:
                image_axis.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            elif column in (1, 2):
                image_axis.imshow(panel, cmap=label_cmap, vmin=0, vmax=max_label, interpolation="nearest")
            else:
                image_axis.imshow(
                    panel,
                    cmap=ListedColormap(["#000000", "#2ca02c", "#d62728", "#808080"]),
                    vmin=0,
                    vmax=3,
                    interpolation="nearest",
                )
            if row == 0:
                image_axis.set_title(columns[column], fontsize=11)
            if column == 0:
                image_axis.set_ylabel(
                    f"{rank_names[min(row, 2)]}\n{case['sample_id']}\n"
                    f"ARI {float(case['metrics']['ari']):.3f}\n"
                    f"HmIoU {float(case['metrics']['hungarian_miou']):.3f}\n"
                    f"Axis {axis}, slice {index}",
                    fontsize=9,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=48,
                )
            image_axis.set_xticks([])
            image_axis.set_yticks([])
    figure.suptitle(
        f"{baseline_id} {split.upper()} representative cases: "
        "worst / median / best by ARI",
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def render_representative_3d(
    split: str,
    cases: Sequence[Dict[str, Any]],
    baseline_id: str,
    output_path: Path,
    max_points: int,
    dpi: int,
) -> None:
    if not cases:
        return
    figure = plt.figure(figsize=(13.0, 5.0 * len(cases)), constrained_layout=True)
    for row, case in enumerate(cases):
        coordinates = np.argwhere(case["clean_valid"])
        if len(coordinates) > max_points:
            # 等间隔确定性抽样让 GT/预测使用完全相同的空间点。
            indices = np.linspace(0, len(coordinates) - 1, max_points, dtype=np.int64)
            coordinates = coordinates[indices]
        clean_values = case["clean"][tuple(coordinates.T)]
        pred_values = case["prediction"][tuple(coordinates.T)]
        max_label = int(max(case["clean"].max(), case["prediction"].max(), 1))
        cmap = instance_colormap(max_label)
        for column, (values, title) in enumerate(
            (
                (clean_values, "Clean 3D"),
                (pred_values, f"{baseline_id} prediction 3D"),
            )
        ):
            axis = figure.add_subplot(len(cases), 2, row * 2 + column + 1, projection="3d")
            axis.scatter(
                coordinates[:, 2],
                coordinates[:, 1],
                coordinates[:, 0],
                c=cmap(values / max_label),
                s=1.0,
                linewidths=0,
                alpha=0.85,
                depthshade=False,
            )
            axis.set_title(
                f"{case['sample_id']} | {title} | ARI {float(case['metrics']['ari']):.3f}",
                fontsize=10,
            )
            axis.set_xlabel("X")
            axis.set_ylabel("Y")
            axis.set_zlabel("Z")
            axis.set_box_aspect((1, 1, 1))
            axis.view_init(elev=22, azim=-58)
            axis.set_xlim(0, CFG.volume_shape[2] - 1)
            axis.set_ylim(0, CFG.volume_shape[1] - 1)
            axis.set_zlim(CFG.volume_shape[0] - 1, 0)
    figure.suptitle(
        f"{baseline_id} {split.upper()} representative 3D "
        "instance segmentation",
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def dataset_items_by_id(dataset: DSRVolumeDataset) -> Dict[str, int]:
    return {
        str(record["sample_id"]): index
        for index, record in enumerate(dataset.records)
    }


def render_split(
    split: str,
    report: Dict[str, Any],
    visualization_directory: Path,
    baseline_id: str,
    dpi: int,
    max_3d_points: int,
) -> Dict[str, Any]:
    dataset = DSRVolumeDataset(split=split, validate_files=True)
    item_indices = dataset_items_by_id(dataset)
    metrics_by_id = {
        str(record["sample_id"]): record
        for record in report["per_volume_metrics"]
    }
    split_directory = visualization_directory / split
    prediction_directory = split_directory / "predictions"
    case_directory = split_directory / "figures" / "cases"
    alignment_directory = split_directory / "alignment"
    alignment_directory.mkdir(parents=True, exist_ok=True)

    representative_set = set(representative_ids(report["per_volume_metrics"]))
    representative_cases: List[Dict[str, Any]] = []
    case_records: List[Dict[str, Any]] = []
    for number, sample_id in enumerate(item_indices, start=1):
        item = dataset[item_indices[sample_id]]
        binary = item["binary"][0].numpy().astype(np.uint8)
        foreground = item["foreground_mask"].numpy().astype(bool)
        clean = item["clean"].numpy().astype(np.int64)
        clean_valid = item["clean_valid_mask"].numpy().astype(bool)
        prediction = load_instance_dat(prediction_directory / f"{sample_id}.dat")
        clean_display, prediction_display, alignment = align_prediction_for_display(
            prediction=prediction,
            clean=clean,
            clean_valid_mask=clean_valid,
        )
        error = build_error_volume(
            foreground=foreground,
            clean_valid=clean_valid,
            clean_display=clean_display,
            prediction_display=prediction_display,
        )
        metrics = metrics_by_id[sample_id]
        figure_path = case_directory / f"{sample_id}_orthogonal_slices.png"
        render_case_slices(
            sample_id=sample_id,
            split=split,
            binary=binary,
            clean_display=clean_display,
            prediction_display=prediction_display,
            error=error,
            clean_valid=clean_valid,
            metrics=metrics,
            baseline_id=baseline_id,
            output_path=figure_path,
            dpi=dpi,
        )
        alignment_path = alignment_directory / f"{sample_id}_mapping.json"
        write_json_atomic(
            alignment_path,
            {
                "sample_id": sample_id,
                "split": split,
                "note": "display-only Hungarian mapping; evaluation remains permutation-invariant",
                **alignment,
            },
        )
        case_records.append(
            {
                "sample_id": sample_id,
                "ari": float(metrics["ari"]),
                "figure": str(figure_path),
                "prediction": str(prediction_directory / f"{sample_id}.dat"),
                "alignment": str(alignment_path),
            }
        )
        if sample_id in representative_set:
            representative_cases.append(
                {
                    "sample_id": sample_id,
                    "binary": binary,
                    "clean": clean_display,
                    "prediction": prediction_display,
                    "error": error,
                    "clean_valid": clean_valid,
                    "metrics": metrics,
                }
            )
        print(f"[{split}] rendered {number}/{len(dataset)}: {sample_id}")

    order = {sample_id: index for index, sample_id in enumerate(representative_ids(report["per_volume_metrics"]))}
    representative_cases.sort(key=lambda case: order[case["sample_id"]])
    overview_path = split_directory / "figures" / f"{split}_representative_overview.png"
    point_cloud_path = split_directory / "figures" / f"{split}_representative_3d.png"
    render_representative_overview(
        split,
        representative_cases,
        baseline_id,
        overview_path,
        dpi,
    )
    render_representative_3d(
        split,
        representative_cases,
        baseline_id,
        point_cloud_path,
        max_3d_points,
        dpi,
    )
    return {
        "split": split,
        "macro_metrics": report["macro_metrics"],
        "representative_ids_worst_median_best": [
            case["sample_id"] for case in representative_cases
        ],
        "representative_overview": str(overview_path),
        "representative_3d": str(point_cloud_path),
        "cases": case_records,
    }


def validate_splits(values: Iterable[str]) -> Tuple[str, ...]:
    splits = tuple(dict.fromkeys(str(value).lower() for value in values))
    invalid = [split for split in splits if split not in VALID_SPLITS]
    if invalid:
        raise ValueError(f"split 只允许 val/test，收到 {invalid}")
    if not splits:
        raise ValueError("至少指定一个 split")
    return splits


def run_self_test() -> None:
    shape = (8, 8, 8)
    clean = np.zeros(shape, dtype=np.int64)
    prediction = np.zeros(shape, dtype=np.int64)
    foreground = np.zeros(shape, dtype=bool)
    clean[1:4, 1:7, 1:7] = 3
    clean[4:7, 1:7, 1:7] = 9
    prediction[1:4, 1:7, 1:7] = 101
    prediction[4:7, 1:7, 1:7] = 5
    foreground[1:7, 1:7, 1:7] = True
    clean_display, prediction_display, alignment = align_prediction_for_display(
        prediction, clean, foreground
    )
    if not np.array_equal(clean_display, prediction_display):
        raise AssertionError("Hungarian 显示对齐没有消除实例编号置换")
    error = build_error_volume(
        foreground, foreground, clean_display, prediction_display
    )
    if not np.all(error[foreground] == 1):
        raise AssertionError("完美分割的错误图应全部为 correct")
    metrics = InstanceMetricEvaluator().evaluate(
        prediction=prediction,
        ground_truth=clean,
        foreground_mask=foreground,
    )
    with tempfile.TemporaryDirectory(prefix="dsr_visualize_baseline_test_") as directory:
        path = Path(directory) / "case.png"
        render_case_slices(
            sample_id="synthetic",
            split="val",
            binary=foreground.astype(np.uint8),
            clean_display=clean_display,
            prediction_display=prediction_display,
            error=error,
            clean_valid=foreground,
            metrics=metrics,
            baseline_id="BF",
            output_path=path,
            dpi=80,
        )
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError("切片可视化文件没有正确生成")
    if get_visualization_spec("bf") != FUSION_SPEC:
        raise AssertionError("BF实验规格解析错误")
    expected_bf_directory = (
        FUSION_OUTPUT_ROOT
        / FUSION_SPEC.directory_name
        / "self_test_run"
    ).resolve()
    actual_bf_directory = resolve_run_directory(
        spec=FUSION_SPEC,
        run_directory=None,
        run_name="self_test_run",
    )
    if actual_bf_directory != expected_bf_directory:
        raise AssertionError("BF默认实验目录解析错误")
    print("B1/B2/BF result visualization self-test passed.")
    print(f"Hungarian matches : {len(alignment['hungarian_matches'])}")
    print(f"perfect ARI       : {metrics['ari']}")
    print("orthogonal figure : passed")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="可视化 B1/B2/BF 验证集和测试集三维实例分割效果"
    )
    parser.add_argument("action", choices=("self-test", "generate", "render"))
    parser.add_argument(
        "--baseline",
        choices=("b1", "b2", "bf"),
        default="b1",
    )
    parser.add_argument("--run-name")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--visualization-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--bandwidth", type=float)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--recompute-predictions", action="store_true")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--max-3d-points", type=int, default=30000)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    if args.action == "self-test":
        run_self_test()
        return
    if args.dpi < 72:
        raise ValueError("dpi 不应低于72")
    if args.max_3d_points <= 0:
        raise ValueError("max-3d-points 必须大于0")
    CFG.validate()
    splits = validate_splits(args.splits)
    spec = get_visualization_spec(args.baseline)
    run_directory = resolve_run_directory(spec, args.run_dir, args.run_name)
    if not run_directory.is_dir():
        raise FileNotFoundError(f"没有找到实验目录：{run_directory}")
    visualization_directory = (
        Path(args.visualization_dir).resolve()
        if args.visualization_dir is not None
        else run_directory / "visualization"
    )
    checkpoint_path = resolve_best_checkpoint(run_directory, args.checkpoint)
    bandwidth = resolve_bandwidth(run_directory, spec, args.bandwidth)
    print(f"experiment       : {spec.baseline_id}")
    print(f"run directory    : {run_directory}")
    print(f"checkpoint       : {checkpoint_path}")
    print(f"bandwidth        : {bandwidth}")
    print(f"splits           : {', '.join(splits)}")
    print(f"visualization    : {visualization_directory}")

    if args.action == "generate":
        device = resolve_device(args.device)
        print(f"device           : {device}")
        reports = export_predictions(
            spec=spec,
            run_directory=run_directory,
            visualization_directory=visualization_directory,
            checkpoint_path=checkpoint_path,
            bandwidth=bandwidth,
            splits=splits,
            device=device,
            recompute=args.recompute_predictions,
        )
    else:
        reports = {}
        for split in splits:
            report_path = visualization_directory / split / f"{split}_metrics.json"
            reports[split] = read_json(report_path)
            dataset = DSRVolumeDataset(split=split, validate_files=True)
            ids = [str(record["sample_id"]) for record in dataset.records]
            if not prediction_files_complete(
                visualization_directory / split / "predictions", ids
            ):
                raise FileNotFoundError(
                    f"{split} 预测不完整，请先运行 generate"
                )

    summaries = {}
    for split in splits:
        summaries[split] = render_split(
            split=split,
            report=reports[split],
            visualization_directory=visualization_directory,
            baseline_id=spec.baseline_id,
            dpi=args.dpi,
            max_3d_points=args.max_3d_points,
        )
    write_json_atomic(
        visualization_directory / "visualization_index.json",
        {
            "baseline_id": spec.baseline_id,
            "run_directory": str(run_directory),
            "checkpoint": str(checkpoint_path),
            "mean_shift_bandwidth": bandwidth,
            "display_alignment": "full-volume Hungarian IoU; visualization only",
            "error_map": {
                "green": "correct matched instance",
                "red": "wrong or unmatched instance",
                "gray": "clean-ignored binary foreground",
                "black": "background",
            },
            "splits": summaries,
        },
    )
    print(f"可视化完成：{visualization_directory}")


if __name__ == "__main__":
    main()

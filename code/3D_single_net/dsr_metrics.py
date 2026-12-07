import argparse
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from scipy.optimize import linear_sum_assignment

from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
)


METRIC_KEYS = (
    "ari",
    "ami",
    "homogeneity",
    "completeness",
    "hungarian_miou",
)


def to_numpy(
    value: Any,
) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def validate_integer_labels(
    labels: np.ndarray,
    name: str,
) -> np.ndarray:
    """检查实例标签是否为非负整数。"""
    if not np.isfinite(labels).all():
        raise ValueError(
            f"{name} 包含 NaN 或 Inf"
        )

    rounded = np.rint(labels)

    maximum_error = float(
        np.max(np.abs(labels - rounded))
    )

    if maximum_error > 1e-4:
        raise ValueError(
            f"{name} 包含非整数标签，"
            f"最大取整误差为 {maximum_error}"
        )

    if np.any(rounded < 0):
        raise ValueError(
            f"{name} 包含负实例编号"
        )

    return rounded.astype(
        np.int64,
        copy=False,
    )


class InstanceMetricEvaluator:
    """
    单个三维体的实例分割评价。

    正式报告五项指标：
        ARI、AMI、Homogeneity、Completeness、Hungarian mIoU。

    ARI、AMI、Homogeneity 和 Completeness 在评价有效前景上
    直接比较实例分区；prediction=0 作为“未分配”类别参与计算。
    Hungarian mIoU 只匹配编号大于0的预测实例。
    """

    @staticmethod
    def _contingency_and_iou(
        ground_truth: np.ndarray,
        prediction: np.ndarray,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """
        输入已经是前景位置上的一维标签。

        返回：
            gt_ids
            pred_ids
            intersection_matrix
            gt_sizes
            iou_matrix
        """
        gt_ids = np.unique(
            ground_truth[
                ground_truth > 0
            ]
        )

        pred_ids = np.unique(
            prediction[
                prediction > 0
            ]
        )

        number_of_gt = len(gt_ids)
        number_of_pred = len(pred_ids)

        gt_sizes = np.array(
            [
                np.sum(
                    ground_truth == gt_id
                )
                for gt_id in gt_ids
            ],
            dtype=np.float64,
        )

        pred_sizes = np.array(
            [
                np.sum(
                    prediction == pred_id
                )
                for pred_id in pred_ids
            ],
            dtype=np.float64,
        )

        intersections = np.zeros(
            (
                number_of_gt,
                number_of_pred,
            ),
            dtype=np.float64,
        )

        if (
            number_of_gt > 0
            and number_of_pred > 0
        ):
            predicted_mask = (
                prediction > 0
            )

            gt_positions = np.searchsorted(
                gt_ids,
                ground_truth[predicted_mask],
            )

            pred_positions = np.searchsorted(
                pred_ids,
                prediction[predicted_mask],
            )

            np.add.at(
                intersections,
                (
                    gt_positions,
                    pred_positions,
                ),
                1,
            )

        if number_of_pred > 0:
            unions = (
                gt_sizes[:, None]
                + pred_sizes[None, :]
                - intersections
            )

            iou_matrix = np.divide(
                intersections,
                unions,
                out=np.zeros_like(
                    intersections
                ),
                where=unions > 0,
            )
        else:
            iou_matrix = np.zeros(
                (
                    number_of_gt,
                    0,
                ),
                dtype=np.float64,
            )

        return (
            gt_ids,
            pred_ids,
            intersections,
            gt_sizes,
            iou_matrix,
        )

    @staticmethod
    def _hungarian_matching(
        iou_matrix: np.ndarray,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
    ]:
        if (
            iou_matrix.shape[0] == 0
            or iou_matrix.shape[1] == 0
        ):
            return (
                np.empty(
                    0,
                    dtype=np.int64,
                ),
                np.empty(
                    0,
                    dtype=np.int64,
                ),
            )

        # 最小化 -IoU 等价于最大化 IoU。
        gt_rows, pred_columns = (
            linear_sum_assignment(
                -iou_matrix
            )
        )

        return (
            gt_rows.astype(np.int64),
            pred_columns.astype(np.int64),
        )

    def evaluate(
        self,
        prediction: Any,
        ground_truth: Any,
        foreground_mask: Any,
    ) -> Dict[str, float]:
        prediction_volume = validate_integer_labels(
            to_numpy(prediction),
            "prediction",
        )

        ground_truth_volume = validate_integer_labels(
            to_numpy(ground_truth),
            "ground_truth",
        )

        foreground_mask = (
            to_numpy(foreground_mask)
            .astype(bool, copy=False)
        )

        if not (
            prediction_volume.shape
            == ground_truth_volume.shape
            == foreground_mask.shape
        ):
            raise ValueError(
                "prediction、ground_truth、foreground_mask "
                "形状必须一致"
            )

        foreground_count = int(
            foreground_mask.sum()
        )

        if foreground_count == 0:
            raise ValueError(
                "当前样本没有前景点，无法评价实例分割"
            )

        # 调用者传入的是评价有效掩码：通常为
        # binary前景 & (clean>0)。少量人工决定忽略的clean=0点
        # 不应进入该掩码；但掩码内部仍必须全部有实例编号。
        missing_clean = (
            foreground_mask
            & (
                ground_truth_volume == 0
            )
        )

        if np.any(missing_clean):
            raise ValueError(
                "clean 标签在评价有效掩码中存在 0，"
                f"未标注体素数为 {int(missing_clean.sum())}"
            )

        gt_foreground = ground_truth_volume[
            foreground_mask
        ]

        pred_foreground = prediction_volume[
            foreground_mask
        ]

        # pred=0 作为“未分配”类别参与四个聚类指标，
        # 不会被静默删除。
        ari = adjusted_rand_score(
            gt_foreground,
            pred_foreground,
        )

        ami = adjusted_mutual_info_score(
            gt_foreground,
            pred_foreground,
            average_method="arithmetic",
        )

        homogeneity = homogeneity_score(
            gt_foreground,
            pred_foreground,
        )

        completeness = completeness_score(
            gt_foreground,
            pred_foreground,
        )

        (
            gt_ids,
            pred_ids,
            _,
            _,
            iou_matrix,
        ) = self._contingency_and_iou(
            ground_truth=gt_foreground,
            prediction=pred_foreground,
        )

        (
            matched_gt_rows,
            matched_pred_columns,
        ) = self._hungarian_matching(
            iou_matrix
        )

        matched_iou_sum = float(
            iou_matrix[
                matched_gt_rows,
                matched_pred_columns,
            ].sum()
        )

        number_of_gt = len(gt_ids)
        number_of_pred = len(pred_ids)

        # 同时惩罚未匹配真实实例和多余预测实例。
        hungarian_denominator = max(
            number_of_gt,
            number_of_pred,
            1,
        )

        hungarian_miou = (
            matched_iou_sum
            / hungarian_denominator
        )

        return {
            "ari": float(ari),
            "ami": float(ami),
            "homogeneity": float(
                homogeneity
            ),
            "completeness": float(
                completeness
            ),
            "hungarian_miou": float(
                hungarian_miou
            ),
        }


def macro_average_metrics(
    volume_metrics: Sequence[
        Dict[str, float]
    ],
) -> Dict[str, float]:
    """
    先逐体计算指标，再对样本取宏平均。

    每个体权重相等；若某个指标出现非有限值，宏平均时忽略。
    """
    if len(volume_metrics) == 0:
        raise ValueError(
            "volume_metrics 不能为空"
        )

    result: Dict[str, float] = {
        "number_of_volumes": float(
            len(volume_metrics)
        )
    }

    for metric_name in METRIC_KEYS:
        values = np.asarray(
            [
                metrics[metric_name]
                for metrics in volume_metrics
            ],
            dtype=np.float64,
        )

        valid_values = values[
            np.isfinite(values)
        ]

        if valid_values.size == 0:
            result[metric_name] = float("nan")
            result[
                f"{metric_name}_std"
            ] = float("nan")
            result[
                f"{metric_name}_valid_volumes"
            ] = 0.0
        else:
            result[metric_name] = float(
                valid_values.mean()
            )

            result[
                f"{metric_name}_std"
            ] = float(
                valid_values.std(ddof=0)
            )

            result[
                f"{metric_name}_valid_volumes"
            ] = float(
                valid_values.size
            )

    return result


def validation_result_is_better(
    candidate: Dict[str, float],
    best: Optional[
        Dict[str, float]
    ],
    candidate_epoch: int,
    best_epoch: Optional[int],
    ari_tolerance: float = 1e-4,
) -> bool:
    """
    固定的验证集模型选择规则：

        1. 宏平均 ARI 更高；
        2. ARI 接近时，Hungarian mIoU 更高；
        3. AMI 更高；
        4. Homogeneity 更高；
        5. Completeness 更高；
        6. 仍相同时选择更早 epoch。
    """
    if best is None:
        return True

    candidate_ari = candidate["ari"]
    best_ari = best["ari"]

    if candidate_ari > best_ari + ari_tolerance:
        return True

    if candidate_ari < best_ari - ari_tolerance:
        return False

    comparisons = (
        (
            "hungarian_miou",
            True,
        ),
        (
            "ami",
            True,
        ),
        (
            "homogeneity",
            True,
        ),
        (
            "completeness",
            True,
        ),
    )

    for metric_name, higher_is_better in comparisons:
        candidate_value = candidate.get(
            metric_name,
            float("nan"),
        )

        # 兼容旧检查点：旧版 best_metrics 没有
        # Homogeneity 和 Completeness。
        best_value = best.get(
            metric_name,
            float("nan"),
        )

        candidate_is_finite = math.isfinite(
            candidate_value
        )
        best_is_finite = math.isfinite(
            best_value
        )

        if candidate_is_finite and not best_is_finite:
            return True

        if best_is_finite and not candidate_is_finite:
            return False

        if (
            not candidate_is_finite
            and not best_is_finite
        ):
            continue

        if math.isclose(
            candidate_value,
            best_value,
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            continue

        if higher_is_better:
            return candidate_value > best_value

        return candidate_value < best_value

    if best_epoch is None:
        return True

    return candidate_epoch < best_epoch


def run_self_test() -> None:
    shape = (12, 12, 12)

    ground_truth = np.zeros(
        shape,
        dtype=np.int64,
    )

    # 两个相邻的大实例和一个较小实例。
    ground_truth[2:6, 2:6, 2:6] = 1
    ground_truth[6:10, 2:6, 2:6] = 2
    ground_truth[2:4, 8:10, 8:10] = 3

    foreground = ground_truth > 0

    evaluator = InstanceMetricEvaluator()

    # ----------------------------------------------
    # 完美但编号完全不同
    # ----------------------------------------------
    perfect_prediction = np.zeros_like(
        ground_truth
    )

    perfect_prediction[
        ground_truth == 1
    ] = 20

    perfect_prediction[
        ground_truth == 2
    ] = 7

    perfect_prediction[
        ground_truth == 3
    ] = 99

    perfect_metrics = evaluator.evaluate(
        prediction=perfect_prediction,
        ground_truth=ground_truth,
        foreground_mask=foreground,
    )

    if tuple(perfect_metrics) != METRIC_KEYS:
        raise AssertionError(
            "单体评价输出没有严格限定为五项正式指标"
        )

    for key in METRIC_KEYS:
        if not math.isclose(
            perfect_metrics[key],
            1.0,
            abs_tol=1e-8,
        ):
            raise AssertionError(
                f"完美预测的 {key} 不等于1："
                f"{perfect_metrics[key]}"
            )

    # 背景预测不应影响任何前景指标。
    background_changed = (
        perfect_prediction.copy()
    )

    background_changed[
        ~foreground
    ] = 12345

    background_metrics = evaluator.evaluate(
        prediction=background_changed,
        ground_truth=ground_truth,
        foreground_mask=foreground,
    )

    for key in METRIC_KEYS:
        left = perfect_metrics[key]
        right = background_metrics[key]

        if math.isnan(left) and math.isnan(right):
            continue

        if not math.isclose(
            left,
            right,
            abs_tol=1e-8,
        ):
            raise AssertionError(
                f"背景改变影响了前景指标 {key}"
            )

    # ----------------------------------------------
    # 过分割：同一真实实例被拆开。纯度仍可保持很高，
    # 但 Completeness 和 Hungarian mIoU 必须下降。
    # ----------------------------------------------
    split_prediction = (
        perfect_prediction.copy()
    )

    split_prediction[
        2:4,
        2:6,
        2:6,
    ] = 30

    split_prediction[
        4:6,
        2:6,
        2:6,
    ] = 31

    split_metrics = evaluator.evaluate(
        prediction=split_prediction,
        ground_truth=ground_truth,
        foreground_mask=foreground,
    )

    if not (
        split_metrics["completeness"]
        < perfect_metrics["completeness"]
    ):
        raise AssertionError(
            "分裂预测没有降低 Completeness"
        )

    if not (
        split_metrics["hungarian_miou"]
        < perfect_metrics["hungarian_miou"]
    ):
        raise AssertionError(
            "分裂预测没有降低 Hungarian mIoU"
        )

    # ----------------------------------------------
    # 欠分割：不同真实实例被合并。完整性仍可保持很高，
    # 但 Homogeneity 和 Hungarian mIoU 必须下降。
    # ----------------------------------------------
    merged_prediction = np.zeros_like(
        ground_truth
    )

    merged_prediction[
        (ground_truth == 1)
        | (ground_truth == 2)
    ] = 50

    merged_prediction[
        ground_truth == 3
    ] = 80

    merged_metrics = evaluator.evaluate(
        prediction=merged_prediction,
        ground_truth=ground_truth,
        foreground_mask=foreground,
    )

    if not (
        merged_metrics["homogeneity"]
        < perfect_metrics["homogeneity"]
    ):
        raise AssertionError(
            "合并预测没有降低 Homogeneity"
        )

    if not (
        merged_metrics["hungarian_miou"]
        < perfect_metrics["hungarian_miou"]
    ):
        raise AssertionError(
            "合并预测没有降低 Hungarian mIoU"
        )

    macro_metrics = macro_average_metrics(
        [
            perfect_metrics,
            split_metrics,
            merged_metrics,
        ]
    )

    if not (
        merged_metrics["ari"]
        < macro_metrics["ari"]
        < perfect_metrics["ari"]
    ):
        raise AssertionError(
            "宏平均 ARI 不在合理范围内"
        )

    if not validation_result_is_better(
        candidate=perfect_metrics,
        best=merged_metrics,
        candidate_epoch=20,
        best_epoch=10,
    ):
        raise AssertionError(
            "模型选择规则没有选择完美预测"
        )

    print("InstanceMetricEvaluator self-test passed.")
    print(
        "ARI                     :",
        perfect_metrics["ari"],
    )
    print(
        "AMI                     :",
        perfect_metrics["ami"],
    )
    print(
        "Homogeneity             :",
        perfect_metrics["homogeneity"],
    )
    print(
        "Completeness            :",
        perfect_metrics["completeness"],
    )
    print(
        "Hungarian mIoU          :",
        perfect_metrics["hungarian_miou"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DSR-FIS 实例评价指标自检"
    )

    parser.add_argument(
        "action",
        choices=("self-test",),
    )

    args = parser.parse_args()

    if args.action == "self-test":
        run_self_test()


if __name__ == "__main__":
    main()

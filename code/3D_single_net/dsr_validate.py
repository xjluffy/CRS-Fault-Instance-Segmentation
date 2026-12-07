import argparse
import json
import math
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from dsr_config import CFG
from dsr_metrics import (
    InstanceMetricEvaluator,
    METRIC_KEYS,
    macro_average_metrics,
    validation_result_is_better,
)
from dsr_postprocess import (
    MeanShiftInstanceClusterer,
)


def make_json_safe(
    value: Any,
) -> Any:
    """将 NaN、Tensor、Path 等转换成合法 JSON 值。"""
    if torch.is_tensor(value):
        if value.numel() == 1:
            return make_json_safe(
                value.detach().cpu().item()
            )

        return make_json_safe(
            value.detach().cpu().tolist()
        )

    if isinstance(value, np.ndarray):
        return make_json_safe(
            value.tolist()
        )

    if isinstance(
        value,
        (
            np.floating,
            np.integer,
        ),
    ):
        return make_json_safe(
            value.item()
        )

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float):
        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(
        value,
        (
            list,
            tuple,
        ),
    ):
        return [
            make_json_safe(item)
            for item in value
        ]

    return value


def write_json_atomic(
    path: Path,
    content: Dict[str, Any],
) -> None:
    """先写临时文件，再替换目标文件。"""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            make_json_safe(content),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


@dataclass
class ValidationResult:
    epoch: int
    model_role: str
    macro_metrics: Dict[str, float]
    per_volume_metrics: List[
        Dict[str, Any]
    ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "model_role": self.model_role,
            "macro_metrics": (
                self.macro_metrics
            ),
            "per_volume_metrics": (
                self.per_volume_metrics
            ),
        }


class ValidationRunner:
    """
    在 clean validation/test 数据上执行完整推理与评价。
    """

    def __init__(
        self,
        device: torch.device,
        clusterer: Optional[
            MeanShiftInstanceClusterer
        ] = None,
        evaluator: Optional[
            InstanceMetricEvaluator
        ] = None,
        use_amp: bool = CFG.use_amp,
        output_directory: Optional[
            Path
        ] = None,
    ):
        self.device = torch.device(device)
        self.use_amp = bool(use_amp)

        self.clusterer = (
            clusterer
            if clusterer is not None
            else MeanShiftInstanceClusterer()
        )

        self.evaluator = (
            evaluator
            if evaluator is not None
            else InstanceMetricEvaluator()
        )

        self.output_directory = (
            None
            if output_directory is None
            else Path(output_directory)
        )

    @staticmethod
    def should_validate(
        epoch: int,
    ) -> bool:
        return (
            epoch
            % CFG.validation_interval
            == 0
        )

    @staticmethod
    def _normalise_sample_ids(
        sample_ids: Any,
        batch_size: int,
    ) -> List[str]:
        if isinstance(sample_ids, str):
            result = [sample_ids]
        else:
            result = [
                str(sample_id)
                for sample_id in sample_ids
            ]

        if len(result) != batch_size:
            raise ValueError(
                "sample_id 数量与 batch size 不一致"
            )

        return result

    def _autocast_context(self):
        if (
            self.use_amp
            and self.device.type == "cuda"
        ):
            return torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True,
            )

        return nullcontext()

    @torch.inference_mode()
    def run(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        epoch: int,
        model_role: str,
        split_name: str = "val",
    ) -> ValidationResult:
        """
        model_role 示例：

            student
            ema_teacher

        预热阶段可用 student 做诊断，但只有 ema_teacher
        有资格成为最终最佳模型。
        """
        original_training_state = (
            model.training
        )

        model.eval()

        per_volume_metrics: List[
            Dict[str, Any]
        ] = []

        try:
            for batch in dataloader:
                required_keys = (
                    "sample_id",
                    "binary",
                    "foreground_mask",
                    "clean",
                    "clean_valid_mask",
                )

                missing_keys = [
                    key
                    for key in required_keys
                    if key not in batch
                ]

                if missing_keys:
                    raise KeyError(
                        "验证 batch 缺少字段："
                        f"{missing_keys}"
                    )

                binary = batch["binary"].to(
                    self.device,
                    dtype=torch.float32,
                    non_blocking=True,
                )

                foreground_mask = (
                    batch["foreground_mask"]
                    .detach()
                    .cpu()
                    .bool()
                )

                clean = (
                    batch["clean"]
                    .detach()
                    .cpu()
                    .long()
                )

                # 少量人工决定忽略的前景点保持 clean=0。
                # 聚类仍使用完整 binary 前景，指标只在 clean>0 的
                # 人工有效区域上计算，避免把0误当成一个实例类别。
                clean_valid_mask = (
                    batch["clean_valid_mask"]
                    .detach()
                    .cpu()
                    .bool()
                )

                if torch.any(clean_valid_mask & (~foreground_mask)):
                    raise ValueError(
                        "clean_valid_mask 不能超出 binary 前景"
                    )

                sample_ids = (
                    self._normalise_sample_ids(
                        batch["sample_id"],
                        binary.shape[0],
                    )
                )

                with self._autocast_context():
                    embedding = model(binary)

                embedding = (
                    embedding
                    .detach()
                    .float()
                    .cpu()
                )

                # 验证时固定 seed_epoch=0，使不同 epoch 的模型
                # 使用相同的 MeanShift 抽样点，降低评价噪声。
                (
                    predicted_instances,
                    cluster_results,
                ) = self.clusterer.cluster_batch(
                    embeddings=embedding,
                    foreground_masks=(
                        foreground_mask
                    ),
                    sample_ids=sample_ids,
                    seed_epoch=0,
                )

                for batch_index, sample_id in enumerate(
                    sample_ids
                ):
                    metrics = (
                        self.evaluator.evaluate(
                            prediction=(
                                predicted_instances[
                                    batch_index
                                ]
                            ),
                            ground_truth=(
                                clean[
                                    batch_index
                                ]
                            ),
                            foreground_mask=(
                                clean_valid_mask[
                                    batch_index
                                ]
                            ),
                        )
                    )

                    cluster_result = (
                        cluster_results[
                            batch_index
                        ]
                    )

                    record: Dict[str, Any] = {
                        "sample_id": sample_id,
                        "split": split_name,
                        "epoch": epoch,
                        "evaluated_clean_voxels": int(
                            clean_valid_mask[batch_index].sum().item()
                        ),
                        "ignored_clean_foreground_voxels": int(
                            (
                                foreground_mask[batch_index]
                                & (~clean_valid_mask[batch_index])
                            ).sum().item()
                        ),
                        "model_role": (
                            model_role
                        ),
                        "mean_shift_clusters": (
                            cluster_result
                            .number_of_clusters
                        ),
                        "mean_shift_foreground_points": (
                            cluster_result
                            .number_of_foreground_points
                        ),
                        "mean_shift_subsampled": (
                            cluster_result
                            .was_subsampled
                        ),
                        **metrics,
                    }

                    per_volume_metrics.append(
                        record
                    )
        finally:
            model.train(
                original_training_state
            )

        if len(per_volume_metrics) == 0:
            raise RuntimeError(
                "验证集为空，没有得到任何指标"
            )

        macro_metrics = macro_average_metrics(
            per_volume_metrics
        )

        result = ValidationResult(
            epoch=epoch,
            model_role=model_role,
            macro_metrics=macro_metrics,
            per_volume_metrics=(
                per_volume_metrics
            ),
        )

        if self.output_directory is not None:
            output_path = (
                self.output_directory
                / (
                    f"{split_name}_"
                    f"epoch_{epoch:04d}_"
                    f"{model_role}.json"
                )
            )

            write_json_atomic(
                output_path,
                result.to_dict(),
            )

        return result


class BestEMACheckpointTracker:
    """
    按固定规则选择验证集上最好的 EMA Teacher。
    """

    def __init__(
        self,
        output_directory: Path,
    ):
        self.output_directory = Path(
            output_directory
        )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.best_checkpoint_path = (
            self.output_directory
            / "best_ema_teacher.pth"
        )

        self.best_metrics_path = (
            self.output_directory
            / "best_validation.json"
        )

        self.best_epoch: Optional[int] = None

        self.best_metrics: Optional[
            Dict[str, float]
        ] = None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best_epoch": self.best_epoch,
            "best_metrics": self.best_metrics,
        }

    def load_state_dict(
        self,
        state: Dict[str, Any],
    ) -> None:
        best_epoch = state.get("best_epoch")

        best_metrics = state.get(
            "best_metrics"
        )

        # 指标体系升级后，旧检查点没有 Homogeneity 或
        # Completeness，不能继续与新五项指标直接竞争。
        if (
            best_metrics is not None
            and not all(
                metric_name in best_metrics
                for metric_name in METRIC_KEYS
            )
        ):
            best_epoch = None
            best_metrics = None

        self.best_epoch = (
            None
            if best_epoch is None
            else int(best_epoch)
        )

        self.best_metrics = best_metrics

    def consider(
        self,
        epoch: int,
        model: nn.Module,
        validation_result: ValidationResult,
    ) -> bool:
        """
        只有预热结束后的 EMA Teacher 才能保存为最佳模型。

        返回：
            True  当前模型成为新的最佳模型
            False 当前模型没有改善
        """
        if (
            validation_result.model_role
            != "ema_teacher"
        ):
            return False

        if epoch <= CFG.warmup_epochs:
            return False

        candidate_metrics = (
            validation_result.macro_metrics
        )

        is_better = (
            validation_result_is_better(
                candidate=candidate_metrics,
                best=self.best_metrics,
                candidate_epoch=epoch,
                best_epoch=self.best_epoch,
            )
        )

        if not is_better:
            return False

        model_state_cpu = {
            name: tensor.detach().cpu()
            for name, tensor
            in model.state_dict().items()
        }

        checkpoint = {
            "epoch": epoch,
            "run_name": (
                self.output_directory
                .parent.name
            ),
            "model_role": "ema_teacher",
            "model_state_dict": (
                model_state_cpu
            ),
            "validation_metrics": (
                candidate_metrics
            ),
            "embedding_dim": (
                CFG.embedding_dim
            ),
            "mean_shift_bandwidth": (
                CFG.mean_shift_bandwidth
            ),
            "mean_shift_training_policy": (
                CFG.mean_shift_training_policy
            ),
            "volume_shape": (
                CFG.volume_shape
            ),
        }

        temporary_checkpoint = (
            self.best_checkpoint_path
            .with_suffix(".pth.tmp")
        )

        torch.save(
            checkpoint,
            temporary_checkpoint,
        )

        temporary_checkpoint.replace(
            self.best_checkpoint_path
        )

        self.best_epoch = int(epoch)

        self.best_metrics = dict(
            candidate_metrics
        )

        write_json_atomic(
            self.best_metrics_path,
            {
                "run_name": (
                    self.output_directory
                    .parent.name
                ),
                "best_epoch": (
                    self.best_epoch
                ),
                "selection_rule": [
                    "macro ARI higher",
                    "Hungarian mIoU higher",
                    "AMI higher",
                    "Homogeneity higher",
                    "Completeness higher",
                    "earlier epoch",
                ],
                "macro_metrics": (
                    self.best_metrics
                ),
                "mean_shift_training_policy": (
                    CFG.mean_shift_training_policy
                ),
                "checkpoint": (
                    self.best_checkpoint_path
                ),
            },
        )

        return True


class SyntheticCleanDataset(Dataset):
    """仅供验证流程自检。"""

    def __init__(self):
        self.sample_ids = (
            "synthetic_val_0",
            "synthetic_val_1",
        )

        self.shape = (8, 8, 8)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(
        self,
        index: int,
    ) -> Dict[str, Any]:
        binary = torch.zeros(
            1,
            *self.shape,
            dtype=torch.float32,
        )

        binary[:, 1:7, 1:7, 1:7] = 1.0

        clean = torch.zeros(
            self.shape,
            dtype=torch.long,
        )

        # 两个相邻实例，编号在两个样本中故意不同。
        if index == 0:
            clean[1:4, 1:7, 1:7] = 1
            clean[4:7, 1:7, 1:7] = 2
        else:
            clean[1:4, 1:7, 1:7] = 19
            clean[4:7, 1:7, 1:7] = 5

        # 模拟人工决定忽略的一个小量未标注前景点。
        # 验证指标应通过 clean_valid_mask 排除它。
        clean[1, 1, 1] = 0

        return {
            "sample_id": (
                self.sample_ids[index]
            ),
            "split": "val",
            "binary": binary,
            "foreground_mask": (
                binary[0] > 0.5
            ),
            "clean": clean,
            "clean_valid_mask": (
                (binary[0] > 0.5)
                & (clean > 0)
            ),
        }


class SyntheticPerfectEmbeddingModel(
    nn.Module
):
    """根据空间位置生成两个完全分离的嵌入簇。"""

    def __init__(self):
        super().__init__()

        self.dummy_parameter = nn.Parameter(
            torch.zeros(1)
        )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, depth, height, width = (
            inputs.shape
        )

        depth_coordinates = torch.arange(
            depth,
            device=inputs.device,
        ).reshape(
            1,
            1,
            depth,
            1,
            1,
        )

        foreground = (
            inputs > 0.5
        )

        second_instance = (
            foreground
            & (
                depth_coordinates
                >= depth // 2
            )
        )

        embedding = (
            second_instance.float()
            * 3.0
        ).repeat(
            1,
            CFG.embedding_dim,
            1,
            1,
            1,
        )

        # 保证模型具有可保存参数，但不改变输出。
        embedding = (
            embedding
            + self.dummy_parameter * 0.0
        )

        return embedding


def run_self_test() -> None:
    dataset = SyntheticCleanDataset()

    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    model = (
        SyntheticPerfectEmbeddingModel()
    )

    clusterer = (
        MeanShiftInstanceClusterer(
            bandwidth=0.6,
            max_fit_points=1000,
            assignment_chunk_size=100,
        )
    )

    evaluator = InstanceMetricEvaluator()

    with tempfile.TemporaryDirectory(
        prefix="dsr_validation_test_"
    ) as temporary_directory:
        output_directory = Path(
            temporary_directory
        )

        runner = ValidationRunner(
            device=torch.device("cpu"),
            clusterer=clusterer,
            evaluator=evaluator,
            use_amp=False,
            output_directory=(
                output_directory
                / "metrics"
            ),
        )

        result = runner.run(
            model=model,
            dataloader=dataloader,
            epoch=50,
            model_role="ema_teacher",
            split_name="val",
        )

        if not math.isclose(
            result.macro_metrics["ari"],
            1.0,
            abs_tol=1e-8,
        ):
            raise AssertionError(
                "完整验证流程的宏平均 ARI 不为1"
            )

        if not math.isclose(
            result.macro_metrics[
                "hungarian_miou"
            ],
            1.0,
            abs_tol=1e-8,
        ):
            raise AssertionError(
                "完整验证流程的 Hungarian mIoU 不为1"
            )

        tracker = BestEMACheckpointTracker(
            output_directory=(
                output_directory
                / "checkpoints"
            )
        )

        early_saved = tracker.consider(
            epoch=20,
            model=model,
            validation_result=(
                ValidationResult(
                    epoch=20,
                    model_role="student",
                    macro_metrics=(
                        result.macro_metrics
                    ),
                    per_volume_metrics=(
                        result
                        .per_volume_metrics
                    ),
                )
            ),
        )

        if early_saved:
            raise AssertionError(
                "预热阶段 Student 不应保存为最佳 EMA"
            )

        became_best = tracker.consider(
            epoch=50,
            model=model,
            validation_result=result,
        )

        if not became_best:
            raise AssertionError(
                "第一个 EMA 验证结果应成为最佳模型"
            )

        if not tracker.best_checkpoint_path.is_file():
            raise AssertionError(
                "最佳 EMA checkpoint 未生成"
            )

        if not tracker.best_metrics_path.is_file():
            raise AssertionError(
                "最佳验证 JSON 未生成"
            )

        saved_checkpoint = torch.load(
            tracker.best_checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if saved_checkpoint["epoch"] != 50:
            raise AssertionError(
                "checkpoint epoch 错误"
            )

        worse_metrics = dict(
            result.macro_metrics
        )

        worse_metrics["ari"] = 0.5
        worse_metrics[
            "hungarian_miou"
        ] = 0.5

        worse_result = ValidationResult(
            epoch=60,
            model_role="ema_teacher",
            macro_metrics=worse_metrics,
            per_volume_metrics=[],
        )

        replaced_by_worse = tracker.consider(
            epoch=60,
            model=model,
            validation_result=worse_result,
        )

        if replaced_by_worse:
            raise AssertionError(
                "较差模型不应替换最佳 checkpoint"
            )

        if tracker.best_epoch != 50:
            raise AssertionError(
                "最佳 epoch 被错误改变"
            )

        metric_files = list(
            (
                output_directory
                / "metrics"
            ).glob("*.json")
        )

        if len(metric_files) != 1:
            raise AssertionError(
                "验证指标 JSON 数量错误"
            )

        print("ValidationRunner self-test passed.")
        print(
            "number of volumes      :",
            int(
                result.macro_metrics[
                    "number_of_volumes"
                ]
            ),
        )
        print(
            "macro ARI              :",
            result.macro_metrics["ari"],
        )
        print(
            "macro AMI              :",
            result.macro_metrics["ami"],
        )
        print(
            "macro Homogeneity      :",
            result.macro_metrics[
                "homogeneity"
            ],
        )
        print(
            "macro Completeness     :",
            result.macro_metrics[
                "completeness"
            ],
        )
        print(
            "macro Hungarian mIoU   :",
            result.macro_metrics[
                "hungarian_miou"
            ],
        )
        print(
            "pre-warmup saved       :",
            early_saved,
        )
        print(
            "best EMA epoch         :",
            tracker.best_epoch,
        )
        print(
            "worse model replaced   :",
            replaced_by_worse,
        )
        print(
            "checkpoint created     :",
            True,
        )
        print(
            "validation JSON created:",
            True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DSR-FIS 验证流程自检"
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

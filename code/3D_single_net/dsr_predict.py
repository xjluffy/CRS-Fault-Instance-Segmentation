import argparse
import math
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from dsr_config import CFG
from dsr_dataset import build_dataloader
from dsr_metrics import (
    InstanceMetricEvaluator,
    macro_average_metrics,
)
from dsr_postprocess import (
    ClusterResult,
    MeanShiftInstanceClusterer,
)
from dsr_unet3plus_model import DSRUNet3Plus
from dsr_validate import write_json_atomic


def save_instance_dat(
    path: Path,
    labels: torch.Tensor,
) -> None:
    """
    保存实例标签。

    为兼容原项目 .dat 格式，磁盘上保存为 float32；
    代码内部仍使用 int64。
    """
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels_np = (
        labels
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    labels_np.tofile(
        str(temporary_path)
    )

    temporary_path.replace(path)


def load_binary_dat(
    path: Path,
    volume_shape: Tuple[int, int, int] = (
        CFG.volume_shape
    ),
) -> torch.Tensor:
    """
    读取严格二值 float32 体。

    返回：
        [1,D,H,W]
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    data = np.fromfile(
        path,
        dtype=np.float32,
    )

    expected_voxels = int(
        np.prod(volume_shape)
    )

    if data.size != expected_voxels:
        raise ValueError(
            f"{path} 体素数错误："
            f"应为 {expected_voxels}，"
            f"实际为 {data.size}"
        )

    volume = data.reshape(
        volume_shape
    )

    if not np.isfinite(volume).all():
        raise ValueError(
            f"{path} 包含 NaN 或 Inf"
        )

    valid_binary = (
        np.isclose(
            volume,
            0.0,
            atol=1e-6,
        )
        | np.isclose(
            volume,
            1.0,
            atol=1e-6,
        )
    )

    if not valid_binary.all():
        invalid_examples = np.unique(
            volume[~valid_binary]
        )[:10]

        raise ValueError(
            f"{path} 不是严格二值体，"
            f"非法值示例：{invalid_examples}"
        )

    volume = (
        volume > 0.5
    ).astype(np.float32)

    return torch.from_numpy(
        volume
    ).unsqueeze(0)


class DSRInferenceEngine:
    """最佳 EMA Teacher 独立推理器。"""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        clusterer: MeanShiftInstanceClusterer,
        checkpoint_epoch: int,
        checkpoint_path: Path,
        use_amp: bool = CFG.use_amp,
    ):
        self.device = torch.device(
            device
        )

        self.model = model.to(
            self.device
        )

        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.clusterer = clusterer

        self.checkpoint_epoch = int(
            checkpoint_epoch
        )

        self.checkpoint_path = Path(
            checkpoint_path
        )

        self.amp_enabled = bool(
            use_amp
            and self.device.type == "cuda"
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        device: torch.device,
        model_factory: Callable[
            [],
            nn.Module,
        ] = DSRUNet3Plus,
        use_amp: bool = CFG.use_amp,
    ) -> "DSRInferenceEngine":
        checkpoint_path = Path(
            checkpoint_path
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"没有找到最佳 EMA checkpoint："
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        required_fields = (
            "epoch",
            "model_state_dict",
            "mean_shift_bandwidth",
        )

        missing_fields = [
            field
            for field in required_fields
            if field not in checkpoint
        ]

        if missing_fields:
            raise KeyError(
                "checkpoint 缺少字段："
                f"{missing_fields}"
            )

        model = model_factory()

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ],
            strict=True,
        )

        bandwidth = float(
            checkpoint[
                "mean_shift_bandwidth"
            ]
        )

        clusterer = (
            MeanShiftInstanceClusterer(
                bandwidth=bandwidth,
                random_seed=CFG.random_seed,
            )
        )

        return cls(
            model=model,
            device=device,
            clusterer=clusterer,
            checkpoint_epoch=int(
                checkpoint["epoch"]
            ),
            checkpoint_path=(
                checkpoint_path
            ),
            use_amp=use_amp,
        )

    def _autocast_context(self):
        if self.amp_enabled:
            return torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True,
            )

        return nullcontext()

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

    @torch.inference_mode()
    def predict_batch(
        self,
        binary: torch.Tensor,
        foreground_masks: torch.Tensor,
        sample_ids: Sequence[str],
    ) -> Tuple[
        torch.Tensor,
        List[ClusterResult],
    ]:
        """
        binary:
            [B,1,D,H,W]

        foreground_masks:
            [B,D,H,W]

        返回：
            instance_labels [B,D,H,W]
            cluster_results
        """
        if binary.ndim != 5:
            raise ValueError(
                "binary 必须是 [B,1,D,H,W]"
            )

        if foreground_masks.ndim != 4:
            raise ValueError(
                "foreground_masks 必须是 [B,D,H,W]"
            )

        sample_ids = (
            self._normalise_sample_ids(
                sample_ids,
                binary.shape[0],
            )
        )

        binary_device = binary.to(
            self.device,
            dtype=torch.float32,
            non_blocking=True,
        )

        with self._autocast_context():
            embedding = self.model(
                binary_device
            )

        embedding = (
            embedding
            .detach()
            .float()
            .cpu()
        )

        foreground_masks = (
            foreground_masks
            .detach()
            .bool()
            .cpu()
        )

        return self.clusterer.cluster_batch(
            embeddings=embedding,
            foreground_masks=(
                foreground_masks
            ),
            sample_ids=sample_ids,
            seed_epoch=0,
        )

    @torch.inference_mode()
    def evaluate_loader(
        self,
        dataloader: DataLoader,
        split_name: str,
        output_directory: Path,
        evaluator: Optional[
            InstanceMetricEvaluator
        ] = None,
    ) -> Dict[str, Any]:
        """
        在 clean validation/test 上评价最佳 EMA。

        test 结果只负责报告，不会修改带宽或 checkpoint。
        """
        if split_name not in (
            "val",
            "test",
        ):
            raise ValueError(
                "evaluate_loader 只允许 val 或 test"
            )

        evaluator = (
            evaluator
            if evaluator is not None
            else InstanceMetricEvaluator()
        )

        output_directory = Path(
            output_directory
        )

        prediction_directory = (
            output_directory
            / "predictions"
        )

        per_volume_metrics = []

        for batch in dataloader:
            required_fields = (
                "sample_id",
                "binary",
                "foreground_mask",
                "clean",
                "clean_valid_mask",
            )

            missing_fields = [
                field
                for field in required_fields
                if field not in batch
            ]

            if missing_fields:
                raise KeyError(
                    f"{split_name} batch 缺少字段："
                    f"{missing_fields}"
                )

            sample_ids = (
                self._normalise_sample_ids(
                    batch["sample_id"],
                    batch["binary"].shape[0],
                )
            )

            (
                predicted_instances,
                cluster_results,
            ) = self.predict_batch(
                binary=batch["binary"],
                foreground_masks=(
                    batch[
                        "foreground_mask"
                    ]
                ),
                sample_ids=sample_ids,
            )

            clean = (
                batch["clean"]
                .detach()
                .cpu()
                .long()
            )

            foreground = (
                batch[
                    "foreground_mask"
                ]
                .detach()
                .cpu()
                .bool()
            )

            clean_valid = (
                batch["clean_valid_mask"]
                .detach()
                .cpu()
                .bool()
            )

            if torch.any(clean_valid & (~foreground)):
                raise ValueError(
                    "clean_valid_mask 不能超出 binary 前景"
                )

            for batch_index, sample_id in enumerate(
                sample_ids
            ):
                prediction = (
                    predicted_instances[
                        batch_index
                    ]
                )

                save_instance_dat(
                    prediction_directory
                    / f"{sample_id}.dat",
                    prediction,
                )

                metrics = evaluator.evaluate(
                    prediction=prediction,
                    ground_truth=(
                        clean[batch_index]
                    ),
                    foreground_mask=(
                        clean_valid[
                            batch_index
                        ]
                    ),
                )

                cluster_result = (
                    cluster_results[
                        batch_index
                    ]
                )

                per_volume_metrics.append(
                    {
                        "sample_id": sample_id,
                        "split": split_name,
                        "checkpoint_epoch": (
                            self.checkpoint_epoch
                        ),
                        "evaluated_clean_voxels": int(
                            clean_valid[batch_index].sum().item()
                        ),
                        "ignored_clean_foreground_voxels": int(
                            (
                                foreground[batch_index]
                                & (~clean_valid[batch_index])
                            ).sum().item()
                        ),
                        "mean_shift_bandwidth": (
                            self.clusterer.bandwidth
                        ),
                        "mean_shift_clusters": (
                            cluster_result
                            .number_of_clusters
                        ),
                        "mean_shift_subsampled": (
                            cluster_result
                            .was_subsampled
                        ),
                        **metrics,
                    }
                )

        if not per_volume_metrics:
            raise RuntimeError(
                f"{split_name} DataLoader 为空"
            )

        macro_metrics = (
            macro_average_metrics(
                per_volume_metrics
            )
        )

        report = {
            "split": split_name,
            "checkpoint": str(
                self.checkpoint_path
            ),
            "checkpoint_epoch": (
                self.checkpoint_epoch
            ),
            "mean_shift_bandwidth": (
                self.clusterer.bandwidth
            ),
            "macro_metrics": (
                macro_metrics
            ),
            "per_volume_metrics": (
                per_volume_metrics
            ),
        }

        write_json_atomic(
            output_directory
            / f"{split_name}_metrics.json",
            report,
        )

        return report

    @torch.inference_mode()
    def predict_directory(
        self,
        input_directory: Path,
        output_directory: Path,
        volume_shape: Tuple[
            int,
            int,
            int,
        ] = CFG.volume_shape,
    ) -> Dict[str, Any]:
        """
        对没有人工标签的 binary 文件夹进行推理。
        """
        input_directory = Path(
            input_directory
        )

        output_directory = Path(
            output_directory
        )

        binary_files = sorted(
            input_directory.glob("*.dat")
        )

        if not binary_files:
            raise FileNotFoundError(
                f"{input_directory} 中没有 .dat 文件"
            )

        records = []

        for binary_path in binary_files:
            sample_id = (
                binary_path.stem
            )

            binary = load_binary_dat(
                binary_path,
                volume_shape=volume_shape,
            )

            foreground = (
                binary[0] > 0.5
            )

            (
                predictions,
                cluster_results,
            ) = self.predict_batch(
                binary=binary.unsqueeze(0),
                foreground_masks=(
                    foreground.unsqueeze(0)
                ),
                sample_ids=[sample_id],
            )

            prediction_path = (
                output_directory
                / f"{sample_id}.dat"
            )

            save_instance_dat(
                prediction_path,
                predictions[0],
            )

            cluster_result = (
                cluster_results[0]
            )

            records.append(
                {
                    "sample_id": sample_id,
                    "input": str(binary_path),
                    "output": str(
                        prediction_path
                    ),
                    "foreground_points": (
                        cluster_result
                        .number_of_foreground_points
                    ),
                    "predicted_instances": (
                        cluster_result
                        .number_of_clusters
                    ),
                    "mean_shift_subsampled": (
                        cluster_result
                        .was_subsampled
                    ),
                }
            )

        report = {
            "checkpoint": str(
                self.checkpoint_path
            ),
            "checkpoint_epoch": (
                self.checkpoint_epoch
            ),
            "mean_shift_bandwidth": (
                self.clusterer.bandwidth
            ),
            "number_of_volumes": len(
                records
            ),
            "volumes": records,
        }

        write_json_atomic(
            output_directory
            / "prediction_summary.json",
            report,
        )

        return report


class SyntheticInferenceDataset(Dataset):
    def __init__(self):
        self.shape = (8, 8, 8)
        self.sample_ids = (
            "inference_0",
            "inference_1",
        )

    def __len__(self) -> int:
        return 2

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

        if index == 0:
            clean[1:4, 1:7, 1:7] = 1
            clean[4:7, 1:7, 1:7] = 2
        else:
            clean[1:4, 1:7, 1:7] = 81
            clean[4:7, 1:7, 1:7] = 6

        # 模拟人工忽略的一个小量未标注前景点。
        clean[1, 1, 1] = 0

        return {
            "sample_id": (
                self.sample_ids[index]
            ),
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


class SyntheticInferenceModel(nn.Module):
    """仅供推理入口自检。"""

    def __init__(self):
        super().__init__()

        self.dummy_parameter = nn.Parameter(
            torch.zeros(1)
        )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        depth = inputs.shape[2]

        coordinates = torch.arange(
            depth,
            device=inputs.device,
        ).reshape(
            1,
            1,
            depth,
            1,
            1,
        )

        second_instance = (
            (inputs > 0.5)
            & (
                coordinates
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

        return (
            embedding
            + self.dummy_parameter * 0.0
        )


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(
        prefix="dsr_predict_test_"
    ) as temporary_directory:
        root = Path(
            temporary_directory
        )

        source_model = (
            SyntheticInferenceModel()
        )

        checkpoint_path = (
            root
            / "best_ema_teacher.pth"
        )

        torch.save(
            {
                "epoch": 50,
                "model_role": "ema_teacher",
                "model_state_dict": (
                    source_model.state_dict()
                ),
                "validation_metrics": {
                    "ari": 1.0,
                },
                "embedding_dim": (
                    CFG.embedding_dim
                ),
                "mean_shift_bandwidth": 0.6,
                "volume_shape": (
                    (8, 8, 8)
                ),
            },
            checkpoint_path,
        )

        engine = (
            DSRInferenceEngine
            .from_checkpoint(
                checkpoint_path=(
                    checkpoint_path
                ),
                device=torch.device(
                    "cpu"
                ),
                model_factory=(
                    SyntheticInferenceModel
                ),
                use_amp=False,
            )
        )

        dataloader = DataLoader(
            SyntheticInferenceDataset(),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        report = engine.evaluate_loader(
            dataloader=dataloader,
            split_name="test",
            output_directory=(
                root / "evaluation"
            ),
            evaluator=InstanceMetricEvaluator(),
        )

        if not math.isclose(
            report[
                "macro_metrics"
            ]["ari"],
            1.0,
            abs_tol=1e-8,
        ):
            raise AssertionError(
                "独立测试入口 ARI 不为1"
            )

        if not math.isclose(
            report[
                "macro_metrics"
            ]["hungarian_miou"],
            1.0,
            abs_tol=1e-8,
        ):
            raise AssertionError(
                "独立测试入口 mIoU 不为1"
            )

        prediction_files = list(
            (
                root
                / "evaluation"
                / "predictions"
            ).glob("*.dat")
        )

        if len(prediction_files) != 2:
            raise AssertionError(
                "保存的实例预测数量错误"
            )

        first_sample = (
            SyntheticInferenceDataset()[0]
        )

        unlabelled_input_dir = (
            root / "binary"
        )

        unlabelled_input_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        (
            first_sample["binary"][0]
            .numpy()
            .astype(np.float32)
            .tofile(
                unlabelled_input_dir
                / "unlabelled_0000.dat"
            )
        )

        prediction_report = (
            engine.predict_directory(
                input_directory=(
                    unlabelled_input_dir
                ),
                output_directory=(
                    root
                    / "unlabelled_prediction"
                ),
                volume_shape=(8, 8, 8),
            )
        )

        if (
            prediction_report[
                "number_of_volumes"
            ]
            != 1
        ):
            raise AssertionError(
                "无标签目录推理数量错误"
            )

        saved_prediction = np.fromfile(
            root
            / "unlabelled_prediction"
            / "unlabelled_0000.dat",
            dtype=np.float32,
        )

        if saved_prediction.size != 8**3:
            raise AssertionError(
                "保存的预测文件尺寸错误"
            )

        if not (
            root
            / "evaluation"
            / "test_metrics.json"
        ).is_file():
            raise AssertionError(
                "测试指标 JSON 未生成"
            )

        if not (
            root
            / "unlabelled_prediction"
            / "prediction_summary.json"
        ).is_file():
            raise AssertionError(
                "无标签推理摘要未生成"
            )

        print("DSRInferenceEngine self-test passed.")
        print(
            "checkpoint epoch       :",
            engine.checkpoint_epoch,
        )
        print(
            "test volumes           :",
            int(
                report[
                    "macro_metrics"
                ][
                    "number_of_volumes"
                ]
            ),
        )
        print(
            "test macro ARI         :",
            report[
                "macro_metrics"
            ]["ari"],
        )
        print(
            "test macro AMI         :",
            report[
                "macro_metrics"
            ]["ami"],
        )
        print(
            "test macro Homogeneity :",
            report[
                "macro_metrics"
            ]["homogeneity"],
        )
        print(
            "test macro Completeness:",
            report[
                "macro_metrics"
            ]["completeness"],
        )
        print(
            "test Hungarian mIoU    :",
            report[
                "macro_metrics"
            ]["hungarian_miou"],
        )
        print(
            "saved prediction files :",
            len(prediction_files),
        )
        print(
            "unlabelled volumes     :",
            prediction_report[
                "number_of_volumes"
            ],
        )
        print(
            "pseudo labels required :",
            False,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="最佳 EMA Teacher 独立推理"
    )

    parser.add_argument(
        "action",
        choices=(
            "self-test",
            "evaluate",
            "predict-directory",
        ),
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "必须明确指定某次运行目录中的 "
            "best_model/best_ema_teacher.pth"
        ),
    )

    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    if args.action == "self-test":
        run_self_test()
        return

    if args.checkpoint is None:
        parser.error(
            "evaluate 和 predict-directory 都需要 --checkpoint；"
            "请从 runs/<实验名>/best_model 中选择模型"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"inference device: {device}")

    checkpoint_path = Path(
        args.checkpoint
    ).resolve()
    run_directory = (
        checkpoint_path.parent.parent
        if checkpoint_path.parent.name
        == "best_model"
        else checkpoint_path.parent
    )

    engine = (
        DSRInferenceEngine
        .from_checkpoint(
            checkpoint_path=(
                checkpoint_path
            ),
            device=device,
        )
    )

    if args.action == "evaluate":
        dataloader = build_dataloader(
            split=args.split,
            shuffle=False,
            validate_files=True,
        )

        output_directory = (
            args.output_dir
            if args.output_dir is not None
            else (
                run_directory
                / "evaluation"
                / args.split
            )
        )

        report = engine.evaluate_loader(
            dataloader=dataloader,
            split_name=args.split,
            output_directory=(
                output_directory
            ),
        )

        print(
            f"{args.split} macro ARI: "
            f"{report['macro_metrics']['ari']:.6f}"
        )

        print(
            f"{args.split} macro AMI: "
            f"{report['macro_metrics']['ami']:.6f}"
        )

        print(
            f"{args.split} macro Homogeneity: "
            f"{report['macro_metrics']['homogeneity']:.6f}"
        )

        print(
            f"{args.split} macro Completeness: "
            f"{report['macro_metrics']['completeness']:.6f}"
        )

        print(
            f"{args.split} Hungarian mIoU: "
            f"{report['macro_metrics']['hungarian_miou']:.6f}"
        )

        return

    if args.input_dir is None:
        parser.error(
            "predict-directory 需要 --input-dir"
        )

    output_directory = (
        args.output_dir
        if args.output_dir is not None
        else (
            run_directory
            / "prediction"
        )
    )

    report = engine.predict_directory(
        input_directory=args.input_dir,
        output_directory=(
            output_directory
        ),
    )

    print(
        "predicted volumes:",
        report["number_of_volumes"],
    )


if __name__ == "__main__":
    main()

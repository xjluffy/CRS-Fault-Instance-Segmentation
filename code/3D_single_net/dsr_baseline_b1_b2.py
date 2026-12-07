"""DSR-FIS 的 B1/B2 单源完整伪标签对照实验。

B1：当前 3D-UNet3+ 骨干 + pseudo_a（RANSAC）完整实例伪标签。
B2：当前 3D-UNet3+ 骨干 + pseudo_b（MC-DBRG）完整实例伪标签。

两组实验仅替换监督来源，不使用双源关系、置信加权、EMA Teacher
或 Student-Teacher 一致性损失。训练损失复现原论文代码中的判别嵌入
方差项和中心距离项。验证、聚类和评价复用 DSR-FIS 的统一实现。
"""

import argparse
import json
import math
import random
import tempfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dsr_augment import DSRTrainAugmentor
from dsr_config import CFG
from dsr_dataset import DSRVolumeDataset, build_dataloader
from dsr_metrics import METRIC_KEYS, validation_result_is_better
from dsr_postprocess import MeanShiftInstanceClusterer
from dsr_unet3plus_model import DSRUNet3Plus
from dsr_validate import (
    ValidationResult,
    ValidationRunner,
    make_json_safe,
    write_json_atomic,
)


BASELINE_OUTPUT_ROOT = CFG.project_root / "net_result" / "DSR_B1_B2"
CHECKPOINT_SCHEMA_VERSION = 1
# 主DSR已扩展到220轮；对照实验继续保留原200轮默认设置。
BASELINE_MAX_EPOCHS = 200


@dataclass(frozen=True)
class BaselineSpec:
    baseline_id: str
    pseudo_key: str
    pseudo_method: str
    description: str

    @property
    def directory_name(self) -> str:
        return f"{self.baseline_id}_{self.pseudo_key}"


BASELINE_SPECS: Dict[str, BaselineSpec] = {
    "b1": BaselineSpec(
        baseline_id="B1",
        pseudo_key="pseudo_a",
        pseudo_method="RANSAC",
        description="3D-UNet3+ + 方法A完整伪标签",
    ),
    "b2": BaselineSpec(
        baseline_id="B2",
        pseudo_key="pseudo_b",
        pseudo_method="MC-DBRG",
        description="3D-UNet3+ + 方法B完整伪标签",
    ),
}


def get_spec(name: Optional[str]) -> BaselineSpec:
    if name is None:
        raise ValueError("此操作必须通过 --baseline 指定 b1 或 b2")
    return BASELINE_SPECS[name.lower()]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 CUDA")
    return device


def float_token(value: float) -> str:
    return f"{value:.8g}".replace("+", "").replace("-", "m").replace(".", "p")


def default_run_name(learning_rate: float, weight_decay: float, seed: int) -> str:
    return (
        f"seed_{seed}_lr_{float_token(learning_rate)}_"
        f"wd_{float_token(weight_decay)}"
    )


def resolve_output_directory(
    spec: BaselineSpec,
    output_dir: Optional[Path],
    run_name: Optional[str],
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> Path:
    if output_dir is not None:
        return Path(output_dir).resolve()
    actual_run_name = run_name or default_run_name(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    return (BASELINE_OUTPUT_ROOT / spec.directory_name / actual_run_name).resolve()


def append_json_line(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                make_json_safe(record),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )


class SingleSourceTrainDataset(DSRVolumeDataset):
    """只读取指定伪标签来源，另一来源不会被打开。"""

    def __init__(
        self,
        pseudo_key: str,
        manifest_path: Optional[Path] = None,
        data_root: Optional[Path] = None,
        volume_shape: Optional[Tuple[int, int, int]] = None,
        validate_files: bool = True,
    ):
        if pseudo_key not in ("pseudo_a", "pseudo_b"):
            raise ValueError("pseudo_key 必须是 pseudo_a 或 pseudo_b")
        self.pseudo_key = pseudo_key
        super().__init__(
            split="train",
            manifest_path=manifest_path,
            data_root=data_root,
            volume_shape=volume_shape,
            validate_files=validate_files,
        )

    def _validate_record_schema(self) -> None:
        seen_ids = set()
        for record in self.records:
            sample_id = record.get("sample_id")
            if not sample_id:
                raise ValueError("train 中存在没有 sample_id 的记录")
            if sample_id in seen_ids:
                raise ValueError(f"train 中存在重复 sample_id：{sample_id}")
            seen_ids.add(sample_id)
            for key in ("binary", self.pseudo_key):
                if key not in record:
                    raise ValueError(f"train/{sample_id} 缺少字段 {key}")
            if "clean" in record:
                raise ValueError(f"train/{sample_id} 不允许出现 clean 字段")

    def validate_all_files(self) -> None:
        errors: List[str] = []
        for record in self.records:
            sample_id = record["sample_id"]
            for key in ("binary", self.pseudo_key):
                path = self._resolve_path(record[key])
                if not path.is_file():
                    errors.append(f"{sample_id}/{key} 文件不存在：{path}")
                    continue
                actual_bytes = path.stat().st_size
                if actual_bytes != self.expected_file_bytes:
                    errors.append(
                        f"{sample_id}/{key} 文件大小错误：应为 "
                        f"{self.expected_file_bytes} 字节，实际为 {actual_bytes} 字节"
                    )
        if errors:
            raise RuntimeError(
                f"{self.pseudo_key} 单源数据检查失败，共 {len(errors)} 个问题：\n"
                + "\n".join(errors[:30])
            )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        sample_id = record["sample_id"]
        binary_np = self._read_binary(self._resolve_path(record["binary"]))
        pseudo_np = self._read_instance_label(
            self._resolve_path(record[self.pseudo_key])
        )
        binary = torch.from_numpy(binary_np.copy()).unsqueeze(0)
        pseudo_label = torch.from_numpy(pseudo_np.copy()).long()
        foreground_mask = binary[0].bool()
        pseudo_valid_mask = foreground_mask & (pseudo_label > 0)
        return {
            "sample_id": sample_id,
            "split": "train",
            "binary": binary,
            "foreground_mask": foreground_mask,
            "pseudo_label": pseudo_label,
            "pseudo_valid_mask": pseudo_valid_mask,
            "pseudo_source": self.pseudo_key,
        }


def build_single_source_train_loader(
    pseudo_key: str,
    seed: int,
    validate_files: bool = True,
) -> DataLoader:
    dataset = SingleSourceTrainDataset(
        pseudo_key=pseudo_key,
        validate_files=validate_files,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset=dataset,
        batch_size=CFG.batch_size,
        shuffle=True,
        num_workers=CFG.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


class SingleSourceTrainAugmentor:
    """复用 DSR 增强，但用同一单源标签填充内部 A/B 接口。"""

    def __init__(self, random_seed: int = CFG.random_seed):
        self.base_augmentor = DSRTrainAugmentor(random_seed=random_seed)

    def __call__(self, batch: Dict[str, Any], epoch: int) -> Dict[str, Any]:
        labels = batch["pseudo_label"]
        proxy_batch = {
            "sample_id": batch["sample_id"],
            "binary": batch["binary"],
            # 两个内部字段都是同一个 Tensor，不会访问另一标签来源。
            "pseudo_a": labels,
            "pseudo_b": labels,
        }
        augmented = self.base_augmentor(proxy_batch, epoch=epoch)
        return {
            "sample_id": augmented["sample_id"],
            "teacher_input": augmented["teacher_input"],
            "student_input": augmented["student_input"],
            "pseudo_label": augmented["pseudo_a"],
            "pseudo_valid_mask": augmented["pseudo_a_valid_mask"],
            "foreground_mask": augmented["foreground_mask"],
            "student_foreground_mask": augmented["student_foreground_mask"],
            "dropout_fraction": augmented["dropout_fraction"],
        }


class PaperDiscriminativeLoss(nn.Module):
    """原 3D-UNet3+ 代码的 L_var + L_dist，标签 0 不参与监督。"""

    def __init__(
        self,
        delta_v: float = CFG.delta_v,
        delta_d: float = CFG.delta_d,
        weight_var: float = 1.0,
        weight_dist: float = 1.0,
    ):
        super().__init__()
        if delta_v <= 0 or delta_d <= delta_v:
            raise ValueError("需要满足 delta_d > delta_v > 0")
        self.delta_v = float(delta_v)
        self.delta_d = float(delta_d)
        self.weight_var = float(weight_var)
        self.weight_dist = float(weight_dist)

    def forward(
        self,
        embedding: torch.Tensor,
        instance_label: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if embedding.ndim != 5:
            raise ValueError("embedding 必须为 [B,C,D,H,W]")
        if instance_label.ndim == 5 and instance_label.shape[1] == 1:
            instance_label = instance_label[:, 0]
        if instance_label.ndim != 4:
            raise ValueError("instance_label 必须为 [B,D,H,W]")
        if embedding.shape[0] != instance_label.shape[0]:
            raise ValueError("embedding 与标签 batch size 不一致")
        if tuple(embedding.shape[-3:]) != tuple(instance_label.shape[-3:]):
            raise ValueError("embedding 与标签空间尺寸不一致")

        labels = instance_label.long()
        if valid_mask is not None:
            if valid_mask.shape != labels.shape:
                raise ValueError("valid_mask 与标签形状不一致")
            labels = torch.where(valid_mask.bool(), labels, torch.zeros_like(labels))

        zero = embedding.sum() * 0.0
        loss_var = zero
        loss_dist = zero
        total_instances = 0
        total_supervised_voxels = 0
        embedding_dim = embedding.shape[1]

        for batch_index in range(embedding.shape[0]):
            sample_embedding = embedding[batch_index]
            sample_label = labels[batch_index]
            instance_ids = torch.unique(sample_label)
            instance_ids = instance_ids[instance_ids > 0]
            number_of_instances = int(instance_ids.numel())
            total_instances += number_of_instances
            total_supervised_voxels += int((sample_label > 0).sum().item())
            if number_of_instances == 0:
                continue

            centroids = []
            sample_var = zero
            for instance_id in instance_ids:
                mask = sample_label == instance_id
                instance_embeddings = sample_embedding[:, mask]
                centroid = instance_embeddings.mean(dim=1)
                centroids.append(centroid)
                distances = torch.linalg.vector_norm(
                    instance_embeddings - centroid.reshape(embedding_dim, 1),
                    dim=0,
                )
                sample_var = sample_var + torch.mean(
                    F.relu(distances - self.delta_v).square()
                ) / number_of_instances
            loss_var = loss_var + sample_var

            if number_of_instances > 1:
                centroid_tensor = torch.stack(centroids, dim=0)
                pair_distances = torch.cdist(centroid_tensor, centroid_tensor, p=2)
                off_diagonal = ~torch.eye(
                    number_of_instances,
                    dtype=torch.bool,
                    device=embedding.device,
                )
                penalties = F.relu(
                    self.delta_d - pair_distances[off_diagonal]
                ).square()
                # 与原代码一致：有序非对角项之和除以 2*K*(K-1)。
                loss_dist = loss_dist + penalties.sum() / (
                    2.0 * number_of_instances * (number_of_instances - 1)
                )

        batch_size = embedding.shape[0]
        loss_var = loss_var / batch_size
        loss_dist = loss_dist / batch_size
        total = self.weight_var * loss_var + self.weight_dist * loss_dist
        return {
            "loss": total,
            "loss_var": loss_var,
            "loss_dist": loss_dist,
            "number_of_instances": torch.tensor(
                total_instances / batch_size,
                dtype=embedding.dtype,
                device=embedding.device,
            ),
            "supervised_voxels": torch.tensor(
                total_supervised_voxels / batch_size,
                dtype=embedding.dtype,
                device=embedding.device,
            ),
        }


class BestBaselineCheckpointTracker:
    """用验证集五项指标选择单源 Student 的最佳 epoch。"""

    def __init__(self, output_directory: Path, spec: BaselineSpec):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.spec = spec
        self.best_checkpoint_path = self.output_directory / "best_student.pth"
        self.best_metrics_path = self.output_directory / "best_validation.json"
        self.best_epoch: Optional[int] = None
        self.best_metrics: Optional[Dict[str, float]] = None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best_epoch": self.best_epoch,
            "best_metrics": self.best_metrics,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        metrics = state.get("best_metrics")
        if metrics is not None and not all(key in metrics for key in METRIC_KEYS):
            metrics = None
        epoch = state.get("best_epoch") if metrics is not None else None
        self.best_epoch = None if epoch is None else int(epoch)
        self.best_metrics = metrics

    def consider(
        self,
        epoch: int,
        model: nn.Module,
        validation_result: ValidationResult,
        selection_bandwidth: float,
    ) -> bool:
        candidate = validation_result.macro_metrics
        if not validation_result_is_better(
            candidate=candidate,
            best=self.best_metrics,
            candidate_epoch=epoch,
            best_epoch=self.best_epoch,
        ):
            return False

        model_state_cpu = {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        }
        checkpoint = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "epoch": int(epoch),
            "model_role": "student",
            "baseline_id": self.spec.baseline_id,
            "pseudo_key": self.spec.pseudo_key,
            "pseudo_method": self.spec.pseudo_method,
            "model_class": "DSRUNet3Plus",
            "model_state_dict": model_state_cpu,
            "validation_metrics": dict(candidate),
            "selection_bandwidth": float(selection_bandwidth),
            "embedding_dim": CFG.embedding_dim,
            "volume_shape": CFG.volume_shape,
            "delta_v": CFG.delta_v,
            "delta_d": CFG.delta_d,
        }
        temporary = self.best_checkpoint_path.with_suffix(".pth.tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(self.best_checkpoint_path)
        self.best_epoch = int(epoch)
        self.best_metrics = dict(candidate)
        write_json_atomic(
            self.best_metrics_path,
            {
                "baseline_id": self.spec.baseline_id,
                "pseudo_key": self.spec.pseudo_key,
                "best_epoch": self.best_epoch,
                "selection_bandwidth": float(selection_bandwidth),
                "selection_rule": [
                    "macro ARI higher",
                    "Hungarian mIoU higher",
                    "AMI higher",
                    "Homogeneity higher",
                    "Completeness higher",
                    "earlier epoch",
                ],
                "macro_metrics": self.best_metrics,
                "checkpoint": str(self.best_checkpoint_path),
            },
        )
        return True


class BaselineTrainer:
    def __init__(
        self,
        spec: BaselineSpec,
        model: nn.Module,
        train_loader: DataLoader,
        validation_loader: Optional[DataLoader],
        device: torch.device,
        output_directory: Path,
        learning_rate: float,
        weight_decay: float,
        selection_bandwidth: float,
        seed: int,
        log_interval: int = 20,
    ):
        self.spec = spec
        self.device = torch.device(device)
        self.output_directory = Path(output_directory)
        self.checkpoint_directory = self.output_directory / "checkpoints"
        self.best_directory = self.output_directory / "best_model"
        self.validation_directory = self.output_directory / "validation"
        for directory in (
            self.output_directory,
            self.checkpoint_directory,
            self.best_directory,
            self.validation_directory,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.latest_checkpoint_path = (
            self.checkpoint_directory / "latest_training_checkpoint.pth"
        )
        self.log_path = self.output_directory / "training_log.jsonl"
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.augmentor = SingleSourceTrainAugmentor(random_seed=seed)
        self.loss_computer = PaperDiscriminativeLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.amp_enabled = bool(CFG.use_amp and self.device.type == "cuda")
        try:
            self.grad_scaler = torch.amp.GradScaler(
                "cuda", enabled=self.amp_enabled
            )
        except (AttributeError, TypeError):
            self.grad_scaler = torch.cuda.amp.GradScaler(enabled=self.amp_enabled)

        self.selection_bandwidth = float(selection_bandwidth)
        self.validation_runner = None
        if validation_loader is not None:
            self.validation_runner = ValidationRunner(
                device=self.device,
                clusterer=MeanShiftInstanceClusterer(
                    bandwidth=self.selection_bandwidth
                ),
                use_amp=CFG.use_amp,
                output_directory=self.validation_directory,
            )
        self.best_tracker = BestBaselineCheckpointTracker(
            output_directory=self.best_directory,
            spec=spec,
        )
        self.seed = int(seed)
        self.log_interval = int(log_interval)
        self.current_epoch = 0
        self.history: List[Dict[str, Any]] = []

    def _autocast_context(self):
        if self.amp_enabled:
            return torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=True
            )
        return nullcontext()

    def _train_one_batch(
        self,
        raw_batch: Dict[str, Any],
        epoch: int,
    ) -> Dict[str, float]:
        augmented = self.augmentor(raw_batch, epoch=epoch)
        # 和 DSR 主实验保持相同增强日程：1~40 弱增强，41~200 强增强。
        input_view = "weak" if epoch <= CFG.warmup_epochs else "strong"
        input_key = "teacher_input" if input_view == "weak" else "student_input"
        network_input = augmented[input_key].to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        labels = augmented["pseudo_label"].to(
            self.device, dtype=torch.long, non_blocking=True
        )
        valid_mask = augmented["pseudo_valid_mask"].to(
            self.device, dtype=torch.bool, non_blocking=True
        )
        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast_context():
            embedding = self.model(network_input)
        loss_output = self.loss_computer(
            embedding=embedding.float(),
            instance_label=labels,
            valid_mask=valid_mask,
        )
        loss = loss_output["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"epoch {epoch} 出现非有限损失：{loss.detach().cpu()}"
            )
        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        dropout = augmented["dropout_fraction"]
        if torch.is_tensor(dropout):
            dropout_value = float(dropout.float().mean().item())
        else:
            dropout_value = float(np.mean(dropout))
        return {
            "loss": float(loss.detach().item()),
            "loss_var": float(loss_output["loss_var"].detach().item()),
            "loss_dist": float(loss_output["loss_dist"].detach().item()),
            "number_of_instances": float(
                loss_output["number_of_instances"].detach().item()
            ),
            "supervised_voxels": float(
                loss_output["supervised_voxels"].detach().item()
            ),
            "dropout_fraction": dropout_value,
            "input_view": input_view,
        }

    def train_epoch(self, epoch: int) -> Dict[str, Any]:
        self.model.train()
        numeric_keys = (
            "loss",
            "loss_var",
            "loss_dist",
            "number_of_instances",
            "supervised_voxels",
            "dropout_fraction",
        )
        sums = {key: 0.0 for key in numeric_keys}
        number_of_batches = 0
        input_view = "weak" if epoch <= CFG.warmup_epochs else "strong"
        for batch_index, raw_batch in enumerate(self.train_loader):
            result = self._train_one_batch(raw_batch=raw_batch, epoch=epoch)
            number_of_batches += 1
            for key in numeric_keys:
                sums[key] += result[key]
            if self.log_interval > 0 and (batch_index + 1) % self.log_interval == 0:
                print(
                    f"epoch={epoch:03d} batch={batch_index + 1:04d}/"
                    f"{len(self.train_loader):04d} loss={result['loss']:.6f} "
                    f"var={result['loss_var']:.6f} dist={result['loss_dist']:.6f}"
                )
        if number_of_batches == 0:
            raise RuntimeError("训练 DataLoader 为空")
        record: Dict[str, Any] = {
            "epoch": int(epoch),
            "baseline_id": self.spec.baseline_id,
            "pseudo_key": self.spec.pseudo_key,
            "pseudo_method": self.spec.pseudo_method,
            "input_view": input_view,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "amp_enabled": self.amp_enabled,
        }
        for key in numeric_keys:
            record[key] = sums[key] / number_of_batches
        self.current_epoch = int(epoch)
        self.history.append(record)
        append_json_line(self.log_path, {"type": "train_epoch", **record})
        print(
            f"[epoch {epoch:03d}] {self.spec.baseline_id} "
            f"source={self.spec.pseudo_key} view={input_view} "
            f"loss={record['loss']:.6f} var={record['loss_var']:.6f} "
            f"dist={record['loss_dist']:.6f}"
        )
        return record

    def run_validation(self, epoch: int) -> Optional[ValidationResult]:
        if self.validation_loader is None or self.validation_runner is None:
            return None
        result = self.validation_runner.run(
            model=self.model,
            dataloader=self.validation_loader,
            epoch=epoch,
            model_role=f"{self.spec.baseline_id.lower()}_student",
            split_name="val",
        )
        became_best = self.best_tracker.consider(
            epoch=epoch,
            model=self.model,
            validation_result=result,
            selection_bandwidth=self.selection_bandwidth,
        )
        append_json_line(
            self.log_path,
            {
                "type": "validation",
                "epoch": int(epoch),
                "baseline_id": self.spec.baseline_id,
                "pseudo_key": self.spec.pseudo_key,
                "mean_shift_bandwidth": self.selection_bandwidth,
                "became_best": became_best,
                **result.macro_metrics,
            },
        )
        print_metrics(
            prefix=f"[validation {epoch:03d}] bw={self.selection_bandwidth}",
            metrics=result.macro_metrics,
            suffix=f" best={became_best}",
        )
        return result

    def checkpoint_state(self, epoch: int) -> Dict[str, Any]:
        loader_generator_state = None
        if getattr(self.train_loader, "generator", None) is not None:
            loader_generator_state = self.train_loader.generator.get_state()
        return {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "epoch": int(epoch),
            "baseline_id": self.spec.baseline_id,
            "pseudo_key": self.spec.pseudo_key,
            "pseudo_method": self.spec.pseudo_method,
            "model_class": self.model.__class__.__name__,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "grad_scaler_state_dict": self.grad_scaler.state_dict(),
            "best_tracker_state": self.best_tracker.state_dict(),
            "history": self.history,
            "selection_bandwidth": self.selection_bandwidth,
            "random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "cuda_random_state": (
                None
                if not torch.cuda.is_available()
                else [state.detach().cpu() for state in torch.cuda.get_rng_state_all()]
            ),
            "loader_generator_state": loader_generator_state,
        }

    def save_checkpoint(self, epoch: int) -> Path:
        temporary = self.latest_checkpoint_path.with_suffix(".pth.tmp")
        torch.save(self.checkpoint_state(epoch), temporary)
        temporary.replace(self.latest_checkpoint_path)
        return self.latest_checkpoint_path

    def load_checkpoint(self, checkpoint_path: Path) -> int:
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        if checkpoint.get("baseline_id") != self.spec.baseline_id:
            raise ValueError("检查点 baseline_id 与当前实验不一致")
        if checkpoint.get("pseudo_key") != self.spec.pseudo_key:
            raise ValueError("检查点伪标签来源与当前实验不一致")
        checkpoint_bandwidth = float(checkpoint["selection_bandwidth"])
        if not math.isclose(checkpoint_bandwidth, self.selection_bandwidth):
            raise ValueError(
                "续训时 selection_bandwidth 必须与检查点一致："
                f"{self.selection_bandwidth} != {checkpoint_bandwidth}"
            )
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler_state = checkpoint.get("grad_scaler_state_dict")
        if scaler_state is not None:
            self.grad_scaler.load_state_dict(scaler_state)
        tracker_state = checkpoint.get("best_tracker_state")
        if tracker_state is not None:
            self.best_tracker.load_state_dict(tracker_state)
        self.history = checkpoint.get("history", [])
        self.current_epoch = int(checkpoint["epoch"])
        random.setstate(checkpoint["random_state"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.set_rng_state(checkpoint["torch_random_state"].detach().cpu())
        cuda_state = checkpoint.get("cuda_random_state")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [state.detach().cpu().to(torch.uint8) for state in cuda_state]
            )
        loader_state = checkpoint.get("loader_generator_state")
        if (
            loader_state is not None
            and getattr(self.train_loader, "generator", None) is not None
        ):
            self.train_loader.generator.set_state(loader_state.detach().cpu())
        print(f"从 epoch {self.current_epoch} 续训：{checkpoint_path}")
        return self.current_epoch

    def train(
        self,
        max_epochs: int,
        resume_path: Optional[Path] = None,
    ) -> None:
        start_epoch = 1
        if resume_path is not None:
            start_epoch = self.load_checkpoint(resume_path) + 1
        if start_epoch > max_epochs:
            print(f"检查点已完成 epoch {start_epoch - 1}，无需继续训练。")
            return
        for epoch in range(start_epoch, max_epochs + 1):
            self.train_epoch(epoch)
            if ValidationRunner.should_validate(epoch):
                self.run_validation(epoch)
            # 每轮覆盖保存 latest，意外中断最多只损失当前 batch。
            self.save_checkpoint(epoch)


def print_metrics(
    prefix: str,
    metrics: Dict[str, float],
    suffix: str = "",
) -> None:
    print(
        f"{prefix} ARI={metrics['ari']:.6f} AMI={metrics['ami']:.6f} "
        f"Homogeneity={metrics['homogeneity']:.6f} "
        f"Completeness={metrics['completeness']:.6f} "
        f"Hungarian-mIoU={metrics['hungarian_miou']:.6f}{suffix}"
    )


def experiment_manifest(
    spec: BaselineSpec,
    output_directory: Path,
    learning_rate: float,
    weight_decay: float,
    selection_bandwidth: float,
    seed: int,
    max_epochs: int,
) -> Dict[str, Any]:
    return {
        "experiment": asdict(spec),
        "purpose": "B1/B2 single-source full-pseudo-label controlled baseline",
        "output_directory": str(output_directory),
        "data_root": str(CFG.data_root),
        "split_manifest": str(CFG.split_manifest_path),
        "split_sizes": {
            "train": CFG.train_size,
            "val": CFG.val_size,
            "test": CFG.test_size,
        },
        "train_ids": "syn_0000..syn_0179",
        "val_ids": "syn_0180..syn_0199",
        "test_ids": "syn_0200..syn_0219",
        "model": "DSRUNet3Plus",
        "embedding_dim": CFG.embedding_dim,
        "normalization": "GroupNorm (same as DSR main experiment)",
        "loss": "paper discriminative L_var + L_dist",
        "delta_v": CFG.delta_v,
        "delta_d": CFG.delta_d,
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "max_epochs": int(max_epochs),
        "validation_interval": CFG.validation_interval,
        "selection_bandwidth": float(selection_bandwidth),
        "bandwidth_tuning_grid": list(CFG.bandwidth_candidates),
        "seed": int(seed),
        "augmentation_schedule": {
            "epochs_1_40": "weak: permutation + flips",
            "epochs_41_200": "strong: same DSR Student augmentation",
        },
        "excluded_components": [
            "dual-source relation supervision",
            "confidence-weighted embedding",
            "EMA Teacher",
            "Student-Teacher consistency",
        ],
        "metrics": list(METRIC_KEYS),
    }


def ensure_fresh_or_resumable(
    output_directory: Path,
    resume: bool,
) -> Optional[Path]:
    latest = output_directory / "checkpoints" / "latest_training_checkpoint.pth"
    log = output_directory / "training_log.jsonl"
    if resume:
        if not latest.is_file():
            raise FileNotFoundError(f"没有找到可续训检查点：{latest}")
        return latest
    if latest.exists() or log.exists():
        raise FileExistsError(
            f"实验目录已有训练结果：{output_directory}\n"
            "如需继续请加 --resume；如需新实验请使用不同 --run-name。"
        )
    return None


def build_trainer_from_args(
    args: argparse.Namespace,
    spec: BaselineSpec,
    output_directory: Path,
    device: torch.device,
) -> BaselineTrainer:
    set_global_seed(args.seed)
    train_loader = build_single_source_train_loader(
        pseudo_key=spec.pseudo_key,
        seed=args.seed,
        validate_files=True,
    )
    validation_loader = build_dataloader(
        split="val", shuffle=False, validate_files=True
    )
    return BaselineTrainer(
        spec=spec,
        model=DSRUNet3Plus(),
        train_loader=train_loader,
        validation_loader=validation_loader,
        device=device,
        output_directory=output_directory,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        selection_bandwidth=args.selection_bandwidth,
        seed=args.seed,
        log_interval=args.log_interval,
    )


def load_best_model(
    spec: BaselineSpec,
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if checkpoint.get("baseline_id") != spec.baseline_id:
        raise ValueError("最佳检查点 baseline_id 与命令不一致")
    if checkpoint.get("pseudo_key") != spec.pseudo_key:
        raise ValueError("最佳检查点伪标签来源与命令不一致")
    model = DSRUNet3Plus().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def resolve_best_checkpoint(
    output_directory: Path,
    checkpoint_argument: Optional[Path],
) -> Path:
    path = (
        Path(checkpoint_argument).resolve()
        if checkpoint_argument is not None
        else output_directory / "best_model" / "best_student.pth"
    )
    if not path.is_file():
        raise FileNotFoundError(f"没有找到最佳模型：{path}")
    return path


def run_bandwidth_tuning(
    spec: BaselineSpec,
    output_directory: Path,
    checkpoint_path: Path,
    device: torch.device,
    bandwidths: Sequence[float],
) -> Dict[str, Any]:
    model, checkpoint = load_best_model(spec, checkpoint_path, device)
    val_loader = build_dataloader(split="val", shuffle=False, validate_files=True)
    tuning_directory = output_directory / "bandwidth_tuning"
    results = []
    best_metrics: Optional[Dict[str, float]] = None
    best_bandwidth: Optional[float] = None
    epoch = int(checkpoint["epoch"])
    for bandwidth in sorted(set(float(value) for value in bandwidths)):
        runner = ValidationRunner(
            device=device,
            clusterer=MeanShiftInstanceClusterer(bandwidth=bandwidth),
            use_amp=CFG.use_amp,
            output_directory=tuning_directory / f"bandwidth_{float_token(bandwidth)}",
        )
        result = runner.run(
            model=model,
            dataloader=val_loader,
            epoch=epoch,
            model_role=f"{spec.baseline_id.lower()}_student",
            split_name="val",
        )
        record = {
            "bandwidth": bandwidth,
            "macro_metrics": result.macro_metrics,
            "per_volume_metrics": result.per_volume_metrics,
        }
        results.append(record)
        print_metrics(prefix=f"[bandwidth tuning] bw={bandwidth}", metrics=result.macro_metrics)
        # 相同 checkpoint 下完全相同时保留遍历到的较小带宽。
        if validation_result_is_better(
            candidate=result.macro_metrics,
            best=best_metrics,
            candidate_epoch=epoch,
            best_epoch=epoch,
        ):
            best_metrics = dict(result.macro_metrics)
            best_bandwidth = bandwidth

    if best_metrics is None or best_bandwidth is None:
        raise RuntimeError("带宽网格为空")
    summary = {
        "baseline_id": spec.baseline_id,
        "pseudo_key": spec.pseudo_key,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": epoch,
        "selection_split": "val",
        "candidate_bandwidths": sorted(set(float(value) for value in bandwidths)),
        "selected_bandwidth": best_bandwidth,
        "selected_macro_metrics": best_metrics,
        "all_results": results,
        "test_set_was_used": False,
    }
    write_json_atomic(output_directory / "bandwidth_selection.json", summary)
    print_metrics(
        prefix=f"[selected bandwidth] bw={best_bandwidth}",
        metrics=best_metrics,
    )
    return summary


def run_test(
    spec: BaselineSpec,
    output_directory: Path,
    checkpoint_path: Path,
    device: torch.device,
    bandwidth_override: Optional[float],
) -> ValidationResult:
    selection_path = output_directory / "bandwidth_selection.json"
    if bandwidth_override is None:
        if not selection_path.is_file():
            raise FileNotFoundError(
                "测试前必须先运行 tune-bandwidth，或显式提供 --bandwidth。"
            )
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if selection.get("baseline_id") != spec.baseline_id:
            raise ValueError("bandwidth_selection.json 与当前 baseline 不一致")
        bandwidth = float(selection["selected_bandwidth"])
    else:
        bandwidth = float(bandwidth_override)

    model, checkpoint = load_best_model(spec, checkpoint_path, device)
    test_loader = build_dataloader(split="test", shuffle=False, validate_files=True)
    runner = ValidationRunner(
        device=device,
        clusterer=MeanShiftInstanceClusterer(bandwidth=bandwidth),
        use_amp=CFG.use_amp,
        output_directory=output_directory / "test",
    )
    result = runner.run(
        model=model,
        dataloader=test_loader,
        epoch=int(checkpoint["epoch"]),
        model_role=f"{spec.baseline_id.lower()}_student",
        split_name="test",
    )
    write_json_atomic(
        output_directory / "test" / "test_summary.json",
        {
            "baseline_id": spec.baseline_id,
            "pseudo_key": spec.pseudo_key,
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "mean_shift_bandwidth": bandwidth,
            "macro_metrics": result.macro_metrics,
            "per_volume_metrics": result.per_volume_metrics,
        },
    )
    print_metrics(prefix=f"[test] {spec.baseline_id} bw={bandwidth}", metrics=result.macro_metrics)
    return result


def inspect_experiment(spec: BaselineSpec) -> None:
    train_dataset = SingleSourceTrainDataset(
        pseudo_key=spec.pseudo_key, validate_files=True
    )
    val_dataset = DSRVolumeDataset(split="val", validate_files=True)
    test_dataset = DSRVolumeDataset(split="test", validate_files=True)
    train_ids = [record["sample_id"] for record in train_dataset.records]
    val_ids = [record["sample_id"] for record in val_dataset.records]
    test_ids = [record["sample_id"] for record in test_dataset.records]
    print(f"实验             : {spec.baseline_id} - {spec.description}")
    print(f"唯一训练标签来源 : {spec.pseudo_key} ({spec.pseudo_method})")
    print(f"train            : {len(train_ids)} ({train_ids[0]}..{train_ids[-1]})")
    print(f"val              : {len(val_ids)} ({val_ids[0]}..{val_ids[-1]})")
    print(f"test             : {len(test_ids)} ({test_ids[0]}..{test_ids[-1]})")
    print("数据文件检查     : passed")


class SyntheticSingleSourceDataset(Dataset):
    def __init__(self):
        binary = torch.zeros((1, 8, 8, 8), dtype=torch.float32)
        binary[:, 1:7, 1:7, 1:7] = 1.0
        labels = torch.zeros((8, 8, 8), dtype=torch.long)
        labels[1:4, 1:7, 1:7] = 3
        labels[4:7, 1:7, 1:7] = 9
        self.sample = {
            "sample_id": "synthetic_single_source",
            "split": "train",
            "binary": binary,
            "foreground_mask": binary[0].bool(),
            "pseudo_label": labels,
            "pseudo_valid_mask": binary[0].bool() & (labels > 0),
            "pseudo_source": "pseudo_a",
        }

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.sample


class TinyEmbeddingNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv3d(1, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(4, 2, kernel_size=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def run_self_test() -> None:
    set_global_seed(123)
    loss_computer = PaperDiscriminativeLoss()
    embedding = torch.randn((1, 3, 4, 4, 4), requires_grad=True)
    labels = torch.zeros((1, 4, 4, 4), dtype=torch.long)
    labels[:, :2] = 2
    labels[:, 2:] = 7
    valid = labels > 0
    first = loss_computer(embedding, labels, valid)
    permuted_labels = labels.clone()
    permuted_labels[labels == 2] = 101
    permuted_labels[labels == 7] = 5
    second = loss_computer(embedding, permuted_labels, valid)
    if not torch.allclose(first["loss"], second["loss"], atol=1e-6):
        raise AssertionError("判别损失应对实例编号置换保持不变")
    first["loss"].backward()
    if embedding.grad is None or not torch.isfinite(embedding.grad).all():
        raise AssertionError("判别损失梯度无效")

    dataset = SyntheticSingleSourceDataset()
    generator = torch.Generator().manual_seed(123)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator)
    batch = next(iter(loader))
    augmented = SingleSourceTrainAugmentor(random_seed=123)(batch, epoch=1)
    if "pseudo_a" in augmented or "pseudo_b" in augmented:
        raise AssertionError("对照实验公开接口不应暴露双源标签")

    with tempfile.TemporaryDirectory(prefix="dsr_b1_b2_test_") as directory:
        output = Path(directory)
        spec = BASELINE_SPECS["b1"]
        trainer = BaselineTrainer(
            spec=spec,
            model=TinyEmbeddingNetwork(),
            train_loader=loader,
            validation_loader=None,
            device=torch.device("cpu"),
            output_directory=output,
            learning_rate=1e-3,
            weight_decay=0.0,
            selection_bandwidth=0.6,
            seed=123,
            log_interval=0,
        )
        trainer.train(max_epochs=1)
        checkpoint = trainer.latest_checkpoint_path
        if not checkpoint.is_file():
            raise AssertionError("未生成 latest 检查点")

        resume_generator = torch.Generator().manual_seed(123)
        resume_loader = DataLoader(
            dataset, batch_size=1, shuffle=True, generator=resume_generator
        )
        resumed = BaselineTrainer(
            spec=spec,
            model=TinyEmbeddingNetwork(),
            train_loader=resume_loader,
            validation_loader=None,
            device=torch.device("cpu"),
            output_directory=output,
            learning_rate=1e-3,
            weight_decay=0.0,
            selection_bandwidth=0.6,
            seed=123,
            log_interval=0,
        )
        resumed.train(max_epochs=2, resume_path=checkpoint)
        if resumed.current_epoch != 2 or len(resumed.history) != 2:
            raise AssertionError("续训状态恢复失败")

    print("B1/B2 baseline self-test passed.")
    print(f"permutation-invariant loss : {float(first['loss'].detach()):.6f}")
    print("single-source interface    : passed")
    print("one-epoch training         : passed")
    print("checkpoint resume          : passed")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="3D-UNet3+ B1/B2 单源完整伪标签对照实验"
    )
    parser.add_argument(
        "action",
        choices=("self-test", "inspect", "train", "tune-bandwidth", "test"),
    )
    parser.add_argument("--baseline", choices=("b1", "b2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=CFG.random_seed)
    parser.add_argument("--learning-rate", type=float, default=CFG.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=CFG.weight_decay)
    parser.add_argument("--max-epochs", type=int, default=BASELINE_MAX_EPOCHS)
    parser.add_argument(
        "--selection-bandwidth", type=float, default=CFG.mean_shift_bandwidth
    )
    parser.add_argument(
        "--bandwidths",
        type=float,
        nargs="+",
        default=list(CFG.bandwidth_candidates),
    )
    parser.add_argument("--bandwidth", type=float)
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-interval", type=int, default=20)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    if args.action == "self-test":
        run_self_test()
        return

    CFG.validate()
    spec = get_spec(args.baseline)
    output_directory = resolve_output_directory(
        spec=spec,
        output_dir=args.output_dir,
        run_name=args.run_name,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    if args.action == "inspect":
        inspect_experiment(spec)
        print(f"默认输出目录     : {output_directory}")
        return

    device = resolve_device(args.device)
    print(f"device           : {device}")
    print(f"experiment       : {spec.baseline_id} - {spec.description}")
    print(f"pseudo source    : {spec.pseudo_key} ({spec.pseudo_method})")
    print(f"output directory : {output_directory}")

    if args.action == "train":
        if not 1 <= args.max_epochs <= BASELINE_MAX_EPOCHS:
            raise ValueError(
                f"max_epochs 必须位于 [1, {BASELINE_MAX_EPOCHS}]"
            )
        resume_path = ensure_fresh_or_resumable(
            output_directory=output_directory,
            resume=args.resume,
        )
        manifest = experiment_manifest(
            spec=spec,
            output_directory=output_directory,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            selection_bandwidth=args.selection_bandwidth,
            seed=args.seed,
            max_epochs=args.max_epochs,
        )
        manifest_path = output_directory / "experiment_config.json"
        if not args.resume:
            write_json_atomic(manifest_path, manifest)
        trainer = build_trainer_from_args(
            args=args,
            spec=spec,
            output_directory=output_directory,
            device=device,
        )
        trainer.train(max_epochs=args.max_epochs, resume_path=resume_path)
        return

    checkpoint_path = resolve_best_checkpoint(
        output_directory=output_directory,
        checkpoint_argument=args.checkpoint,
    )
    if args.action == "tune-bandwidth":
        run_bandwidth_tuning(
            spec=spec,
            output_directory=output_directory,
            checkpoint_path=checkpoint_path,
            device=device,
            bandwidths=args.bandwidths,
        )
        return
    if args.action == "test":
        run_test(
            spec=spec,
            output_directory=output_directory,
            checkpoint_path=checkpoint_path,
            device=device,
            bandwidth_override=args.bandwidth,
        )
        return
    raise RuntimeError(f"未处理的 action：{args.action}")


if __name__ == "__main__":
    main()

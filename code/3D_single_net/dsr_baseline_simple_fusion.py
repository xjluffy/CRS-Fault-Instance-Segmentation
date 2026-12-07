"""BF：双源伪标签简单联合融合对照实验。

本程序只检验一种刻意简单、严格且可复现的双源融合规则：

    fused(p) = remap((pseudo_a(p), pseudo_b(p)))

其中 p 必须同时满足 binary(p)=1、pseudo_a(p)>0、pseudo_b(p)>0。
在同一个体数据内，每一种 (A实例号, B实例号) 有序标签对被重新编号为
1..K。只有 A、B 两个来源都认为两点属于同一实例时，融合标签才认为它们
属于同一实例。仅一个来源有标签的前景点不回退到单源监督，而是从损失中
排除。实例编号的数值本身不参与跨来源比较。

除标签构造外，本实验复用 B1/B2 的 3D-UNet3+、判别嵌入损失、增强日程、
验证、MeanShift 带宽选择和五项测试指标。它不使用 DSR 的关系监督、置信
加权、EMA Teacher 或一致性损失，因此可以作为“简单双源融合”基线。
"""

import argparse
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from dsr_baseline_b1_b2 import (
    BaselineSpec,
    BaselineTrainer,
    BASELINE_MAX_EPOCHS,
    TinyEmbeddingNetwork,
    default_run_name,
    ensure_fresh_or_resumable,
    resolve_best_checkpoint,
    resolve_device,
    run_bandwidth_tuning,
    run_test,
    set_global_seed,
)
from dsr_config import CFG
from dsr_dataset import DSRVolumeDataset, build_dataloader
from dsr_metrics import METRIC_KEYS
from dsr_unet3plus_model import DSRUNet3Plus
from dsr_validate import write_json_atomic


FUSION_OUTPUT_ROOT = CFG.project_root / "net_result" / "DSR_SIMPLE_FUSION"
FUSION_STATISTICS_FILENAME = "fusion_statistics.json"

FUSION_SPEC = BaselineSpec(
    baseline_id="BF",
    pseudo_key="pseudo_ab_joint",
    pseudo_method="RANSAC+MC-DBRG joint common refinement",
    description="3D-UNet3+ + A/B联合标签对简单融合",
)


def _validate_fusion_inputs(
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
    foreground_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """统一 dtype，并检查联合标签函数的输入约束。"""
    if pseudo_a.shape != pseudo_b.shape or pseudo_a.shape != foreground_mask.shape:
        raise ValueError(
            "pseudo_a、pseudo_b 和 foreground_mask 的形状必须相同："
            f"{tuple(pseudo_a.shape)}, {tuple(pseudo_b.shape)}, "
            f"{tuple(foreground_mask.shape)}"
        )
    if pseudo_a.ndim != 3:
        raise ValueError(f"单个标签体必须是三维 [D,H,W]，收到 {pseudo_a.ndim} 维")
    if pseudo_a.is_floating_point() or pseudo_b.is_floating_point():
        raise TypeError("实例标签进入融合函数前必须转换为整数 Tensor")
    if torch.any(pseudo_a < 0) or torch.any(pseudo_b < 0):
        raise ValueError("实例标签不允许出现负数")
    return pseudo_a.long(), pseudo_b.long(), foreground_mask.bool()


def build_joint_instance_label(
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
    foreground_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """由 (A标签, B标签) 有序对生成当前体数据的连续融合实例标签。

    返回：
        fused_label: [D,H,W]，有效标签对映射为 1..K，其余位置为 0。
        valid_mask:   [D,H,W]，仅双源都有正实例标签的 binary 前景为 True。

    ``torch.unique(..., dim=0)`` 直接处理标签对，不通过乘法编码两个实例号，
    因而不会因实例号范围变化产生碰撞或整数溢出。
    """
    pseudo_a, pseudo_b, foreground_mask = _validate_fusion_inputs(
        pseudo_a, pseudo_b, foreground_mask
    )
    valid_mask = foreground_mask & (pseudo_a > 0) & (pseudo_b > 0)
    fused_label = torch.zeros_like(pseudo_a, dtype=torch.long)
    if not torch.any(valid_mask):
        return fused_label, valid_mask

    label_pairs = torch.stack(
        (pseudo_a[valid_mask], pseudo_b[valid_mask]), dim=1
    )
    _, inverse = torch.unique(
        label_pairs,
        sorted=True,
        return_inverse=True,
        dim=0,
    )
    fused_label[valid_mask] = inverse.long() + 1
    return fused_label, valid_mask


def describe_joint_fusion(
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
    foreground_mask: torch.Tensor,
    fused_label: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """计算一个体数据的融合覆盖率、缺失情况和实例细化统计。"""
    pseudo_a, pseudo_b, foreground_mask = _validate_fusion_inputs(
        pseudo_a, pseudo_b, foreground_mask
    )
    if (fused_label is None) != (valid_mask is None):
        raise ValueError("fused_label 和 valid_mask 必须同时提供或同时省略")
    if fused_label is None and valid_mask is None:
        fused_label, valid_mask = build_joint_instance_label(
            pseudo_a, pseudo_b, foreground_mask
        )
    assert fused_label is not None and valid_mask is not None
    if fused_label.shape != pseudo_a.shape or valid_mask.shape != pseudo_a.shape:
        raise ValueError("fused_label/valid_mask 与源标签形状不一致")

    a_positive = foreground_mask & (pseudo_a > 0)
    b_positive = foreground_mask & (pseudo_b > 0)
    dual_valid = a_positive & b_positive
    a_only = a_positive & ~b_positive
    b_only = b_positive & ~a_positive
    both_missing = foreground_mask & ~a_positive & ~b_positive
    if not torch.equal(valid_mask.bool(), dual_valid):
        raise ValueError("valid_mask 与双源正标签有效区域不一致")
    if torch.any(fused_label[~dual_valid] != 0):
        raise ValueError("融合标签在无效区域必须为0")
    if torch.any(fused_label[dual_valid] <= 0):
        raise ValueError("融合标签在双源有效区域必须为正整数")

    def count(mask: torch.Tensor) -> int:
        return int(mask.sum().item())

    def number_of_instances(labels: torch.Tensor, mask: torch.Tensor) -> int:
        if not torch.any(mask):
            return 0
        return int(torch.unique(labels[mask]).numel())

    foreground_voxels = count(foreground_mask)
    dual_valid_voxels = count(dual_valid)
    a_dual_instances = number_of_instances(pseudo_a, dual_valid)
    b_dual_instances = number_of_instances(pseudo_b, dual_valid)
    fused_instances = number_of_instances(fused_label, dual_valid)

    def safe_ratio(numerator: int, denominator: int) -> Optional[float]:
        if denominator == 0:
            return None
        return float(numerator / denominator)

    return {
        "foreground_voxels": foreground_voxels,
        "pseudo_a_labelled_voxels": count(a_positive),
        "pseudo_b_labelled_voxels": count(b_positive),
        "dual_valid_voxels": dual_valid_voxels,
        "a_only_voxels": count(a_only),
        "b_only_voxels": count(b_only),
        "both_missing_voxels": count(both_missing),
        "dual_valid_fraction_of_foreground": safe_ratio(
            dual_valid_voxels, foreground_voxels
        ),
        "pseudo_a_instances_foreground": number_of_instances(
            pseudo_a, a_positive
        ),
        "pseudo_b_instances_foreground": number_of_instances(
            pseudo_b, b_positive
        ),
        "pseudo_a_instances_on_dual_valid": a_dual_instances,
        "pseudo_b_instances_on_dual_valid": b_dual_instances,
        "fused_instances": fused_instances,
        "fused_to_a_dual_instance_ratio": safe_ratio(
            fused_instances, a_dual_instances
        ),
        "fused_to_b_dual_instance_ratio": safe_ratio(
            fused_instances, b_dual_instances
        ),
    }


class DualSourceFusionTrainDataset(DSRVolumeDataset):
    """读取 A/B 后立即生成联合标签，不把两个源标签暴露给训练器。"""

    def __init__(
        self,
        manifest_path: Optional[Path] = None,
        data_root: Optional[Path] = None,
        volume_shape: Optional[Tuple[int, int, int]] = None,
        validate_files: bool = True,
    ):
        super().__init__(
            split="train",
            manifest_path=manifest_path,
            data_root=data_root,
            volume_shape=volume_shape,
            validate_files=validate_files,
        )

    def _source_item(self, index: int) -> Dict[str, Any]:
        return super().__getitem__(index)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        source = self._source_item(index)
        fused_label, valid_mask = build_joint_instance_label(
            source["pseudo_a"],
            source["pseudo_b"],
            source["foreground_mask"],
        )
        return {
            "sample_id": source["sample_id"],
            "split": "train",
            "binary": source["binary"],
            "foreground_mask": source["foreground_mask"],
            "pseudo_label": fused_label,
            "pseudo_valid_mask": valid_mask,
            "pseudo_source": FUSION_SPEC.pseudo_key,
        }

    def fusion_statistics_for_index(self, index: int) -> Dict[str, Any]:
        source = self._source_item(index)
        fused_label, valid_mask = build_joint_instance_label(
            source["pseudo_a"],
            source["pseudo_b"],
            source["foreground_mask"],
        )
        statistics = describe_joint_fusion(
            source["pseudo_a"],
            source["pseudo_b"],
            source["foreground_mask"],
            fused_label=fused_label,
            valid_mask=valid_mask,
        )
        return {"sample_id": source["sample_id"], **statistics}


def make_fusion_train_loader(
    dataset: DualSourceFusionTrainDataset,
    seed: int,
) -> DataLoader:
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


def build_fusion_train_loader(
    seed: int,
    validate_files: bool = True,
) -> DataLoader:
    dataset = DualSourceFusionTrainDataset(validate_files=validate_files)
    return make_fusion_train_loader(dataset=dataset, seed=seed)


COUNT_STATISTIC_KEYS = (
    "foreground_voxels",
    "pseudo_a_labelled_voxels",
    "pseudo_b_labelled_voxels",
    "dual_valid_voxels",
    "a_only_voxels",
    "b_only_voxels",
    "both_missing_voxels",
    "pseudo_a_instances_foreground",
    "pseudo_b_instances_foreground",
    "pseudo_a_instances_on_dual_valid",
    "pseudo_b_instances_on_dual_valid",
    "fused_instances",
)

RATIO_STATISTIC_KEYS = (
    "dual_valid_fraction_of_foreground",
    "fused_to_a_dual_instance_ratio",
    "fused_to_b_dual_instance_ratio",
)


def collect_fusion_statistics(
    dataset: DualSourceFusionTrainDataset,
    progress_interval: int = 20,
) -> Dict[str, Any]:
    """扫描训练集并形成可审计的逐体数据与总体融合统计。"""
    per_volume: List[Dict[str, Any]] = []
    for index in range(len(dataset)):
        per_volume.append(dataset.fusion_statistics_for_index(index))
        if progress_interval > 0 and (
            (index + 1) % progress_interval == 0 or index + 1 == len(dataset)
        ):
            print(f"fusion statistics: {index + 1}/{len(dataset)}")

    totals = {
        key: int(sum(int(record[key]) for record in per_volume))
        for key in COUNT_STATISTIC_KEYS
    }
    macro_means: Dict[str, Optional[float]] = {}
    for key in RATIO_STATISTIC_KEYS:
        values = [
            float(record[key])
            for record in per_volume
            if record[key] is not None
        ]
        macro_means[key] = (
            None if not values else float(sum(values) / len(values))
        )

    foreground_total = totals["foreground_voxels"]
    dual_valid_total = totals["dual_valid_voxels"]
    weighted_valid_fraction = (
        None
        if foreground_total == 0
        else float(dual_valid_total / foreground_total)
    )
    fused_counts = [int(record["fused_instances"]) for record in per_volume]
    zero_valid_ids = [
        str(record["sample_id"])
        for record in per_volume
        if int(record["dual_valid_voxels"]) == 0
    ]
    return {
        "fusion_rule": {
            "name": "joint_common_refinement",
            "formula": "fused(p) = remap((pseudo_a(p), pseudo_b(p)))",
            "valid_condition": "binary(p)=1 and pseudo_a(p)>0 and pseudo_b(p)>0",
            "same_instance_condition": (
                "pseudo_a(p)=pseudo_a(q) and pseudo_b(p)=pseudo_b(q)"
            ),
            "one_sided_policy": "exclude from supervised loss",
            "numeric_cross_source_alignment": False,
        },
        "number_of_volumes": len(per_volume),
        "totals": totals,
        "macro_mean_ratios": macro_means,
        "weighted_dual_valid_fraction_of_foreground": weighted_valid_fraction,
        "fused_instances_per_volume": {
            "minimum": None if not fused_counts else min(fused_counts),
            "maximum": None if not fused_counts else max(fused_counts),
            "mean": (
                None
                if not fused_counts
                else float(sum(fused_counts) / len(fused_counts))
            ),
        },
        "volumes_without_dual_valid_supervision": zero_valid_ids,
        "per_volume": per_volume,
    }


def resolve_output_directory(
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
    return (
        FUSION_OUTPUT_ROOT / FUSION_SPEC.directory_name / actual_run_name
    ).resolve()


def fusion_experiment_manifest(
    output_directory: Path,
    learning_rate: float,
    weight_decay: float,
    selection_bandwidth: float,
    seed: int,
    max_epochs: int,
) -> Dict[str, Any]:
    return {
        "experiment": asdict(FUSION_SPEC),
        "purpose": "simple dual-source joint-label fusion controlled baseline",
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
        "training_sources": ["pseudo_a (RANSAC)", "pseudo_b (MC-DBRG)"],
        "fusion": {
            "formula": "fused(p) = remap((pseudo_a(p), pseudo_b(p)))",
            "valid_condition": "binary=1 and pseudo_a>0 and pseudo_b>0",
            "one_sided_foreground": "excluded; no single-source fallback",
            "effect": "common refinement; either source can split a group",
            "cross_source_label_id_alignment": "not used",
        },
        "fusion_statistics": str(
            output_directory / FUSION_STATISTICS_FILENAME
        ),
        "model": "DSRUNet3Plus",
        "embedding_dim": CFG.embedding_dim,
        "normalization": "GroupNorm (same as DSR/B1/B2)",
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
            "source alignment or label-number matching",
            "single-source fallback for one-sided points",
        ],
        "metrics": list(METRIC_KEYS),
    }


def build_fusion_trainer(
    args: argparse.Namespace,
    output_directory: Path,
    device: torch.device,
    dataset: Optional[DualSourceFusionTrainDataset] = None,
) -> BaselineTrainer:
    set_global_seed(args.seed)
    train_dataset = dataset or DualSourceFusionTrainDataset(validate_files=True)
    train_loader = make_fusion_train_loader(train_dataset, seed=args.seed)
    validation_loader = build_dataloader(
        split="val", shuffle=False, validate_files=True
    )
    return BaselineTrainer(
        spec=FUSION_SPEC,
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


def inspect_experiment() -> None:
    train_dataset = DualSourceFusionTrainDataset(validate_files=True)
    val_dataset = DSRVolumeDataset(split="val", validate_files=True)
    test_dataset = DSRVolumeDataset(split="test", validate_files=True)
    train_ids = [record["sample_id"] for record in train_dataset.records]
    val_ids = [record["sample_id"] for record in val_dataset.records]
    test_ids = [record["sample_id"] for record in test_dataset.records]
    preview = train_dataset.fusion_statistics_for_index(0)
    print(f"实验             : {FUSION_SPEC.baseline_id} - {FUSION_SPEC.description}")
    print("标签融合         : remap((pseudo_a, pseudo_b))")
    print("单源缺失点       : 排除监督，不回退到 A 或 B")
    print(f"train            : {len(train_ids)} ({train_ids[0]}..{train_ids[-1]})")
    print(f"val              : {len(val_ids)} ({val_ids[0]}..{val_ids[-1]})")
    print(f"test             : {len(test_ids)} ({test_ids[0]}..{test_ids[-1]})")
    print(f"首个样本融合实例 : {preview['fused_instances']}")
    print(
        "首个样本有效覆盖 : "
        f"{preview['dual_valid_voxels']}/{preview['foreground_voxels']} "
        f"({preview['dual_valid_fraction_of_foreground']})"
    )
    print("数据文件检查     : passed")


class SyntheticFusionDataset(Dataset):
    def __init__(self, fused_label: torch.Tensor, valid_mask: torch.Tensor):
        binary = torch.zeros((1, *fused_label.shape), dtype=torch.float32)
        binary[0][valid_mask] = 1.0
        self.sample = {
            "sample_id": "synthetic_joint_fusion",
            "split": "train",
            "binary": binary,
            "foreground_mask": binary[0].bool(),
            "pseudo_label": fused_label,
            "pseudo_valid_mask": valid_mask,
            "pseudo_source": FUSION_SPEC.pseudo_key,
        }

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.sample


def _partitions_equal(
    first: torch.Tensor,
    second: torch.Tensor,
    valid_mask: torch.Tensor,
) -> bool:
    """比较分区关系而不是数值标签，用于验证编号置换不变性。"""
    first_flat = first[valid_mask].reshape(-1)
    second_flat = second[valid_mask].reshape(-1)
    if first_flat.numel() != second_flat.numel():
        return False
    return bool(
        torch.equal(
            first_flat[:, None] == first_flat[None, :],
            second_flat[:, None] == second_flat[None, :],
        )
    )


def _assert_common_refinement(
    fused: torch.Tensor,
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
    valid_mask: torch.Tensor,
) -> None:
    for instance_id in torch.unique(fused[valid_mask]).tolist():
        group = valid_mask & (fused == int(instance_id))
        if torch.unique(pseudo_a[group]).numel() != 1:
            raise AssertionError("融合实例内部出现多个 A 标签")
        if torch.unique(pseudo_b[group]).numel() != 1:
            raise AssertionError("融合实例内部出现多个 B 标签")


def run_self_test() -> None:
    set_global_seed(123)
    shape = (4, 4, 4)
    foreground = torch.ones(shape, dtype=torch.bool)
    pseudo_a = torch.zeros(shape, dtype=torch.long)
    pseudo_b = torch.zeros(shape, dtype=torch.long)
    pseudo_a[:2] = 3
    pseudo_a[2:] = 19
    pseudo_b[:, :2] = 7
    pseudo_b[:, 2:] = 41

    # 三类缺失点都应保留为标签0并退出监督。
    pseudo_a[0, 0, 0] = 0
    pseudo_b[0, 0, 1] = 0
    pseudo_a[0, 0, 2] = 0
    pseudo_b[0, 0, 2] = 0

    fused, valid = build_joint_instance_label(
        pseudo_a, pseudo_b, foreground
    )
    if int(valid.sum().item()) != 61:
        raise AssertionError("双源有效掩码计算错误")
    if torch.any(fused[~valid] != 0):
        raise AssertionError("无效点必须保持融合标签0")
    if torch.unique(fused[valid]).tolist() != [1, 2, 3, 4]:
        raise AssertionError("联合标签没有连续重编号为1..K")
    _assert_common_refinement(fused, pseudo_a, pseudo_b, valid)

    remapped_a = pseudo_a.clone()
    remapped_b = pseudo_b.clone()
    remapped_a[pseudo_a == 3] = 1001
    remapped_a[pseudo_a == 19] = 5
    remapped_b[pseudo_b == 7] = 88
    remapped_b[pseudo_b == 41] = 2
    remapped_fused, remapped_valid = build_joint_instance_label(
        remapped_a, remapped_b, foreground
    )
    if not torch.equal(valid, remapped_valid):
        raise AssertionError("源实例编号置换改变了有效掩码")
    if not _partitions_equal(fused, remapped_fused, valid):
        raise AssertionError("融合分区应对 A/B 实例编号置换保持不变")

    statistics = describe_joint_fusion(
        pseudo_a, pseudo_b, foreground, fused, valid
    )
    if statistics["fused_instances"] != 4:
        raise AssertionError("融合实例统计错误")
    if statistics["a_only_voxels"] != 1:
        raise AssertionError("A-only 体素统计错误")
    if statistics["b_only_voxels"] != 1:
        raise AssertionError("B-only 体素统计错误")
    if statistics["both_missing_voxels"] != 1:
        raise AssertionError("双源缺失体素统计错误")

    class SyntheticStatisticsDataset:
        def __len__(self) -> int:
            return 2

        def fusion_statistics_for_index(self, index: int) -> Dict[str, Any]:
            record = dict(statistics)
            record["sample_id"] = f"synthetic_{index}"
            return record

    aggregate = collect_fusion_statistics(
        SyntheticStatisticsDataset(), progress_interval=0  # type: ignore[arg-type]
    )
    if aggregate["number_of_volumes"] != 2:
        raise AssertionError("融合统计汇总的样本数错误")
    if aggregate["totals"]["dual_valid_voxels"] != 122:
        raise AssertionError("融合统计汇总的有效体素数错误")

    dataset = SyntheticFusionDataset(fused, valid)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        generator=torch.Generator().manual_seed(123),
    )
    batch = next(iter(loader))
    if "pseudo_a" in batch or "pseudo_b" in batch:
        raise AssertionError("训练器公开接口不应暴露 A/B 源标签")

    with tempfile.TemporaryDirectory(prefix="dsr_fusion_test_") as directory:
        output = Path(directory)
        trainer = BaselineTrainer(
            spec=FUSION_SPEC,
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
            raise AssertionError("未生成 BF latest 检查点")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state.get("baseline_id") != "BF":
            raise AssertionError("检查点没有正确记录 BF 实验标识")
        if state.get("pseudo_key") != FUSION_SPEC.pseudo_key:
            raise AssertionError("检查点没有正确记录融合监督来源")

        resume_loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            generator=torch.Generator().manual_seed(123),
        )
        resumed = BaselineTrainer(
            spec=FUSION_SPEC,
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
            raise AssertionError("BF 续训状态恢复失败")

        write_json_atomic(output / FUSION_STATISTICS_FILENAME, aggregate)
        if not (output / FUSION_STATISTICS_FILENAME).is_file():
            raise AssertionError("融合统计 JSON 写出失败")

    print("Simple dual-source fusion baseline self-test passed.")
    print("fusion rule              : remap((pseudo_a, pseudo_b))")
    print(f"dual-valid voxels        : {statistics['dual_valid_voxels']}")
    print(f"fused instances          : {statistics['fused_instances']}")
    print("source-ID permutation    : invariant")
    print("common-refinement check  : passed")
    print("one-sided points ignored : passed")
    print("one-epoch and resume     : passed")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="3D-UNet3+ 双源联合标签对简单融合基线（BF）"
    )
    parser.add_argument(
        "action",
        choices=(
            "self-test",
            "inspect",
            "fusion-stats",
            "train",
            "tune-bandwidth",
            "test",
        ),
    )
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
    output_directory = resolve_output_directory(
        output_dir=args.output_dir,
        run_name=args.run_name,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    if args.action == "inspect":
        inspect_experiment()
        print(f"默认输出目录     : {output_directory}")
        return

    if args.action == "fusion-stats":
        dataset = DualSourceFusionTrainDataset(validate_files=True)
        statistics = collect_fusion_statistics(dataset)
        output_directory.mkdir(parents=True, exist_ok=True)
        statistics_path = output_directory / FUSION_STATISTICS_FILENAME
        write_json_atomic(statistics_path, statistics)
        print(f"融合统计已保存   : {statistics_path}")
        return

    device = resolve_device(args.device)
    print(f"device           : {device}")
    print(f"experiment       : {FUSION_SPEC.baseline_id} - {FUSION_SPEC.description}")
    print("fusion rule      : remap((pseudo_a, pseudo_b))")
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
        manifest = fusion_experiment_manifest(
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

        dataset = DualSourceFusionTrainDataset(validate_files=True)
        statistics_path = output_directory / FUSION_STATISTICS_FILENAME
        if not statistics_path.is_file():
            statistics = collect_fusion_statistics(dataset)
            write_json_atomic(statistics_path, statistics)
        trainer = build_fusion_trainer(
            args=args,
            output_directory=output_directory,
            device=device,
            dataset=dataset,
        )
        trainer.train(max_epochs=args.max_epochs, resume_path=resume_path)
        write_json_atomic(
            output_directory / "training_completion.json",
            {
                "baseline_id": FUSION_SPEC.baseline_id,
                "pseudo_key": FUSION_SPEC.pseudo_key,
                "completed_epoch": trainer.current_epoch,
                "requested_max_epochs": args.max_epochs,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "selection_bandwidth": args.selection_bandwidth,
                "seed": args.seed,
                "latest_checkpoint": str(trainer.latest_checkpoint_path),
                "best_checkpoint": str(
                    output_directory / "best_model" / "best_student.pth"
                ),
            },
        )
        return

    checkpoint_path = resolve_best_checkpoint(
        output_directory=output_directory,
        checkpoint_argument=args.checkpoint,
    )
    if args.action == "tune-bandwidth":
        run_bandwidth_tuning(
            spec=FUSION_SPEC,
            output_directory=output_directory,
            checkpoint_path=checkpoint_path,
            device=device,
            bandwidths=args.bandwidths,
        )
        return
    if args.action == "test":
        run_test(
            spec=FUSION_SPEC,
            output_directory=output_directory,
            checkpoint_path=checkpoint_path,
            device=device,
            bandwidth_override=args.bandwidth,
        )
        return
    raise RuntimeError(f"未处理的 action：{args.action}")


if __name__ == "__main__":
    main()

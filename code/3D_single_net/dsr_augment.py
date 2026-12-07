import argparse
import hashlib
from dataclasses import dataclass
from itertools import permutations, product
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from dsr_config import CFG
from dsr_pair_sampler import (
    build_dual_source_hard_masks,
    build_strict_consensus_core_mask,
)


SPATIAL_PERMUTATIONS = tuple(
    permutations((0, 1, 2))
)


@dataclass(frozen=True)
class SpatialTransform3D:
    """
    无插值三维空间变换。

    permutation:
        指定输出空间轴对应的输入空间轴。

    flips:
        在轴置换后，是否翻转各个输出空间轴。
    """

    permutation: Tuple[int, int, int]
    flips: Tuple[bool, bool, bool]

    def __post_init__(self) -> None:
        if sorted(self.permutation) != [0, 1, 2]:
            raise ValueError(
                f"非法空间轴置换：{self.permutation}"
            )

        if len(self.flips) != 3:
            raise ValueError(
                f"flips 必须包含 3 个布尔值：{self.flips}"
            )

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        对 Tensor 最后三个维度执行空间变换。

        支持：
            [D,H,W]
            [C,D,H,W]
            [B,C,D,H,W]
        """
        if tensor.ndim < 3:
            raise ValueError(
                "空间变换要求 Tensor 至少有 3 个维度"
            )

        spatial_start = tensor.ndim - 3

        leading_dims = list(range(spatial_start))

        permuted_spatial_dims = [
            spatial_start + axis
            for axis in self.permutation
        ]

        output = tensor.permute(
            *(leading_dims + permuted_spatial_dims)
        )

        flip_dims = [
            spatial_start + axis
            for axis, should_flip in enumerate(self.flips)
            if should_flip
        ]

        if flip_dims:
            output = torch.flip(
                output,
                dims=tuple(flip_dims),
            )

        return output.contiguous()

    def invert(self, tensor: torch.Tensor) -> torch.Tensor:
        """将增强后的 Tensor 精确映射回原始坐标。"""
        if tensor.ndim < 3:
            raise ValueError(
                "逆空间变换要求 Tensor 至少有 3 个维度"
            )

        spatial_start = tensor.ndim - 3
        output = tensor

        # 先撤销翻转。
        flip_dims = [
            spatial_start + axis
            for axis, should_flip in enumerate(self.flips)
            if should_flip
        ]

        if flip_dims:
            output = torch.flip(
                output,
                dims=tuple(flip_dims),
            )

        # 再撤销坐标轴置换。
        inverse_permutation = [
            self.permutation.index(axis)
            for axis in range(3)
        ]

        leading_dims = list(range(spatial_start))

        inverse_spatial_dims = [
            spatial_start + axis
            for axis in inverse_permutation
        ]

        output = output.permute(
            *(leading_dims + inverse_spatial_dims)
        )

        return output.contiguous()


@dataclass(frozen=True)
class StrongAugmentConfig:
    """
    Student 强增强的工程初值。

    这些数值不是方案给出的固定常数，后续应通过验证集
    和消融实验判断是否需要调整。
    """

    # 随机丢弃前景点的最大比例。
    point_dropout_max: float = 0.15

    # 是否执行一次块状缺失的概率。
    block_dropout_probability: float = 0.50

    # 块状缺失区域占单个空间轴长度的比例范围。
    block_size_fraction_min: float = 0.10
    block_size_fraction_max: float = 0.25

    # 保留前景点上的轻微数值扰动。
    foreground_noise_std: float = 0.03

    # 可选的强增强线性渐入。0/0表示保持旧行为；C2R在warmup结束后
    # 用它避免点丢弃、块丢弃和噪声于同一轮瞬间拉满。
    ramp_up_start_epoch: int = 0
    ramp_up_end_epoch: int = 0

    # 共识边界上的点丢弃/块丢弃概率缩放。小于1意味着边界
    # 仍参与强增强，但比普通前景更不容易被抹去。
    consensus_boundary_dropout_scale: float = (
        CFG.consensus_boundary_dropout_scale
    )

    # A/B三维匹配得到的严格核心和关系冲突交叉区采用独立保护。
    consensus_core_dropout_scale: float = (
        CFG.consensus_core_dropout_scale
    )
    intersection_hard_dropout_scale: float = (
        CFG.intersection_hard_dropout_scale
    )

    # 块丢弃限制在一个A/B联合实例内部，并限制其对单个严格
    # 核心联合实例的最大删除比例。
    structure_aware_block_dropout: bool = (
        CFG.structure_aware_block_dropout
    )
    max_core_group_block_dropout_fraction: float = (
        CFG.max_core_group_block_dropout_fraction
    )

    # stable 阶段线性退火目标。空间轴置换和翻转仍保留，
    # 这里只减弱会破坏前景点的三种强增强。
    stable_anneal_start_epoch: int = (
        CFG.progressive_end_epoch + 1
    )
    stable_anneal_end_epoch: int = (
        CFG.stable_augmentation_anneal_end_epoch
    )
    stable_point_dropout_max_final: float = (
        CFG.stable_point_dropout_max_final
    )
    stable_block_dropout_probability_final: float = (
        CFG.stable_block_dropout_probability_final
    )
    stable_foreground_noise_std_final: float = (
        CFG.stable_foreground_noise_std_final
    )

    def validate(self) -> None:
        if not 0.0 <= self.point_dropout_max < 1.0:
            raise ValueError(
                "point_dropout_max 必须位于 [0,1)"
            )

        if not 0.0 <= self.block_dropout_probability <= 1.0:
            raise ValueError(
                "block_dropout_probability 必须位于 [0,1]"
            )

        if not (
            0.0
            < self.block_size_fraction_min
            <= self.block_size_fraction_max
            <= 1.0
        ):
            raise ValueError(
                "块大小比例范围不合法"
            )

        if self.foreground_noise_std < 0.0:
            raise ValueError(
                "foreground_noise_std 不能小于 0"
            )

        ramp_disabled = self.ramp_up_start_epoch == self.ramp_up_end_epoch == 0
        if not ramp_disabled and not (
            0 <= self.ramp_up_start_epoch < self.ramp_up_end_epoch
            <= self.stable_anneal_start_epoch
        ):
            raise ValueError("强增强渐入必须在stable退火开始前完成")

        if not 0.0 <= self.consensus_boundary_dropout_scale <= 1.0:
            raise ValueError(
                "consensus_boundary_dropout_scale 必须位于[0,1]"
            )

        protection_scales = (
            self.consensus_core_dropout_scale,
            self.intersection_hard_dropout_scale,
        )
        if any(
            not 0.0 <= value <= 1.0
            for value in protection_scales
        ):
            raise ValueError("核心/交叉困难点丢弃缩放必须位于[0,1]")

        if not (
            0.0
            <= self.max_core_group_block_dropout_fraction
            <= 1.0
        ):
            raise ValueError("核心实例块丢弃比例上限必须位于[0,1]")

        if not (
            1
            <= self.stable_anneal_start_epoch
            < self.stable_anneal_end_epoch
            <= CFG.max_epochs
        ):
            raise ValueError("stable 增强退火 epoch 范围不合法")

        if not (
            0.0
            <= self.stable_point_dropout_max_final
            <= self.point_dropout_max
        ):
            raise ValueError("stable 最终点丢弃上限必须不高于初值")

        if not (
            0.0
            <= self.stable_block_dropout_probability_final
            <= self.block_dropout_probability
        ):
            raise ValueError("stable 最终块丢弃概率必须不高于初值")

        if not (
            0.0
            <= self.stable_foreground_noise_std_final
            <= self.foreground_noise_std
        ):
            raise ValueError("stable 最终噪声必须不高于初值")

    @staticmethod
    def _linear_interpolate(
        start: float,
        end: float,
        progress: float,
    ) -> float:
        return float(
            start + progress * (end - start)
        )

    def parameters_for_epoch(
        self,
        epoch: int,
    ) -> Dict[str, float]:
        """返回指定轮次真正使用的破坏性增强强度。"""
        if self.ramp_up_start_epoch == self.ramp_up_end_epoch == 0:
            ramp_progress = 1.0
        elif epoch <= self.ramp_up_start_epoch:
            ramp_progress = 0.0
        elif epoch >= self.ramp_up_end_epoch:
            ramp_progress = 1.0
        else:
            ramp_progress = (
                epoch - self.ramp_up_start_epoch
            ) / (
                self.ramp_up_end_epoch - self.ramp_up_start_epoch
            )

        if epoch <= self.stable_anneal_start_epoch:
            progress = 0.0
        elif epoch >= self.stable_anneal_end_epoch:
            progress = 1.0
        else:
            progress = (
                epoch - self.stable_anneal_start_epoch
            ) / (
                self.stable_anneal_end_epoch
                - self.stable_anneal_start_epoch
            )

        point_start = self.point_dropout_max * ramp_progress
        block_start = self.block_dropout_probability * ramp_progress
        noise_start = self.foreground_noise_std * ramp_progress
        return {
            "point_dropout_max": self._linear_interpolate(
                point_start,
                self.stable_point_dropout_max_final,
                progress,
            ),
            "block_dropout_probability": self._linear_interpolate(
                block_start,
                self.stable_block_dropout_probability_final,
                progress,
            ),
            "foreground_noise_std": self._linear_interpolate(
                noise_start,
                self.stable_foreground_noise_std_final,
                progress,
            ),
            "ramp_progress": float(ramp_progress),
            "anneal_progress": float(progress),
        }


class DSRTrainAugmentor:
    """
    为一个 DataLoader batch 生成 Teacher/Student 两种视图。

    输入来自 DSRVolumeDataset 的 train batch：

        binary:    [B,1,D,H,W]
        pseudo_a:  [B,D,H,W]
        pseudo_b:  [B,D,H,W]

    输出：

        teacher_input:          [B,1,D,H,W]
        student_input:          [B,1,D,H,W]
        pseudo_a:               [B,D,H,W]
        pseudo_b:               [B,D,H,W]
        foreground_mask:        [B,D,H,W]
        common_foreground_mask: [B,D,H,W]
        consensus_boundary_mask:[B,D,H,W]
        intersection_hard_mask: [B,D,H,W]
        consensus_core_mask:     [B,D,H,W]
    """

    def __init__(
        self,
        random_seed: int = 2025,
        strong_config: StrongAugmentConfig = None,
        *,
        strict_consensus_min_iou: float = CFG.strict_consensus_min_iou,
    ):
        self.random_seed = int(random_seed)
        self.strict_consensus_min_iou = float(strict_consensus_min_iou)

        self.strong_config = (
            strong_config
            if strong_config is not None
            else StrongAugmentConfig()
        )

        self.strong_config.validate()

        # 128^3 bool核心掩膜使用bit-pack缓存，180个训练体约占
        # 45 MiB，避免每个epoch重复执行实例IoU和Hungarian匹配。
        self._consensus_core_cache: Dict[
            str,
            Tuple[np.ndarray, Tuple[int, int, int]],
        ] = {}

    def _strict_consensus_core(
        self,
        sample_id: str,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        foreground_mask: torch.Tensor,
    ) -> torch.Tensor:
        cached = self._consensus_core_cache.get(
            sample_id
        )
        spatial_shape = tuple(
            int(value)
            for value in foreground_mask.shape
        )
        number_of_voxels = int(np.prod(spatial_shape))

        if cached is not None:
            packed, cached_shape = cached
            if cached_shape != spatial_shape:
                raise ValueError(
                    f"样本{sample_id}的空间尺寸在训练中发生变化"
                )
            unpacked = np.unpackbits(
                packed,
                count=number_of_voxels,
            ).reshape(spatial_shape)
            return torch.from_numpy(
                unpacked.copy()
            ).bool()

        core_mask = build_strict_consensus_core_mask(
            pseudo_a=pseudo_a,
            pseudo_b=pseudo_b,
            foreground_mask=foreground_mask,
            minimum_iou=self.strict_consensus_min_iou,
        ).bool()
        packed = np.packbits(
            core_mask.numpy().reshape(-1)
        )
        self._consensus_core_cache[sample_id] = (
            packed,
            spatial_shape,
        )
        return core_mask

    def _seed_for_sample(
        self,
        sample_id: str,
        epoch: int,
    ) -> int:
        """
        根据 sample_id 和 epoch 生成稳定随机种子。

        不使用 Python 内置 hash，避免不同进程之间结果变化。
        """
        digest = hashlib.sha256(
            sample_id.encode("utf-8")
        ).digest()

        sample_offset = int.from_bytes(
            digest[:8],
            byteorder="little",
            signed=False,
        )

        seed = (
            self.random_seed
            + epoch * 1_000_003
            + sample_offset
        )

        return seed % (2**63 - 1)

    @staticmethod
    def _random_float(
        generator: torch.Generator,
    ) -> float:
        return float(
            torch.rand(
                size=(1,),
                generator=generator,
            ).item()
        )

    def _sample_spatial_transform(
        self,
        generator: torch.Generator,
    ) -> SpatialTransform3D:
        permutation_index = int(
            torch.randint(
                low=0,
                high=len(SPATIAL_PERMUTATIONS),
                size=(1,),
                generator=generator,
            ).item()
        )

        flip_values = torch.randint(
            low=0,
            high=2,
            size=(3,),
            generator=generator,
        ).tolist()

        return SpatialTransform3D(
            permutation=SPATIAL_PERMUTATIONS[
                permutation_index
            ],
            flips=tuple(
                bool(value)
                for value in flip_values
            ),
        )

    def _sample_block_slices(
        self,
        spatial_shape: Sequence[int],
        generator: torch.Generator,
    ) -> Tuple[slice, slice, slice]:
        """随机生成一个三维块状缺失区域。"""
        slices: List[slice] = []

        for axis_size in spatial_shape:
            random_fraction = self._random_float(generator)

            fraction = (
                self.strong_config.block_size_fraction_min
                + random_fraction
                * (
                    self.strong_config.block_size_fraction_max
                    - self.strong_config.block_size_fraction_min
                )
            )

            block_size = max(
                1,
                int(round(axis_size * fraction)),
            )

            block_size = min(
                block_size,
                axis_size,
            )

            max_start = axis_size - block_size

            if max_start == 0:
                start = 0
            else:
                start = int(
                    torch.randint(
                        low=0,
                        high=max_start + 1,
                        size=(1,),
                        generator=generator,
                    ).item()
                )

            slices.append(
                slice(start, start + block_size)
            )

        return tuple(slices)

    def _protection_scale_map(
        self,
        teacher_foreground_mask: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
        consensus_core_mask: torch.Tensor,
    ) -> torch.Tensor:
        """返回每个前景点相对于普通丢弃概率的缩放。"""
        scale = torch.ones(
            teacher_foreground_mask.shape,
            dtype=torch.float32,
        )
        scale[consensus_boundary_mask] = torch.minimum(
            scale[consensus_boundary_mask],
            torch.tensor(
                self.strong_config.consensus_boundary_dropout_scale,
                dtype=scale.dtype,
            ),
        )
        scale[intersection_hard_mask] = torch.minimum(
            scale[intersection_hard_mask],
            torch.tensor(
                self.strong_config.intersection_hard_dropout_scale,
                dtype=scale.dtype,
            ),
        )
        scale[consensus_core_mask] = torch.minimum(
            scale[consensus_core_mask],
            torch.tensor(
                self.strong_config.consensus_core_dropout_scale,
                dtype=scale.dtype,
            ),
        )
        return scale

    def _structure_aware_block_mask(
        self,
        block_mask: torch.Tensor,
        teacher_foreground_mask: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """把几何块约束到一个随机A/B联合实例的局部片段。"""
        foreground_block = block_mask & teacher_foreground_mask
        if not self.strong_config.structure_aware_block_dropout:
            return foreground_block

        dual_valid = (
            foreground_block
            & (pseudo_a > 0)
            & (pseudo_b > 0)
        )
        candidates = torch.nonzero(
            dual_valid,
            as_tuple=False,
        )
        if candidates.numel() == 0:
            return foreground_block

        selected = int(
            torch.randint(
                low=0,
                high=candidates.shape[0],
                size=(1,),
                generator=generator,
            ).item()
        )
        coordinate = tuple(
            int(value)
            for value in candidates[selected].tolist()
        )
        label_a = pseudo_a[coordinate]
        label_b = pseudo_b[coordinate]
        return (
            foreground_block
            & (pseudo_a == label_a)
            & (pseudo_b == label_b)
        )

    def _limit_core_group_block_dropout(
        self,
        block_dropout_mask: torch.Tensor,
        consensus_core_mask: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """限制一次块增强对任一严格核心联合实例的破坏。"""
        maximum_fraction = (
            self.strong_config.max_core_group_block_dropout_fraction
        )
        if maximum_fraction >= 1.0:
            return block_dropout_mask

        core_valid = (
            consensus_core_mask
            & (pseudo_a > 0)
            & (pseudo_b > 0)
        )
        affected_core = core_valid & block_dropout_mask
        joint_labels = torch.stack(
            (
                pseudo_a[affected_core],
                pseudo_b[affected_core],
            ),
            dim=1,
        )
        if joint_labels.numel() == 0:
            return block_dropout_mask

        limited = block_dropout_mask.clone()
        for labels in torch.unique(joint_labels, dim=0):
            group = (
                core_valid
                & (pseudo_a == labels[0])
                & (pseudo_b == labels[1])
            )
            proposed = torch.nonzero(
                limited & group,
                as_tuple=False,
            )
            group_count = int(group.sum().item())
            maximum_drop = int(
                group_count * maximum_fraction
            )
            if proposed.shape[0] <= maximum_drop:
                continue

            order = torch.randperm(
                proposed.shape[0],
                generator=generator,
            )
            restore = proposed[order[maximum_drop:]]
            limited[
                restore[:, 0],
                restore[:, 1],
                restore[:, 2],
            ] = False

        return limited

    def _make_student_view(
        self,
        teacher_input: torch.Tensor,
        teacher_foreground_mask: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
        consensus_core_mask: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        generator: torch.Generator,
        point_dropout_max: float,
        block_dropout_probability: float,
        foreground_noise_std: float,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        float,
        float,
        float,
        float,
    ]:
        """
        在 Teacher 视图基础上生成 Student 强增强视图。

        teacher_input:
            [1,D,H,W]

        teacher_foreground_mask:
            [D,H,W]

        consensus_boundary_mask:
            [D,H,W]，仅标记 A/B 都认可的实例边界端点
        """
        spatial_tensors = (
            consensus_boundary_mask,
            intersection_hard_mask,
            consensus_core_mask,
            pseudo_a,
            pseudo_b,
        )
        if any(
            tensor.shape != teacher_foreground_mask.shape
            for tensor in spatial_tensors
        ):
            raise ValueError("强增强辅助掩膜/标签与Teacher前景形状不一致")

        consensus_boundary_mask = (
            consensus_boundary_mask.bool()
            & teacher_foreground_mask
        )
        intersection_hard_mask = (
            intersection_hard_mask.bool()
            & teacher_foreground_mask
        )
        consensus_core_mask = (
            consensus_core_mask.bool()
            & teacher_foreground_mask
        )
        protection_scale = self._protection_scale_map(
            teacher_foreground_mask=teacher_foreground_mask,
            consensus_boundary_mask=consensus_boundary_mask,
            intersection_hard_mask=intersection_hard_mask,
            consensus_core_mask=consensus_core_mask,
        )
        retained_mask = teacher_foreground_mask.clone()

        foreground_count = int(
            teacher_foreground_mask.sum().item()
        )

        # ----------------------------------------------
        # 1. 随机前景点丢失
        # ----------------------------------------------
        dropout_rate = (
            self._random_float(generator)
            * point_dropout_max
        )

        if foreground_count > 0 and dropout_rate > 0.0:
            random_map = torch.rand(
                teacher_foreground_mask.shape,
                generator=generator,
            )

            dropout_probability = (
                protection_scale * dropout_rate
            )

            point_dropout_mask = (
                teacher_foreground_mask
                & (random_map < dropout_probability)
            )

            retained_mask[
                point_dropout_mask
            ] = False

        # ----------------------------------------------
        # 2. 随机块状缺失
        # ----------------------------------------------
        use_block_dropout = (
            self._random_float(generator)
            < block_dropout_probability
        )

        if foreground_count > 0 and use_block_dropout:
            block_slices = self._sample_block_slices(
                spatial_shape=teacher_foreground_mask.shape,
                generator=generator,
            )

            block_mask = torch.zeros_like(
                teacher_foreground_mask,
                dtype=torch.bool,
            )
            block_mask[block_slices] = True
            block_mask = self._structure_aware_block_mask(
                block_mask=block_mask,
                teacher_foreground_mask=teacher_foreground_mask,
                pseudo_a=pseudo_a,
                pseudo_b=pseudo_b,
                generator=generator,
            )
            block_random = torch.rand(
                teacher_foreground_mask.shape,
                generator=generator,
            )
            block_dropout_mask = (
                block_mask
                & (block_random < protection_scale)
            )
            block_dropout_mask = self._limit_core_group_block_dropout(
                block_dropout_mask=block_dropout_mask,
                consensus_core_mask=consensus_core_mask,
                pseudo_a=pseudo_a,
                pseudo_b=pseudo_b,
                generator=generator,
            )

            retained_mask[block_dropout_mask] = False

        # ----------------------------------------------
        # 3. 保留前景上的轻微数值扰动
        # ----------------------------------------------
        if foreground_noise_std > 0:
            noise = torch.randn(
                teacher_input.shape,
                generator=generator,
                dtype=teacher_input.dtype,
            )

            noise = (
                noise
                * foreground_noise_std
            )

            student_values = torch.clamp(
                teacher_input + noise,
                min=0.0,
                max=1.0,
            )
        else:
            student_values = teacher_input.clone()

        student_input = (
            student_values
            * retained_mask.unsqueeze(0).to(
                dtype=teacher_input.dtype
            )
        )

        retained_count = int(
            retained_mask.sum().item()
        )

        if foreground_count > 0:
            actual_dropout_fraction = (
                1.0
                - retained_count / foreground_count
            )
        else:
            actual_dropout_fraction = 0.0

        def dropout_fraction_for(mask: torch.Tensor) -> float:
            count = int(mask.sum().item())
            if count <= 0:
                return 0.0
            retained = int((retained_mask & mask).sum().item())
            return 1.0 - retained / count

        boundary_dropout_fraction = dropout_fraction_for(
            consensus_boundary_mask
        )
        intersection_dropout_fraction = dropout_fraction_for(
            intersection_hard_mask
        )
        core_dropout_fraction = dropout_fraction_for(
            consensus_core_mask
        )

        return (
            student_input,
            retained_mask,
            actual_dropout_fraction,
            boundary_dropout_fraction,
            intersection_dropout_fraction,
            core_dropout_fraction,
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
                "sample_id 数量与 batch_size 不一致："
                f"{len(result)} != {batch_size}"
            )

        return result

    def __call__(
        self,
        batch: Dict[str, Any],
        epoch: int,
    ) -> Dict[str, Any]:
        """
        对一个训练 batch 生成强弱增强视图。

        增强在 CPU 上完成，之后再由训练代码将结果送到 GPU。
        """
        required_keys = (
            "sample_id",
            "binary",
            "pseudo_a",
            "pseudo_b",
        )

        missing_keys = [
            key
            for key in required_keys
            if key not in batch
        ]

        if missing_keys:
            raise KeyError(
                f"训练 batch 缺少字段：{missing_keys}"
            )

        binary = batch["binary"]
        pseudo_a = batch["pseudo_a"]
        pseudo_b = batch["pseudo_b"]

        # 同时兼容单样本和 DataLoader batch。
        if binary.ndim == 4:
            binary = binary.unsqueeze(0)

        if pseudo_a.ndim == 3:
            pseudo_a = pseudo_a.unsqueeze(0)

        if pseudo_b.ndim == 3:
            pseudo_b = pseudo_b.unsqueeze(0)

        if binary.ndim != 5:
            raise ValueError(
                "binary 形状必须为 [B,1,D,H,W]"
            )

        if pseudo_a.ndim != 4 or pseudo_b.ndim != 4:
            raise ValueError(
                "pseudo_a/pseudo_b 形状必须为 [B,D,H,W]"
            )

        if binary.shape[1] != 1:
            raise ValueError(
                "binary 的通道数必须为 1"
            )

        batch_size = binary.shape[0]

        if (
            pseudo_a.shape[0] != batch_size
            or pseudo_b.shape[0] != batch_size
        ):
            raise ValueError(
                "binary、pseudo_a、pseudo_b 的 batch 大小不一致"
            )

        if (
            tuple(binary.shape[-3:])
            != tuple(pseudo_a.shape[-3:])
            or tuple(binary.shape[-3:])
            != tuple(pseudo_b.shape[-3:])
        ):
            raise ValueError(
                "binary、pseudo_a、pseudo_b 的空间尺寸不一致"
            )

        if len(set(binary.shape[-3:])) != 1:
            raise ValueError(
                "当前随机轴置换要求输入为立方体，例如 128×128×128"
            )

        if binary.device.type != "cpu":
            raise ValueError(
                "请先在 CPU 上执行增强，再把结果送入 GPU"
            )

        sample_ids = self._normalise_sample_ids(
            batch["sample_id"],
            batch_size,
        )

        teacher_inputs = []
        student_inputs = []
        transformed_a = []
        transformed_b = []

        foreground_masks = []
        student_foreground_masks = []
        common_foreground_masks = []
        consensus_boundary_masks = []
        intersection_hard_masks = []
        consensus_core_masks = []

        pseudo_a_valid_masks = []
        pseudo_b_valid_masks = []
        dual_source_valid_masks = []

        permutations_output = []
        flips_output = []
        dropout_fractions = []
        boundary_dropout_fractions = []
        intersection_dropout_fractions = []
        core_dropout_fractions = []

        strong_parameters = (
            self.strong_config.parameters_for_epoch(
                epoch
            )
        )

        for batch_index in range(batch_size):
            sample_id = sample_ids[batch_index]

            generator = torch.Generator()
            generator.manual_seed(
                self._seed_for_sample(
                    sample_id=sample_id,
                    epoch=epoch,
                )
            )

            spatial_transform = (
                self._sample_spatial_transform(generator)
            )

            original_binary = binary[batch_index]
            original_a = pseudo_a[batch_index]
            original_b = pseudo_b[batch_index]

            original_foreground = (
                original_binary[0] > 0.5
            )

            (
                original_consensus_boundary,
                original_intersection_hard,
            ) = build_dual_source_hard_masks(
                pseudo_a=original_a,
                pseudo_b=original_b,
                foreground_mask=original_foreground,
            )

            original_consensus_core = (
                self._strict_consensus_core(
                    sample_id=sample_id,
                    pseudo_a=original_a,
                    pseudo_b=original_b,
                    foreground_mask=original_foreground,
                )
            )

            teacher_input = spatial_transform.apply(
                original_binary
            )

            teacher_foreground = spatial_transform.apply(
                original_foreground
            ).bool()

            pseudo_a_transformed = spatial_transform.apply(
                original_a
            ).long()

            pseudo_b_transformed = spatial_transform.apply(
                original_b
            ).long()

            consensus_boundary = spatial_transform.apply(
                original_consensus_boundary
            ).bool()

            intersection_hard = spatial_transform.apply(
                original_intersection_hard
            ).bool()

            consensus_core = spatial_transform.apply(
                original_consensus_core
            ).bool()

            (
                student_input,
                student_foreground,
                dropout_fraction,
                boundary_dropout_fraction,
                intersection_dropout_fraction,
                core_dropout_fraction,
            ) = self._make_student_view(
                teacher_input=teacher_input,
                teacher_foreground_mask=teacher_foreground,
                consensus_boundary_mask=consensus_boundary,
                intersection_hard_mask=intersection_hard,
                consensus_core_mask=consensus_core,
                pseudo_a=pseudo_a_transformed,
                pseudo_b=pseudo_b_transformed,
                generator=generator,
                point_dropout_max=(
                    strong_parameters[
                        "point_dropout_max"
                    ]
                ),
                block_dropout_probability=(
                    strong_parameters[
                        "block_dropout_probability"
                    ]
                ),
                foreground_noise_std=(
                    strong_parameters[
                        "foreground_noise_std"
                    ]
                ),
            )

            # Teacher 和 Student 已处于相同空间坐标系。
            common_foreground = (
                teacher_foreground
                & student_foreground
            )

            pseudo_a_valid = (
                teacher_foreground
                & (pseudo_a_transformed > 0)
            )

            pseudo_b_valid = (
                teacher_foreground
                & (pseudo_b_transformed > 0)
            )

            dual_source_valid = (
                pseudo_a_valid
                & pseudo_b_valid
            )

            teacher_inputs.append(teacher_input)
            student_inputs.append(student_input)

            transformed_a.append(
                pseudo_a_transformed
            )
            transformed_b.append(
                pseudo_b_transformed
            )

            foreground_masks.append(
                teacher_foreground
            )
            student_foreground_masks.append(
                student_foreground
            )
            common_foreground_masks.append(
                common_foreground
            )
            consensus_boundary_masks.append(
                consensus_boundary
            )
            intersection_hard_masks.append(
                intersection_hard
            )
            consensus_core_masks.append(
                consensus_core
            )

            pseudo_a_valid_masks.append(
                pseudo_a_valid
            )
            pseudo_b_valid_masks.append(
                pseudo_b_valid
            )
            dual_source_valid_masks.append(
                dual_source_valid
            )

            permutations_output.append(
                spatial_transform.permutation
            )
            flips_output.append(
                spatial_transform.flips
            )
            dropout_fractions.append(
                dropout_fraction
            )
            boundary_dropout_fractions.append(
                boundary_dropout_fraction
            )
            intersection_dropout_fractions.append(
                intersection_dropout_fraction
            )
            core_dropout_fractions.append(
                core_dropout_fraction
            )

        return {
            "sample_id": sample_ids,
            "split": "train",

            "teacher_input": torch.stack(
                teacher_inputs,
                dim=0,
            ),

            "student_input": torch.stack(
                student_inputs,
                dim=0,
            ),

            "pseudo_a": torch.stack(
                transformed_a,
                dim=0,
            ),

            "pseudo_b": torch.stack(
                transformed_b,
                dim=0,
            ),

            "foreground_mask": torch.stack(
                foreground_masks,
                dim=0,
            ),

            "student_foreground_mask": torch.stack(
                student_foreground_masks,
                dim=0,
            ),

            "common_foreground_mask": torch.stack(
                common_foreground_masks,
                dim=0,
            ),

            "consensus_boundary_mask": torch.stack(
                consensus_boundary_masks,
                dim=0,
            ),

            "intersection_hard_mask": torch.stack(
                intersection_hard_masks,
                dim=0,
            ),

            "consensus_core_mask": torch.stack(
                consensus_core_masks,
                dim=0,
            ),

            "consensus_core_fraction": torch.tensor(
                [
                    float(mask.sum().item())
                    / max(
                        float(foreground.sum().item()),
                        1.0,
                    )
                    for mask, foreground in zip(
                        consensus_core_masks,
                        foreground_masks,
                    )
                ],
                dtype=torch.float32,
            ),

            "pseudo_a_valid_mask": torch.stack(
                pseudo_a_valid_masks,
                dim=0,
            ),

            "pseudo_b_valid_mask": torch.stack(
                pseudo_b_valid_masks,
                dim=0,
            ),

            "dual_source_valid_mask": torch.stack(
                dual_source_valid_masks,
                dim=0,
            ),

            "spatial_permutation": torch.tensor(
                permutations_output,
                dtype=torch.long,
            ),

            "spatial_flips": torch.tensor(
                flips_output,
                dtype=torch.bool,
            ),

            "dropout_fraction": torch.tensor(
                dropout_fractions,
                dtype=torch.float32,
            ),

            "consensus_boundary_dropout_fraction": torch.tensor(
                boundary_dropout_fractions,
                dtype=torch.float32,
            ),

            "consensus_boundary_dropout_scale": torch.full(
                (batch_size,),
                self.strong_config.consensus_boundary_dropout_scale,
                dtype=torch.float32,
            ),

            "intersection_hard_dropout_fraction": torch.tensor(
                intersection_dropout_fractions,
                dtype=torch.float32,
            ),

            "consensus_core_dropout_fraction": torch.tensor(
                core_dropout_fractions,
                dtype=torch.float32,
            ),

            "intersection_hard_dropout_scale": torch.full(
                (batch_size,),
                self.strong_config.intersection_hard_dropout_scale,
                dtype=torch.float32,
            ),

            "consensus_core_dropout_scale": torch.full(
                (batch_size,),
                self.strong_config.consensus_core_dropout_scale,
                dtype=torch.float32,
            ),

            "structure_aware_block_dropout": torch.full(
                (batch_size,),
                self.strong_config.structure_aware_block_dropout,
                dtype=torch.bool,
            ),

            "strong_point_dropout_max": torch.full(
                (batch_size,),
                strong_parameters[
                    "point_dropout_max"
                ],
                dtype=torch.float32,
            ),

            "strong_block_dropout_probability": torch.full(
                (batch_size,),
                strong_parameters[
                    "block_dropout_probability"
                ],
                dtype=torch.float32,
            ),

            "strong_foreground_noise_std": torch.full(
                (batch_size,),
                strong_parameters[
                    "foreground_noise_std"
                ],
                dtype=torch.float32,
            ),

            "strong_anneal_progress": torch.full(
                (batch_size,),
                strong_parameters[
                    "anneal_progress"
                ],
                dtype=torch.float32,
            ),

            "strong_ramp_progress": torch.full(
                (batch_size,),
                strong_parameters["ramp_progress"],
                dtype=torch.float32,
            ),
        }


def test_all_spatial_transforms() -> None:
    """检查所有 48 种空间变换都能被精确逆变换。"""
    reference = torch.arange(
        4 * 4 * 4,
        dtype=torch.long,
    ).reshape(4, 4, 4)

    transform_count = 0

    for permutation in SPATIAL_PERMUTATIONS:
        for flips in product(
            (False, True),
            repeat=3,
        ):
            transform = SpatialTransform3D(
                permutation=permutation,
                flips=flips,
            )

            transformed = transform.apply(reference)
            recovered = transform.invert(transformed)

            if not torch.equal(reference, recovered):
                raise AssertionError(
                    "空间变换无法精确恢复："
                    f"permutation={permutation}, "
                    f"flips={flips}"
                )

            transform_count += 1

    if transform_count != 48:
        raise AssertionError(
            f"应测试 48 种变换，实际测试 {transform_count}"
        )


def run_self_test() -> None:
    test_all_spatial_transforms()

    shape = (8, 8, 8)

    binary = torch.zeros(
        (1, 1) + shape,
        dtype=torch.float32,
    )
    binary[:, :, 1:7, 2:6, 2:6] = 1.0

    pseudo_a = torch.zeros(
        (1,) + shape,
        dtype=torch.long,
    )
    pseudo_a[:, 1:4, 2:6, 2:6] = 1
    pseudo_a[:, 4:7, 2:6, 2:6] = 2

    pseudo_b = torch.zeros(
        (1,) + shape,
        dtype=torch.long,
    )
    pseudo_b[:, 1:4, 2:6, 2:6] = 11
    pseudo_b[:, 4:7, 2:6, 2:6] = 27

    batch = {
        "sample_id": ["syn_0000"],
        "split": ["train"],
        "binary": binary,
        "pseudo_a": pseudo_a,
        "pseudo_b": pseudo_b,
    }

    augmentor = DSRTrainAugmentor(
        random_seed=2025
    )

    output_1 = augmentor(
        batch=batch,
        epoch=7,
    )

    output_2 = augmentor(
        batch=batch,
        epoch=7,
    )

    # 相同样本、相同 epoch 必须得到完全相同的增强。
    tensor_keys = (
        "teacher_input",
        "student_input",
        "pseudo_a",
        "pseudo_b",
        "foreground_mask",
        "student_foreground_mask",
        "common_foreground_mask",
        "consensus_boundary_mask",
        "intersection_hard_mask",
        "consensus_core_mask",
        "spatial_permutation",
        "spatial_flips",
        "dropout_fraction",
        "consensus_boundary_dropout_fraction",
        "consensus_boundary_dropout_scale",
        "intersection_hard_dropout_fraction",
        "consensus_core_dropout_fraction",
        "intersection_hard_dropout_scale",
        "consensus_core_dropout_scale",
        "structure_aware_block_dropout",
        "consensus_core_fraction",
        "strong_point_dropout_max",
        "strong_block_dropout_probability",
        "strong_foreground_noise_std",
        "strong_anneal_progress",
    )

    for key in tensor_keys:
        if not torch.equal(
            output_1[key],
            output_2[key],
        ):
            raise AssertionError(
                f"增强结果不可复现：{key}"
            )

    stable_start = augmentor(
        batch=batch,
        epoch=CFG.progressive_end_epoch + 1,
    )
    anneal_end = augmentor(
        batch=batch,
        epoch=CFG.stable_augmentation_anneal_end_epoch,
    )
    extended_end = augmentor(
        batch=batch,
        epoch=CFG.max_epochs,
    )

    if float(stable_start["strong_anneal_progress"][0]) != 0.0:
        raise AssertionError("stable 首轮增强不应提前减弱")

    if float(anneal_end["strong_anneal_progress"][0]) != 1.0:
        raise AssertionError("增强退火终点没有达到最终强度")

    if not torch.equal(
        anneal_end["strong_point_dropout_max"],
        extended_end["strong_point_dropout_max"],
    ):
        raise AssertionError("第201～220轮没有保持最低增强")

    permutation = tuple(
        int(value)
        for value in output_1[
            "spatial_permutation"
        ][0].tolist()
    )

    flips = tuple(
        bool(value)
        for value in output_1[
            "spatial_flips"
        ][0].tolist()
    )

    transform = SpatialTransform3D(
        permutation=permutation,
        flips=flips,
    )

    recovered_a = transform.invert(
        output_1["pseudo_a"][0]
    )

    recovered_b = transform.invert(
        output_1["pseudo_b"][0]
    )

    recovered_core = transform.invert(
        output_1["consensus_core_mask"][0]
    )

    if not torch.equal(recovered_a, pseudo_a[0]):
        raise AssertionError(
            "pseudo_a 无法恢复到原始坐标"
        )

    if not torch.equal(recovered_b, pseudo_b[0]):
        raise AssertionError(
            "pseudo_b 无法恢复到原始坐标"
        )

    expected_core = build_strict_consensus_core_mask(
        pseudo_a=pseudo_a[0],
        pseudo_b=pseudo_b[0],
        foreground_mask=(binary[0, 0] > 0.5),
    )
    if not torch.equal(
        recovered_core.bool(),
        expected_core.bool(),
    ):
        raise AssertionError("严格共识核心无法恢复到原始坐标")

    original_boundary, original_intersection = (
        build_dual_source_hard_masks(
            pseudo_a=pseudo_a[0],
            pseudo_b=pseudo_b[0],
            foreground_mask=(binary[0, 0] > 0.5),
        )
    )
    recovered_boundary = transform.invert(
        output_1["consensus_boundary_mask"][0]
    )
    recovered_intersection = transform.invert(
        output_1["intersection_hard_mask"][0]
    )

    if not torch.equal(recovered_boundary, original_boundary):
        raise AssertionError("共识边界掩膜没有同步空间变换")

    if not torch.equal(recovered_intersection, original_intersection):
        raise AssertionError("交叉困难掩膜没有同步空间变换")

    # 缩放为0时，共识边界必须同时免受点丢弃和块丢弃。
    protection_config = StrongAugmentConfig(
        point_dropout_max=0.90,
        block_dropout_probability=1.0,
        consensus_boundary_dropout_scale=0.0,
        consensus_core_dropout_scale=0.0,
        intersection_hard_dropout_scale=0.0,
    )
    protection_augmentor = DSRTrainAugmentor(
        random_seed=17,
        strong_config=protection_config,
    )
    protection_generator = torch.Generator().manual_seed(17)
    (
        _,
        protected_mask,
        _,
        protected_dropout,
        _,
        protected_core_dropout,
    ) = (
        protection_augmentor._make_student_view(
            teacher_input=binary[0],
            teacher_foreground_mask=(binary[0, 0] > 0.5),
            consensus_boundary_mask=original_boundary,
            intersection_hard_mask=original_intersection,
            consensus_core_mask=expected_core,
            pseudo_a=pseudo_a[0],
            pseudo_b=pseudo_b[0],
            generator=protection_generator,
            point_dropout_max=0.90,
            block_dropout_probability=1.0,
            foreground_noise_std=0.0,
        )
    )

    if not torch.all(protected_mask[original_boundary]):
        raise AssertionError("缩放为0时仍丢弃了共识边界点")

    if protected_dropout != 0.0:
        raise AssertionError("共识边界保护丢弃率统计错误")

    if not torch.all(protected_mask[expected_core]):
        raise AssertionError("缩放为0时仍丢弃了严格共识核心")

    if protected_core_dropout != 0.0:
        raise AssertionError("严格共识核心保护丢弃率统计错误")

    common_mask = output_1[
        "common_foreground_mask"
    ]

    teacher_mask = output_1[
        "foreground_mask"
    ]

    student_mask = output_1[
        "student_foreground_mask"
    ]

    if not torch.all(common_mask <= teacher_mask):
        raise AssertionError(
            "common mask 超出了 Teacher 前景"
        )

    if not torch.all(common_mask <= student_mask):
        raise AssertionError(
            "common mask 超出了 Student 前景"
        )

    outside_student_mask = (
        ~student_mask.unsqueeze(1)
    )

    if not torch.all(
        output_1["student_input"][
            outside_student_mask
        ] == 0
    ):
        raise AssertionError(
            "Student 丢失区域中仍存在非零输入"
        )

    ramped = StrongAugmentConfig(
        ramp_up_start_epoch=30,
        ramp_up_end_epoch=40,
        stable_anneal_start_epoch=81,
        stable_anneal_end_epoch=100,
    )
    ramped.validate()
    assert ramped.parameters_for_epoch(30)["ramp_progress"] == 0.0
    assert ramped.parameters_for_epoch(35)["ramp_progress"] == 0.5
    assert ramped.parameters_for_epoch(40)["ramp_progress"] == 1.0

    print("All 48 spatial transforms are invertible.")
    print("DSRTrainAugmentor self-test passed.")
    print(
        "spatial permutation:",
        permutation,
    )
    print(
        "spatial flips:",
        flips,
    )
    print(
        "actual dropout fraction:",
        float(
            output_1["dropout_fraction"][0]
        ),
    )
    print(
        "boundary dropout fraction:",
        float(
            output_1[
                "consensus_boundary_dropout_fraction"
            ][0]
        ),
    )
    print(
        "stable dropout schedule:",
        float(stable_start["strong_point_dropout_max"][0]),
        "->",
        float(anneal_end["strong_point_dropout_max"][0]),
    )
    print(
        "teacher foreground voxels:",
        int(teacher_mask.sum()),
    )
    print(
        "common foreground voxels:",
        int(common_mask.sum()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DSR-FIS 强弱增强自检程序"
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

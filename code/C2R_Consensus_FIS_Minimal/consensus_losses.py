from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from consensus_base import BASE_C2R_DIR
from consensus_config import CFG, ConsensusConfig
from consensus_pair_batch import (
    LOCAL_DIFFERENT_CROSSING,
    LOCAL_DIFFERENT_ORDINARY,
)
from c2r_losses import (
    C2RLossComputer,
    _masked_mean,
    _weighted_mean,
)
from c2r_model import C2ROutput, C2RUNet3Plus
from c2r_reuse import SparsePairBatch
from dsr_pair_sampler import (
    PAIR_LOCAL_DIFFERENT,
    PAIR_LOCAL_SAME,
    PAIR_LONG_DIFFERENT,
    PAIR_LONG_SAME,
)


SEED_CLASS_NAMES = (
    "local_same",
    "long_same",
    "local_crossing_different",
    "local_ordinary_different",
    "long_different",
)


@dataclass
class ConsensusLossOutput:
    total: torch.Tensor
    components: Dict[str, torch.Tensor]
    diagnostics: Dict[str, Union[float, torch.Tensor]]


def _dilate_mask(mask: torch.Tensor, steps: int) -> torch.Tensor:
    """3D体素掩膜的3x3x3膨胀；steps=0时原样返回。

    支持 [D,H,W] 与 [B,D,H,W] 两种形状，与调用侧传入的核心掩膜保持一致。
    """
    current = mask.bool()
    for _ in range(int(steps)):
        if current.ndim == 3:
            values = current.unsqueeze(0).unsqueeze(0).to(torch.float32)
            current = (
                F.max_pool3d(values, kernel_size=3, stride=1, padding=1)[0, 0]
                > 0.5
            )
        elif current.ndim == 4:
            values = current.unsqueeze(1).to(torch.float32)
            current = (
                F.max_pool3d(values, kernel_size=3, stride=1, padding=1)[:, 0]
                > 0.5
            )
        else:
            raise ValueError(
                f"边界核心掩膜必须是3D或4D张量，得到{tuple(current.shape)}"
            )
    return current


def _opposite_neighbour_pair_count(mask: torch.Tensor) -> torch.Tensor:
    """统计3x3x3内有多少组相反方向同时存在前景支撑（共13组）。

    与只看六邻接轴相比，这个定义也能识别斜向薄面中的双向延展，因而
    不会因为表面相对体素网格倾斜，就把正常表面内部误当作几何外缘。
    """
    squeeze = mask.ndim == 3
    current = mask.bool().unsqueeze(0) if squeeze else mask.bool()
    if current.ndim != 4:
        raise ValueError("双向邻域支撑要求[D,H,W]或[B,D,H,W]")
    depth, height, width = current.shape[-3:]
    padded = F.pad(current, (1, 1, 1, 1, 1, 1), value=False)
    count = torch.zeros_like(current, dtype=torch.float32)
    offsets = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dz, dy, dx) == (0, 0, 0):
                    continue
                # 每组相反方向只保留一个规范代表，共13组。
                first_nonzero = next(value for value in (dz, dy, dx) if value)
                if first_nonzero > 0:
                    offsets.append((dz, dy, dx))
    for dz, dy, dx in offsets:
        positive = padded[
            :,
            1 + dz : 1 + dz + depth,
            1 + dy : 1 + dy + height,
            1 + dx : 1 + dx + width,
        ]
        negative = padded[
            :,
            1 - dz : 1 - dz + depth,
            1 - dy : 1 - dy + height,
            1 - dx : 1 - dx + width,
        ]
        count += (positive & negative).to(count.dtype)
    return count[0] if squeeze else count


def _dual_source_crossing_axis_count(
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
) -> torch.Tensor:
    """统计A/B共同cannot-link出现于多少个不同六邻接轴，而不是边数。"""
    if pseudo_a.shape != pseudo_b.shape or pseudo_a.ndim != 4:
        raise ValueError("交叉轴计数要求形状一致的[B,D,H,W]标签")
    count = torch.zeros_like(pseudo_a, dtype=torch.float32)
    for axis in range(1, 4):
        left_slices = [slice(None)] * 4
        right_slices = [slice(None)] * 4
        left_slices[axis] = slice(0, -1)
        right_slices[axis] = slice(1, None)
        left, right = tuple(left_slices), tuple(right_slices)
        crossing = (
            (pseudo_a[left] > 0)
            & (pseudo_a[right] > 0)
            & (pseudo_a[left] != pseudo_a[right])
            & (pseudo_b[left] > 0)
            & (pseudo_b[right] > 0)
            & (pseudo_b[left] != pseudo_b[right])
        )
        axis_hit = torch.zeros_like(pseudo_a, dtype=torch.bool)
        axis_hit[left] |= crossing
        axis_hit[right] |= crossing
        count += axis_hit.to(count.dtype)
    return count


def _directional_geometry_boundary_mask(
    foreground_mask: torch.Tensor,
    maximum_foreground_neighbors: int,
    maximum_bidirectional_pairs: int,
) -> torch.Tensor:
    """用26邻域低密度和相反方向支撑共同识别稀疏端部。

    26邻域密度找稀疏位置，相反方向支撑排除仍在切平面内双向延展的
    普通薄面内部。该掩膜只排除边界负监督，不制造正标签。
    """
    foreground = foreground_mask.bool()
    if foreground.ndim != 4:
        raise ValueError("几何边界要求[B,D,H,W]前景掩膜")
    values = foreground.to(torch.float32).unsqueeze(1)
    neighbour_count_26 = (
        F.avg_pool3d(values, kernel_size=3, stride=1, padding=1) * 27.0
        - values
    )[:, 0]
    bidirectional_pairs = _opposite_neighbour_pair_count(foreground)
    return (
        foreground
        & (neighbour_count_26 <= float(maximum_foreground_neighbors) + 1e-4)
        & (bidirectional_pairs <= float(maximum_bidirectional_pairs))
    )


class ConsensusLossComputer(C2RLossComputer):
    """Strict Seed、direct embedding separation and static boundary losses.

    相对基类实现的三处收紧（证据与动机见 C2R_Consensus_FIS_优化说明.md）：
    * Seed五类关系（局部同/长程同/交叉异/普通异/长程异）分开归一化并使用
      各自的clean实测可靠度软目标，不再给所有负关系统一0.025；
    * 高可靠共识同实例关系内做损失尾部MeanTopK，保护连通瓶颈；
    * 边界监督限制在膨胀后的严格共识核心内，软标签0.85/0.10，并把共识
      边界两侧一小圈设为ignore，不再让核心外的A/B共同边界全权参与。
    """

    def __init__(self, config: ConsensusConfig = CFG) -> None:
        super().__init__(config)
        self.config = config

    # ------------------------------------------------------------------
    # Seed五类损失
    # ------------------------------------------------------------------

    def _seed_class_masks(
        self, pairs: SparsePairBatch
    ) -> Dict[str, torch.Tensor]:
        consensus = pairs.source_confidence > 0.5
        # 保留真实核心标记用于审计；消融时五类BCE、困难正对和Lsep
        # 一起使用全部A/B一致关系，不能只放开采样却在此静默过滤。
        core = (
            consensus & (pairs.core_pair_mask > 0.5)
            if self.config.seed_core_only else consensus
        )
        is_local_different = pairs.pair_type == PAIR_LOCAL_DIFFERENT
        kind = getattr(pairs, "local_different_kind", None)
        if kind is None:
            # 兼容未携带子类型标记的批次：全部按普通局部负对处理。
            crossing = torch.zeros_like(is_local_different)
        else:
            crossing = is_local_different & (
                kind.to(is_local_different.device) == LOCAL_DIFFERENT_CROSSING
            )
        return {
            "local_same": core & (pairs.pair_type == PAIR_LOCAL_SAME),
            "long_same": core & (pairs.pair_type == PAIR_LONG_SAME),
            "local_crossing_different": core & crossing,
            "local_ordinary_different": (
                core & is_local_different & (~crossing)
            ),
            "long_different": core & (pairs.pair_type == PAIR_LONG_DIFFERENT),
        }

    def _seed_class_reliability(self, name: str) -> float:
        config = self.config
        return {
            "local_same": config.seed_target_reliability_local_same,
            "long_same": config.seed_target_reliability_long_same,
            "local_crossing_different": (
                config.seed_target_reliability_local_crossing_different
            ),
            "local_ordinary_different": (
                config.seed_target_reliability_local_ordinary_different
            ),
            "long_different": config.seed_target_reliability_long_different,
        }[name]

    def _seed_class_weight(self, name: str) -> float:
        config = self.config
        return {
            "local_same": config.seed_class_weight_local_same,
            "long_same": config.seed_class_weight_long_same,
            "local_crossing_different": (
                config.seed_class_weight_local_crossing_different
            ),
            "local_ordinary_different": (
                config.seed_class_weight_local_ordinary_different
            ),
            "long_different": config.seed_class_weight_long_different,
        }[name]

    @staticmethod
    def _mean_top_k(
        values: torch.Tensor, weights: torch.Tensor, fraction: float
    ) -> torch.Tensor:
        """权重非零点对中损失最高的前fraction比例的均值（至少1个）。"""
        eligible = weights > 0
        count = int(eligible.sum().item())
        if count == 0:
            return values.sum() * 0.0
        top_k = max(1, int(math.ceil(float(fraction) * count)))
        # 哨兵必须用-inf：topk(largest=True)会优先选中+inf，导致均值变inf。
        masked = torch.where(
            eligible, values, torch.full_like(values, float("-inf"))
        )
        selected = torch.topk(
            masked, min(top_k, masked.numel()), largest=True
        ).indices
        # TopK只负责判定“哪些点最困难”；进入均值后仍保留增强可见性
        # 权重，避免双端均被遮挡的关系与完整可见关系贡献相同。
        return _weighted_mean(values[selected], weights[selected])

    def _consensus_seed_loss(
        self,
        epoch: int,
        logits: torch.Tensor,
        cosine: torch.Tensor,
        pairs: SparsePairBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """五类软目标Seed损失 + 直接作用于余弦的困难同实例尾部。

        软目标 target = 0.5 + reliability * (hard_target - 0.5)，可靠度取自
        40体对clean实测（local_strict_core_same 99.74%、long_strict_core_same
        98.23%、local_strict_crossing_diff 91.71%、local_strict_ordinary_diff
        87.40%、long_strict_core_different 99.42%）。类内独立归一化后按类权重
        合成：正侧两类权重合计1.0、负侧三类合计1.0，保持旧版
        _balanced_binary_mean 的正负等权结构。困难尾部只在高可靠共识同实例
        关系内挖掘——普通负关系的噪声不应通过尾部机制被放大。
        """
        config = self.config
        dtype = logits.dtype
        masks = self._seed_class_masks(pairs)
        visibility = pairs.visibility_weight.to(dtype)
        same_compactness = F.relu(config.seed_positive_cosine_margin - cosine.to(dtype))
        positive_total = logits.sum() * 0.0
        negative_total = logits.sum() * 0.0
        positive_weight_sum = 0.0
        negative_weight_sum = 0.0
        class_losses: Dict[str, torch.Tensor] = {}
        per_pair_weights = torch.zeros_like(logits)
        hard_same_losses = []
        for name in SEED_CLASS_NAMES:
            mask = masks[name]
            weights = mask.to(dtype) * visibility
            if float(weights.sum().detach()) <= 0.0:
                class_losses[name] = logits.sum() * 0.0
                continue
            reliability = float(self._seed_class_reliability(name))
            target = (
                0.5 + reliability * (pairs.source_target.to(dtype) - 0.5)
            ).detach()
            values = F.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            )
            mean = _weighted_mean(values, weights)
            class_losses[name] = mean.detach()
            class_weight = float(self._seed_class_weight(name))
            per_pair_weights = torch.where(
                mask, weights * class_weight, per_pair_weights
            )
            if name.endswith("same"):
                positive_total = positive_total + class_weight * mean
                positive_weight_sum += class_weight
                hard_same_losses.append(self._mean_top_k(
                    same_compactness,
                    weights,
                    config.seed_hard_same_top_fraction,
                ))
            else:
                negative_total = negative_total + class_weight * mean
                negative_weight_sum += class_weight
        positive_present = positive_weight_sum > 0.0
        negative_present = negative_weight_sum > 0.0
        present_sides = int(positive_present) + int(negative_present)
        if present_sides == 0:
            seed = logits.sum() * 0.0
        else:
            positive_balanced = (
                positive_total / positive_weight_sum
                if positive_present else logits.sum() * 0.0
            )
            negative_balanced = (
                negative_total / negative_weight_sum
                if negative_present else logits.sum() * 0.0
            )
            seed = (positive_balanced + negative_balanced) / float(present_sides)
        # 达到正间隔后困难项梯度归零；基础关系BCE仍然保留。
        hard_same = logits.sum() * 0.0
        if hard_same_losses:
            hard_same = torch.stack(hard_same_losses).mean()
        seed = seed + config.seed_hard_same_weight * hard_same
        return seed, per_pair_weights, class_losses, hard_same.detach()

    def _embedding_separation_loss(
        self, cosine: torch.Tensor, pairs: SparsePairBatch
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """用梯度有界的Huber间隔只分离严格共识交叉负对。"""
        masks = self._seed_class_masks(pairs)
        visibility = pairs.visibility_weight.to(cosine.dtype)
        margin = float(self.config.separation_cosine_margin)
        violation = F.relu(cosine - margin)
        penalty = F.smooth_l1_loss(
            violation,
            torch.zeros_like(violation),
            reduction="none",
            beta=margin,
        )
        zero = cosine.sum() * 0.0
        crossing_weights = (
            masks["local_crossing_different"].to(cosine.dtype) * visibility
        )
        separation_weights = crossing_weights
        long_weights = masks["long_different"].to(cosine.dtype) * visibility

        def active_fraction(weights: torch.Tensor) -> torch.Tensor:
            if float(weights.sum().detach()) <= 0.0:
                return zero.detach()
            return _weighted_mean(
                (cosine > margin).to(cosine.dtype), weights
            ).detach()

        crossing_active = active_fraction(crossing_weights)
        long_active = active_fraction(long_weights)
        if float(separation_weights.sum().detach()) <= 0.0:
            return zero, crossing_active, crossing_active, long_active
        separation = _weighted_mean(penalty, separation_weights)
        return (
            separation,
            active_fraction(separation_weights),
            crossing_active,
            long_active,
        )

    # ------------------------------------------------------------------
    # 核心受限 + 软标签的边界损失
    # ------------------------------------------------------------------

    def _consensus_boundary_targets(
        self,
        output: C2ROutput,
        foreground_mask: torch.Tensor,
        dual_source_valid_mask: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
        consensus_core_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (正权重, 负权重, 几何边界数, 交叉节点数, 被ignore的体素数)。

        相比基类 _static_boundary_targets 的三处收紧：
        1. 监督区域与膨胀 boundary_core_dilation 圈的严格共识核心相交。
           实测20个训练体：共识边界正体素只有78.7%落在核心内，膨胀1圈后
           恢复到96.5%，因此核心外约1/5的共同边界不再参与监督。
        2. 边界正体素乘以交叉方向置信度因子（方向数>=饱和值时为1），
           软目标 boundary_positive_target=0.85 替代硬标签1。
        3. 共识边界两侧 boundary_ignore_band 圈为不确定带：体素离散与
           伪标签边缘偏移使这里正负皆不可信，带内不充当负样本。
        """
        config = self.config
        logits = output.boundary_logits[:, 0]
        supervised = (
            foreground_mask.bool()
            & dual_source_valid_mask.bool()
            & (~intersection_hard_mask.bool())
        )
        if config.boundary_core_only:
            if consensus_core_mask is None:
                raise ValueError(
                    "boundary_core_only=True时必须提供consensus_core_mask"
                )
            supervised = supervised & _dilate_mask(
                consensus_core_mask, config.boundary_core_dilation
            )
        boundary = consensus_boundary_mask.bool()
        positive = supervised & boundary
        crossing_count = _dual_source_crossing_axis_count(pseudo_a, pseudo_b)
        saturation = float(config.boundary_crossing_saturation_directions)
        crossing_factor = (crossing_count / saturation).clamp(max=1.0)
        positive_weights = positive.to(logits.dtype) * crossing_factor
        geometry = _directional_geometry_boundary_mask(
            foreground_mask,
            config.binary_boundary_max_foreground_neighbors,
            config.geometry_boundary_max_bidirectional_pairs,
        )
        negative = supervised & (~boundary) & (~geometry)
        ignored = torch.zeros_like(positive)
        if config.boundary_ignore_band > 0:
            uncertain_band = _dilate_mask(boundary, config.boundary_ignore_band)
            ignored = negative & uncertain_band
            negative = negative & (~uncertain_band)
        negative_weights = negative.to(logits.dtype)
        crossing_junctions = ((crossing_count >= saturation) & positive).sum()
        return (
            positive_weights,
            negative_weights,
            geometry.sum(),
            crossing_junctions,
            ignored.sum().detach(),
        )

    def _consensus_boundary_loss(
        self,
        output: C2ROutput,
        foreground_mask: torch.Tensor,
        dual_source_valid_mask: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
        consensus_core_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        config = self.config
        (
            positive_weights,
            negative_weights,
            geometry_count,
            crossing_junctions,
            ignored_count,
        ) = self._consensus_boundary_targets(
            output,
            foreground_mask,
            dual_source_valid_mask,
            pseudo_a,
            pseudo_b,
            consensus_boundary_mask,
            intersection_hard_mask,
            consensus_core_mask,
        )
        logits = output.boundary_logits[:, 0]
        positive_values = F.binary_cross_entropy_with_logits(
            logits,
            torch.full_like(logits, float(config.boundary_positive_target)),
            reduction="none",
        )
        negative_values = F.binary_cross_entropy_with_logits(
            logits,
            torch.full_like(logits, float(config.boundary_negative_target)),
            reduction="none",
        )
        positive = _weighted_mean(positive_values, positive_weights)
        negative = _weighted_mean(negative_values, negative_weights)
        positive_present = (positive_weights.sum() > 0).to(logits.dtype)
        negative_present = (negative_weights.sum() > 0).to(logits.dtype)
        positive_coefficient = (
            float(config.boundary_positive_loss_weight) * positive_present
        )
        negative_coefficient = (
            float(config.boundary_negative_loss_weight) * negative_present
        )
        coefficient_sum = positive_coefficient + negative_coefficient
        loss = torch.where(
            coefficient_sum > 0,
            (positive * positive_coefficient + negative * negative_coefficient)
            / coefficient_sum.clamp_min(1e-6),
            logits.sum() * 0.0,
        )
        return (
            loss,
            geometry_count,
            crossing_junctions,
            (positive_weights > 0).sum().detach(),
            (negative_weights > 0).sum().detach(),
            ignored_count,
        )

    # ------------------------------------------------------------------
    # 总装
    # ------------------------------------------------------------------

    def __call__(
        self,
        epoch: int,
        model: C2RUNet3Plus,
        student_output: C2ROutput,
        pairs: SparsePairBatch,
        foreground_mask: torch.Tensor,
        dual_source_valid_mask: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
        consensus_core_mask: Optional[torch.Tensor] = None,
    ) -> ConsensusLossOutput:
        embedding_i, embedding_j = pairs.gather_embeddings(
            student_output.embedding
        )
        cosine = (embedding_i * embedding_j).sum(dim=-1).clamp(-1.0, 1.0)
        relation_logits = model.relation_logits(
            student_output, pairs, detach_boundary=True
        )
        seed, seed_weights, class_losses, hard_same = self._consensus_seed_loss(
            epoch, relation_logits, cosine, pairs
        )
        (
            separation,
            separation_active,
            separation_crossing_active,
            separation_long_active,
        ) = self._embedding_separation_loss(cosine, pairs)
        (
            boundary,
            geometry_count,
            crossing_count,
            boundary_positives,
            boundary_negatives,
            boundary_ignored,
        ) = self._consensus_boundary_loss(
            student_output,
            foreground_mask,
            dual_source_valid_mask,
            pseudo_a,
            pseudo_b,
            consensus_boundary_mask,
            intersection_hard_mask,
            consensus_core_mask,
        )
        weights = self.config.loss_weights(epoch)
        total = (
            weights["seed"] * seed
            + weights["boundary"] * boundary
            + weights["separation"] * separation
        )
        probability = torch.sigmoid(relation_logits).detach()
        consensus = pairs.source_confidence > 0.5
        same = consensus & (pairs.source_target > 0.5)
        different = consensus & (pairs.source_target < 0.5)
        cosine_for_log = cosine.detach().float()

        def cosine_statistics(mask: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            values = cosine_for_log[mask]
            if values.numel() == 0:
                zero = cosine_for_log.sum() * 0.0
                return zero, zero, zero, zero
            quantiles = torch.quantile(
                values,
                torch.tensor((0.1, 0.5, 0.9), device=values.device),
            )
            return values.mean(), quantiles[0], quantiles[1], quantiles[2]

        same_cosine = cosine_statistics(same)
        different_cosine = cosine_statistics(different)
        diagnostics: Dict[str, Union[float, torch.Tensor]] = {
            "seed_pairs": (seed_weights > 0).sum().detach(),
            "effective_seed_weight_sum": seed_weights.detach().sum(),
            "seed_same_probability": _masked_mean(
                probability, same
            ).detach(),
            "seed_different_probability": _masked_mean(
                probability, different
            ).detach(),
            "seed_same_cosine_mean": same_cosine[0],
            "seed_same_cosine_p10": same_cosine[1],
            "seed_same_cosine_p50": same_cosine[2],
            "seed_same_cosine_p90": same_cosine[3],
            "seed_different_cosine_mean": different_cosine[0],
            "seed_different_cosine_p10": different_cosine[1],
            "seed_different_cosine_p50": different_cosine[2],
            "seed_different_cosine_p90": different_cosine[3],
            "seed_hard_same_loss": hard_same,
            "separation_active_pair_fraction": separation_active,
            "separation_crossing_active_pair_fraction": (
                separation_crossing_active
            ),
            "separation_long_different_active_pair_fraction": (
                separation_long_active
            ),
            "geometry_boundary_voxels": geometry_count.detach(),
            "crossing_boundary_voxels": crossing_count.detach(),
            "boundary_positive_voxels": boundary_positives,
            "boundary_negative_voxels": boundary_negatives,
            "boundary_ignored_voxels": boundary_ignored,
            "relation_scale": model.relation_scale.detach(),
            "relation_bias": model.relation_bias.detach(),
            "boundary_penalty": model.boundary_penalty.detach(),
        }
        for name in SEED_CLASS_NAMES:
            diagnostics[f"seed_class_{name}_loss"] = class_losses[name]
            statistics = cosine_statistics(self._seed_class_masks(pairs)[name])
            for statistic, value in zip(("mean", "p10", "p50", "p90"), statistics):
                diagnostics[f"seed_class_{name}_cosine_{statistic}"] = value
        return ConsensusLossOutput(
            total=total,
            components={
                "seed": seed,
                "boundary": boundary,
                "separation": separation,
            },
            diagnostics=diagnostics,
        )


def run_self_test() -> None:
    shape = (16, 16, 16)
    config = CFG.with_updates(volume_shape=shape, use_amp=False)
    # 五类软目标必须与clean实测对齐：0.975 / 0.975 / 0.14 / 0.18 / 0.025。
    assert abs(
        0.5 + 0.5 * config.seed_target_reliability_local_same - 0.975
    ) < 1e-9
    assert abs(
        0.5 - 0.5 * config.seed_target_reliability_local_crossing_different
        - 0.14
    ) < 1e-9
    assert abs(
        0.5 - 0.5 * config.seed_target_reliability_local_ordinary_different
        - 0.18
    ) < 1e-9
    model = C2RUNet3Plus(config)
    binary = torch.zeros(1, 1, *shape)
    binary[:, :, 2:14, 3:7, 3:7] = 1.0
    binary[:, :, 2:14, 9:13, 9:13] = 1.0
    pseudo_a = torch.zeros(1, *shape, dtype=torch.long)
    pseudo_b = torch.zeros(1, *shape, dtype=torch.long)
    pseudo_a[:, 2:14, 3:7, 3:7] = 1
    pseudo_a[:, 2:14, 9:13, 9:13] = 2
    pseudo_b[:, 2:14, 3:7, 3:7] = 11
    pseudo_b[:, 2:14, 9:13, 9:13] = 27
    from c2r_reuse import DualSourcePairSampler
    sampler = DualSourcePairSampler(
        local_pair_count=32,
        consensus_boundary_pair_count=8,
        intersection_hard_pair_count=0,
        long_same_pair_count=16,
        long_different_pair_count=16,
        conflict_pair_count=0,
        random_seed=7,
    )
    pairs = sampler({
        "sample_id": ["syn_test"],
        "pseudo_a": pseudo_a,
        "pseudo_b": pseudo_b,
        "foreground_mask": binary[:, 0].bool(),
        "student_foreground_mask": binary[:, 0].bool(),
    }, epoch=1)
    output = model(binary)
    foreground = binary[:, 0].bool()
    core = foreground.clone()
    computer = ConsensusLossComputer(config)
    losses = computer(
        epoch=1,
        model=model,
        student_output=output,
        pairs=pairs,
        foreground_mask=foreground,
        dual_source_valid_mask=foreground,
        pseudo_a=pseudo_a,
        pseudo_b=pseudo_b,
        consensus_boundary_mask=torch.zeros_like(foreground),
        intersection_hard_mask=torch.zeros_like(foreground),
        consensus_core_mask=core,
    )
    assert set(losses.components) == {"seed", "boundary", "separation"}
    expected = (
        losses.components["seed"]
        + config.lambda_boundary * losses.components["boundary"]
        + config.lambda_separation * losses.components["separation"]
    )
    assert torch.allclose(losses.total, expected)
    for name in SEED_CLASS_NAMES:
        value = losses.diagnostics[f"seed_class_{name}_loss"]
        assert torch.isfinite(torch.as_tensor(value, dtype=torch.float32)), name
    assert torch.isfinite(losses.diagnostics["seed_hard_same_loss"])
    for relation in ("same", "different"):
        values = [
            losses.diagnostics[f"seed_{relation}_cosine_{statistic}"]
            for statistic in ("mean", "p10", "p50", "p90")
        ]
        assert all(torch.isfinite(value) for value in values)
        assert float(values[1]) <= float(values[2]) <= float(values[3])
    assert losses.total.backward is not None
    losses.total.backward()
    # 缺少核心掩膜时必须显式失败，而不是静默退回无核心限制。
    try:
        computer(
            epoch=1,
            model=model,
            student_output=output,
            pairs=pairs,
            foreground_mask=foreground,
            dual_source_valid_mask=foreground,
            pseudo_a=pseudo_a,
            pseudo_b=pseudo_b,
            consensus_boundary_mask=torch.zeros_like(foreground),
            intersection_hard_mask=torch.zeros_like(foreground),
            consensus_core_mask=None,
        )
        raised = False
    except ValueError:
        raised = True
    assert raised

    # 五类掩膜必须按 local_different_kind 正确拆分（含交叉/普通两种负对）。
    from consensus_pair_batch import ConsensusPairBatch
    pair_batch = ConsensusPairBatch(
        batch_index=torch.zeros(6, dtype=torch.long),
        index_i=torch.tensor([40, 60, 80, 100, 120, 140]),
        index_j=torch.tensor([41, 61, 81, 101, 121, 141]),
        relation_a=torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.float32),
        relation_b=torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.float32),
        source_target=torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.float32),
        source_confidence=torch.ones(6),
        core_pair_mask=torch.ones(6),
        visibility_weight=torch.tensor([0.1, 1, 1, 1, 1, 1]),
        visible_endpoint_count=torch.full((6,), 2),
        pair_type=torch.tensor([0, 2, 1, 1, 1, 3], dtype=torch.long),
        spatial_shape=shape,
        statistics=[{}],
        local_different_kind=torch.tensor([0, 0, 1, 0, 0, 0], dtype=torch.long),
    )
    masks = computer._seed_class_masks(pair_batch)
    assert int(masks["local_same"].sum()) == 1
    assert int(masks["long_same"].sum()) == 1
    assert int(masks["local_crossing_different"].sum()) == 1
    assert int(masks["local_ordinary_different"].sum()) == 2
    assert int(masks["long_different"].sum()) == 1
    # z=0时任意软目标的BCE均为ln(2)。正侧、负侧分别归一化后再等权
    # 平均，基础Seed应仍为ln(2)，而不是旧实现误除以5后的0.4*ln(2)。
    zero_logits = torch.zeros(6)
    normalized_seed, _, _, normalized_hard = computer._consensus_seed_loss(
        1, zero_logits, torch.zeros_like(zero_logits), pair_batch
    )
    log_two = torch.tensor(math.log(2.0))
    assert torch.allclose(normalized_hard, torch.tensor(config.seed_positive_cosine_margin), atol=1e-6)
    assert torch.allclose(
        normalized_seed,
        log_two + config.seed_hard_same_weight * config.seed_positive_cosine_margin,
        atol=1e-6,
    )
    # local/long分别Top-K再等权，不能让可见性权重较大的类别主导。
    _, _, _, balanced_hard = computer._consensus_seed_loss(
        1,
        zero_logits,
        torch.tensor([0.8, 0.2, 0.0, 0.0, 0.0, 0.0]),
        pair_batch,
    )
    assert torch.allclose(balanced_hard, torch.tensor(0.3), atol=1e-6)
    sufficient = torch.tensor([0.9, 0.9, 0., 0., 0., 0.], requires_grad=True)
    enough_loss, _, _, enough_hard = computer._consensus_seed_loss(
        1, zero_logits, sufficient, pair_batch
    )
    enough_loss.backward()
    assert float(enough_hard) == 0.0
    assert torch.equal(sufficient.grad, torch.zeros_like(sufficient))
    probe_cosine = torch.tensor([0.0, 0.0, 0.8, 0.9, 0.9, 0.1])
    separation, active, crossing_active, long_active = (
        computer._embedding_separation_loss(
        probe_cosine, pair_batch
        )
    )
    violation = 0.8 - config.separation_cosine_margin
    expected_separation = violation - 0.5 * config.separation_cosine_margin
    assert torch.allclose(
        separation, torch.tensor(expected_separation), atol=1e-6
    )
    assert torch.allclose(active, torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(crossing_active, torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(long_active, torch.tensor(0.0), atol=1e-6)
    # 困难尾部TopK筛选后必须继续保留可见性权重，不能把0.1可见关系
    # 与完整可见关系按相同权重平均。
    top_mean = computer._mean_top_k(
        torch.tensor([3.0, 1.0]), torch.tensor([0.1, 1.0]), 1.0
    )
    assert torch.allclose(top_mean, torch.tensor(1.3 / 1.1), atol=1e-6)

    # 几何外缘：平面内部即使26邻域计数不高，也有多个相反方向支撑；
    # 平面角点和单体素宽线段则会被排除出边界负监督。
    geometry_foreground = torch.zeros(1, 9, 9, 9, dtype=torch.bool)
    geometry_foreground[:, 4, 2:7, 2:7] = True
    geometry = _directional_geometry_boundary_mask(
        geometry_foreground, 12, config.geometry_boundary_max_bidirectional_pairs
    )
    assert not bool(geometry[0, 4, 4, 4])
    assert bool(geometry[0, 4, 2, 2])
    line_foreground = torch.zeros_like(geometry_foreground)
    line_foreground[:, 4, 4, 2:7] = True
    line_geometry = _directional_geometry_boundary_mask(
        line_foreground, 12, config.geometry_boundary_max_bidirectional_pairs
    )
    assert bool(line_geometry[0, 4, 4, 4])

    # 正边界权重按“发生共同cannot-link的不同坐标轴”计数。同一轴的
    # 正负两个邻居只能计为一个方向，避免把直边界误当成交叉结点。
    axis_a = torch.zeros(1, 5, 5, 5, dtype=torch.long)
    axis_b = torch.zeros_like(axis_a)
    axis_a[0, 2, 2, 2] = 1
    axis_b[0, 2, 2, 2] = 11
    axis_a[0, 2, 2, 1] = axis_a[0, 2, 2, 3] = 2
    axis_b[0, 2, 2, 1] = axis_b[0, 2, 2, 3] = 22
    axis_count = _dual_source_crossing_axis_count(axis_a, axis_b)
    assert float(axis_count[0, 2, 2, 2]) == 1.0
    axis_a[0, 2, 3, 2] = 3
    axis_b[0, 2, 3, 2] = 33
    axis_count = _dual_source_crossing_axis_count(axis_a, axis_b)
    assert float(axis_count[0, 2, 2, 2]) == 2.0
    late = computer(
        epoch=40,
        model=model,
        student_output=output,
        pairs=pair_batch,
        foreground_mask=foreground,
        dual_source_valid_mask=foreground,
        pseudo_a=pseudo_a,
        pseudo_b=pseudo_b,
        consensus_boundary_mask=torch.zeros_like(foreground),
        intersection_hard_mask=torch.zeros_like(foreground),
        consensus_core_mask=core,
    )
    assert torch.isfinite(late.total)
    assert torch.isfinite(late.components["separation"])
    assert torch.isfinite(late.diagnostics["seed_class_local_crossing_different_loss"])
    assert torch.isfinite(late.diagnostics["seed_class_local_ordinary_different_loss"])
    print("Consensus three-loss self-test passed.")
    print(
        "total = seed(5-class soft targets + cosine hard-same tail) "
        "+ 0.75 * boundary + 0.20 * embedding separation"
    )
    print(
        "seed class targets:",
        {name: round(
            0.5 + float(computer._seed_class_reliability(name))
            * (1.0 if name.endswith("same") else -1.0) * 0.5, 3
        ) for name in SEED_CLASS_NAMES},
    )


if __name__ == "__main__":
    run_self_test()

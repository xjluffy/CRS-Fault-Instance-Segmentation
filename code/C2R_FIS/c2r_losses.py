from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import numpy as np

from c2r_config import CFG, C2RConfig
from c2r_model import C2ROutput, C2RUNet3Plus
from c2r_reuse import SparsePairBatch


@dataclass
class C2RLossOutput:
    total: torch.Tensor
    components: Dict[str, torch.Tensor]
    diagnostics: Dict[str, Union[float, torch.Tensor]]


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    denominator = weights.sum()
    if values.numel() == 0:
        return values.sum() * 0.0
    weighted = (values * weights).sum() / denominator.clamp_min(1e-6)
    return torch.where(denominator > 0, weighted, values.sum() * 0.0)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _balanced_binary_mean(
    values: torch.Tensor,
    hard_targets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """正、负关系分别归一化，再对实际存在的类别等权平均。"""
    positive_weights = weights * (hard_targets > 0.5).to(weights.dtype)
    negative_weights = weights * (hard_targets < 0.5).to(weights.dtype)
    positive = _weighted_mean(values, positive_weights)
    negative = _weighted_mean(values, negative_weights)
    positive_present = (positive_weights.sum() > 0).to(values.dtype)
    negative_present = (negative_weights.sum() > 0).to(values.dtype)
    present = positive_present + negative_present
    return torch.where(
        present > 0,
        (positive * positive_present + negative * negative_present)
        / present.clamp_min(1.0),
        values.sum() * 0.0,
    )


def pair_visibility(
    visible_flat: torch.Tensor,
    batch_index: torch.Tensor,
    index_i: torch.Tensor,
    index_j: torch.Tensor,
    config: C2RConfig = CFG,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 (可见端点数, 三档可见性权重)，Seed 与 Region 两侧共用。

    可见性只取决于端点是否被当前前景覆盖，与点对来自静态采样还是区域
    记忆无关，因此两侧必须共用同一套映射，避免同一语义出现两份实现。
    """
    visible_count = (
        visible_flat[batch_index, index_i].long()
        + visible_flat[batch_index, index_j].long()
    )
    weights = torch.where(
        visible_count == 2,
        torch.ones_like(visible_count, dtype=torch.float32),
        torch.where(
            visible_count == 1,
            torch.full_like(
                visible_count,
                config.pair_one_visible_weight,
                dtype=torch.float32,
            ),
            torch.full_like(
                visible_count,
                config.pair_none_visible_weight,
                dtype=torch.float32,
            ),
        ),
    )
    return visible_count, weights


def _balanced_voxel_bce(
    logits: torch.Tensor,
    positive_weights: torch.Tensor,
    negative_weights: torch.Tensor,
) -> torch.Tensor:
    """正、负边界体素分别归一化，避免batch_size=1下类别比例震荡。"""
    positive = _weighted_mean(F.softplus(-logits), positive_weights)
    negative = _weighted_mean(F.softplus(logits), negative_weights)
    positive_present = (positive_weights.sum() > 0).to(logits.dtype)
    negative_present = (negative_weights.sum() > 0).to(logits.dtype)
    present = positive_present + negative_present
    return torch.where(
        present > 0,
        (positive * positive_present + negative * negative_present)
        / present.clamp_min(1.0),
        logits.sum() * 0.0,
    )


def _binary_geometry_boundary_mask(
    foreground_mask: torch.Tensor,
    maximum_foreground_neighbors: int,
) -> torch.Tensor:
    """用3x3x3背景暴露度找几何外缘；它只排除负样本，不制造正监督。"""
    foreground = foreground_mask.bool()
    values = foreground.to(torch.float32).unsqueeze(1)
    neighbor_count = (
        F.avg_pool3d(values, kernel_size=3, stride=1, padding=1) * 27.0
        - values
    )[:, 0]
    return foreground & (
        neighbor_count <= float(maximum_foreground_neighbors) + 1e-4
    )


def _crossing_direction_count(
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
) -> torch.Tensor:
    """统计每个体素6邻接中A/B共同判为跨实例接触的方向数。"""
    count = torch.zeros_like(pseudo_a, dtype=torch.float32)
    for axis in range(1, 4):
        left_slices = [slice(None)] * 4
        right_slices = [slice(None)] * 4
        left_slices[axis] = slice(0, -1)
        right_slices[axis] = slice(1, None)
        left = tuple(left_slices)
        right = tuple(right_slices)
        consensus_differ = (
            (pseudo_a[left] > 0)
            & (pseudo_a[right] > 0)
            & (pseudo_a[left] != pseudo_a[right])
            & (pseudo_b[left] > 0)
            & (pseudo_b[right] > 0)
            & (pseudo_b[left] != pseudo_b[right])
        ).to(torch.float32)
        count[left] += consensus_differ
        count[right] += consensus_differ
    return count


def _dual_source_cannot_link(
    pseudo_a_i: torch.Tensor,
    pseudo_a_j: torch.Tensor,
    pseudo_b_i: torch.Tensor,
    pseudo_b_j: torch.Tensor,
) -> torch.Tensor:
    """A/B都认为两点属于不同实例时，得到不可覆盖的负关系。"""
    dual_valid = (
        (pseudo_a_i > 0) & (pseudo_a_j > 0)
        & (pseudo_b_i > 0) & (pseudo_b_j > 0)
    )
    return dual_valid & (pseudo_a_i != pseudo_a_j) & (pseudo_b_i != pseudo_b_j)


def _dual_source_relation_conflict(
    pseudo_a_i: torch.Tensor,
    pseudo_a_j: torch.Tensor,
    pseudo_b_i: torch.Tensor,
    pseudo_b_j: torch.Tensor,
) -> torch.Tensor:
    """A/B对同一对点的same/different关系判断相反。"""
    dual_valid = (
        (pseudo_a_i > 0) & (pseudo_a_j > 0)
        & (pseudo_b_i > 0) & (pseudo_b_j > 0)
    )
    same_a = pseudo_a_i == pseudo_a_j
    same_b = pseudo_b_i == pseudo_b_j
    return dual_valid & torch.logical_xor(same_a, same_b)


def _evenly_limit(mask: torch.Tensor, maximum: int) -> torch.Tensor:
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    if indices.numel() <= maximum:
        return mask
    positions = torch.linspace(
        0, indices.numel() - 1, maximum, device=indices.device
    ).long()
    limited = torch.zeros_like(mask)
    limited[indices[positions]] = True
    return limited


def _balanced_pair_limit(
    valid: torch.Tensor,
    hard_targets: torch.Tensor,
    maximum: int,
) -> torch.Tensor:
    if maximum <= 0 or int(valid.sum().item()) <= maximum:
        return valid
    same = valid & (hard_targets > 0.5)
    different = valid & (hard_targets < 0.5)
    same_count = int(same.sum().item())
    different_count = int(different.sum().item())
    same_budget = min(same_count, maximum // 2)
    different_budget = min(different_count, maximum - same_budget)
    same_budget = min(same_count, maximum - different_budget)
    return _evenly_limit(same, same_budget) | _evenly_limit(
        different, different_budget
    )


class C2RLossComputer:
    """可靠共识打底，边界守住局部结构，区域记忆扩张监督。"""

    def __init__(self, config: C2RConfig = CFG):
        self.config = config

    @staticmethod
    def _gather_labels(
        labels: torch.Tensor,
        pairs: SparsePairBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = labels.reshape(labels.shape[0], -1)
        return (
            flat[pairs.batch_index, pairs.index_i],
            flat[pairs.batch_index, pairs.index_j],
        )

    def _seed_relation_loss(
        self,
        epoch: int,
        logits: torch.Tensor,
        pairs: SparsePairBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        consensus = pairs.source_confidence > 0.5
        core = consensus & (pairs.core_pair_mask > 0.5)
        noncore = consensus & (~core)

        core_target = 0.5 + self.config.seed_core_target_reliability * (
            pairs.source_target - 0.5
        )
        noncore_target = 0.5 + self.config.seed_noncore_target_reliability * (
            pairs.source_target - 0.5
        )
        core_weights = core.to(logits.dtype) * pairs.visibility_weight
        noncore_weights = noncore.to(logits.dtype) * pairs.visibility_weight
        if self.config.progressive_fraction(epoch) <= 0.0:
            noncore_weights = torch.zeros_like(noncore_weights)
        core_values = F.binary_cross_entropy_with_logits(
            logits, core_target, reduction="none"
        )
        noncore_values = F.binary_cross_entropy_with_logits(
            logits, noncore_target, reduction="none"
        )
        core_loss = _balanced_binary_mean(
            core_values, pairs.source_target, core_weights
        )
        noncore_loss = _balanced_binary_mean(
            noncore_values, pairs.source_target, noncore_weights
        )
        # 非核心关系已经在采样端按0.35*rho渐进筛选；损失端不重复缩放，
        # 否则其期望梯度会按(0.35*rho)^2增长，边缘知识进入得过慢。
        effective_weights = core_weights + noncore_weights
        return core_loss + noncore_loss, effective_weights

    def _static_boundary_targets(
        self,
        output: C2ROutput,
        foreground_mask: torch.Tensor,
        dual_source_valid_mask: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = output.boundary_logits[:, 0]
        source_supervised = (
            foreground_mask.bool()
            & dual_source_valid_mask.bool()
            & (~intersection_hard_mask.bool())
        )
        source_positive = source_supervised & consensus_boundary_mask.bool()
        geometry_boundary = _binary_geometry_boundary_mask(
            foreground_mask,
            self.config.binary_boundary_max_foreground_neighbors,
        )
        positive_weights = source_positive.to(logits.dtype)
        negative_weights = (
            source_supervised
            & (~consensus_boundary_mask.bool())
            & (~geometry_boundary)
        ).to(logits.dtype)
        return positive_weights, negative_weights, geometry_boundary.sum()

    def _static_boundary_loss(
        self,
        output: C2ROutput,
        foreground_mask: torch.Tensor,
        dual_source_valid_mask: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        positive, negative, geometry_count = self._static_boundary_targets(
            output,
            foreground_mask,
            dual_source_valid_mask,
            consensus_boundary_mask,
            intersection_hard_mask,
        )
        return (
            _balanced_voxel_bce(output.boundary_logits[:, 0], positive, negative),
            geometry_count,
        )

    @staticmethod
    def _region_boundary_targets(
        output: C2ROutput,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        region_labels: torch.Tensor,
        region_confidence: torch.Tensor,
        region_kind: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """从已审计区域状态生成边界正、负和未知三态监督。"""
        logits = output.boundary_logits[:, 0]
        positive_weights = torch.zeros_like(logits)
        negative_weights = torch.zeros_like(logits)
        unknown_different = torch.zeros_like(logits, dtype=torch.bool)

        for axis in range(1, 4):
            left_slices = [slice(None)] * 4
            right_slices = [slice(None)] * 4
            left_slices[axis] = slice(0, -1)
            right_slices[axis] = slice(1, None)
            left = tuple(left_slices)
            right = tuple(right_slices)

            left_region = region_labels[left]
            right_region = region_labels[right]
            resolved = (left_region > 0) & (right_region > 0)
            same_region = resolved & (left_region == right_region)
            different_region = resolved & (~same_region)
            source_cannot_link = _dual_source_cannot_link(
                pseudo_a[left], pseudo_a[right], pseudo_b[left], pseudo_b[right]
            )
            audited_new_instance = (
                (region_kind[left] == 2) | (region_kind[right] == 2)
            )
            audited_different = source_cannot_link | (
                different_region & audited_new_instance
            )
            unaudited_different = different_region & (~audited_different)
            pair_confidence = torch.minimum(
                region_confidence[left], region_confidence[right]
            ).to(logits.dtype)
            positive_edge_weight = torch.where(
                source_cannot_link,
                torch.ones_like(pair_confidence),
                pair_confidence * audited_different.to(logits.dtype),
            )
            reliable_same_region = same_region & (~source_cannot_link)
            negative_edge_weight = (
                pair_confidence * reliable_same_region.to(logits.dtype)
            )

            positive_weights[left] = torch.maximum(
                positive_weights[left], positive_edge_weight
            )
            positive_weights[right] = torch.maximum(
                positive_weights[right], positive_edge_weight
            )
            negative_weights[left] = torch.maximum(
                negative_weights[left], negative_edge_weight
            )
            negative_weights[right] = torch.maximum(
                negative_weights[right], negative_edge_weight
            )
            unknown_different[left] |= unaudited_different
            unknown_different[right] |= unaudited_different

        negative_weights = torch.where(
            (positive_weights > 0) | unknown_different,
            torch.zeros_like(negative_weights),
            negative_weights,
        )
        return positive_weights, negative_weights, unknown_different

    def _boundary_targets(
        self,
        epoch: int,
        output: C2ROutput,
        foreground_mask: torch.Tensor,
        dual_source_valid_mask: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
        region_labels: Optional[torch.Tensor],
        region_confidence: Optional[torch.Tensor],
        region_kind: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        static_positive, static_negative, geometry_count = (
            self._static_boundary_targets(
                output,
                foreground_mask,
                dual_source_valid_mask,
                consensus_boundary_mask,
                intersection_hard_mask,
            )
        )
        crossing_count = _crossing_direction_count(pseudo_a, pseudo_b)
        saturation = float(self.config.boundary_crossing_saturation_directions)
        crossing_factor = (crossing_count / saturation).clamp(max=1.0)
        static_positive = static_positive * crossing_factor
        crossing_junctions = (
            (crossing_count >= saturation) & (static_positive > 0)
        ).sum()
        if (
            region_labels is None
            or region_confidence is None
            or region_kind is None
        ):
            return (
                static_positive,
                static_negative,
                geometry_count,
                crossing_junctions,
            )

        dynamic_positive, dynamic_negative, dynamic_unknown = (
            self._region_boundary_targets(
                output,
                pseudo_a,
                pseudo_b,
                region_labels,
                region_confidence,
                region_kind,
            )
        )
        zero = torch.zeros_like(static_positive)
        static_positive = torch.where(
            (dynamic_negative > 0) | dynamic_unknown, zero, static_positive
        )
        static_negative = torch.where(
            (dynamic_positive > 0) | dynamic_unknown, zero, static_negative
        )
        progress = self.config.progressive_fraction(epoch)
        positive = torch.maximum(static_positive, progress * dynamic_positive)
        negative = torch.maximum(static_negative, progress * dynamic_negative)
        negative = torch.where(positive > 0, torch.zeros_like(negative), negative)
        return positive, negative, geometry_count, crossing_junctions

    def _boundary_loss(
        self,
        epoch: int,
        output: C2ROutput,
        foreground_mask: torch.Tensor,
        dual_source_valid_mask: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        consensus_boundary_mask: torch.Tensor,
        intersection_hard_mask: torch.Tensor,
        region_labels: Optional[torch.Tensor],
        region_confidence: Optional[torch.Tensor],
        region_kind: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        positive, negative, geometry_count, crossing_junctions = (
            self._boundary_targets(
                epoch,
                output,
                foreground_mask,
                dual_source_valid_mask,
                pseudo_a,
                pseudo_b,
                consensus_boundary_mask,
                intersection_hard_mask,
                region_labels,
                region_confidence,
                region_kind,
            )
        )
        return (
            _balanced_voxel_bce(
                output.boundary_logits[:, 0], positive, negative
            ),
            geometry_count,
            crossing_junctions,
        )

    def _region_transitivity_loss(
        self,
        epoch: int,
        model: C2RUNet3Plus,
        output: C2ROutput,
        region_labels: torch.Tensor,
        region_confidence: torch.Tensor,
        student_visible_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """在同一区域内约束关系传递性，仍属于 L_region 内部正则。

        若 p(a,b) 与 p(b,c) 均高，则 p(a,c) 不应明显更低。只使用区域
        记忆中已成熟且强增强后仍可见的三点，避免从隐藏端点制造梯度。
        """
        zero = output.embedding.sum() * 0.0
        if self.config.region_transitivity_weight <= 0.0:
            return zero, torch.zeros((), device=output.embedding.device)
        labels_flat = region_labels.reshape(region_labels.shape[0], -1)
        confidence_flat = region_confidence.reshape(
            region_confidence.shape[0], -1
        )
        visible_flat = student_visible_mask.reshape(
            student_visible_mask.shape[0], -1
        ).bool()
        groups = []
        for batch_index in range(labels_flat.shape[0]):
            for region_id in torch.unique(labels_flat[batch_index]):
                if int(region_id.item()) <= 0:
                    continue
                nodes = torch.nonzero(
                    (labels_flat[batch_index] == region_id)
                    & (confidence_flat[batch_index] > 0)
                    & visible_flat[batch_index],
                    as_tuple=False,
                ).flatten()
                if nodes.numel() >= 3:
                    groups.append((batch_index, nodes))
        if not groups:
            return zero, torch.zeros((), device=output.embedding.device)

        maximum = self.config.maximum_region_transitivity_triplets
        per_group = max(1, math.ceil(maximum / len(groups)))
        embedding_flat = output.embedding.permute(0, 2, 3, 4, 1).reshape(
            output.embedding.shape[0], -1, output.embedding.shape[1]
        )
        boundary_flat = torch.sigmoid(
            output.boundary_logits[:, 0].reshape(output.embedding.shape[0], -1)
        )
        violations = []
        weights = []
        remaining = maximum
        for group_index, (batch_index, nodes) in enumerate(groups):
            if remaining <= 0:
                break
            number = int(nodes.numel())
            count = min(per_group, number, remaining)
            sequence = torch.arange(count, device=nodes.device)
            offset = (epoch * 104729 + group_index * 1543) % number
            first = nodes[(sequence + offset) % number]
            second = nodes[(sequence + offset + max(number // 3, 1)) % number]
            third = nodes[(
                sequence + offset + max(2 * number // 3, 2)
            ) % number]
            distinct = (first != second) & (second != third) & (first != third)
            first, second, third = (
                first[distinct], second[distinct], third[distinct]
            )
            if first.numel() == 0:
                continue
            embedding_first = embedding_flat[batch_index, first]
            embedding_second = embedding_flat[batch_index, second]
            embedding_third = embedding_flat[batch_index, third]
            probability_ab = torch.sigmoid(model.relation_logits_from_nodes(
                embedding_first,
                embedding_second,
                boundary_flat[batch_index, first],
                boundary_flat[batch_index, second],
                detach_boundary=True,
            ))
            probability_bc = torch.sigmoid(model.relation_logits_from_nodes(
                embedding_second,
                embedding_third,
                boundary_flat[batch_index, second],
                boundary_flat[batch_index, third],
                detach_boundary=True,
            ))
            probability_ac = torch.sigmoid(model.relation_logits_from_nodes(
                embedding_first,
                embedding_third,
                boundary_flat[batch_index, first],
                boundary_flat[batch_index, third],
                detach_boundary=True,
            ))
            violations.append(torch.relu(
                torch.minimum(probability_ab, probability_bc) - probability_ac
            ).square())
            weights.append(torch.minimum(
                torch.minimum(
                    confidence_flat[batch_index, first],
                    confidence_flat[batch_index, second],
                ),
                confidence_flat[batch_index, third],
            ))
            remaining -= int(first.numel())
        if not violations:
            return zero, torch.zeros((), device=output.embedding.device)
        values = torch.cat(violations)
        triplet_weights = torch.cat(weights).to(values.dtype)
        return _weighted_mean(values, triplet_weights), (
            triplet_weights > 0
        ).sum()

    def _nearest_region_group_pairs(
        self,
        groups: list[torch.Tensor],
        spatial_shape: Tuple[int, int, int],
    ) -> list[Tuple[int, int]]:
        """只保留每个区域的若干重心近邻，避免枚举全部区域笛卡尔积。"""
        if len(groups) < 2:
            return []
        _, height, width = spatial_shape
        centroids = []
        for nodes in groups:
            coordinates = torch.stack((
                nodes // (height * width),
                (nodes % (height * width)) // width,
                nodes % width,
            ), dim=1).float()
            centroids.append(coordinates.mean(dim=0))
        centroid_tensor = torch.stack(centroids)
        distances = torch.cdist(centroid_tensor, centroid_tensor)
        distances.fill_diagonal_(float("inf"))
        neighbours = min(
            self.config.region_candidate_nearest_neighbors,
            len(groups) - 1,
        )
        nearest = torch.topk(
            distances, k=neighbours, largest=False, dim=1
        ).indices.detach().cpu().numpy()
        pairs = {
            (min(left, int(right)), max(left, int(right)))
            for left, values in enumerate(nearest)
            for right in values.tolist()
            if left != int(right)
        }
        return sorted(pairs)

    def _select_region_pool(
        self,
        valid: torch.Tensor,
        maximum: int,
        hardness: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
        epoch: int,
        batch_index: int,
        salt: int,
        endpoint_counts: Dict[int, int],
        already_selected: set[int],
    ) -> torch.Tensor:
        """以覆盖/困难/随机混合顺序选点，并限制单端点复用次数。"""
        output = torch.zeros_like(valid)
        if maximum <= 0:
            return output
        candidate_indices = torch.nonzero(valid, as_tuple=False).flatten()
        if candidate_indices.numel() == 0:
            return output
        candidate_np = candidate_indices.detach().cpu().numpy().astype(np.int64)
        left_np = left[candidate_indices].detach().cpu().numpy().astype(np.int64)
        right_np = right[candidate_indices].detach().cpu().numpy().astype(np.int64)
        hardness_np = hardness[candidate_indices].detach().float().cpu().numpy()
        endpoints = np.concatenate((left_np, right_np))
        unique, counts = np.unique(endpoints, return_counts=True)
        frequency = dict(zip(unique.tolist(), counts.tolist()))
        coverage_score = np.asarray([
            1.0 / (frequency[int(a)] + frequency[int(b)])
            for a, b in zip(left_np, right_np)
        ])
        coverage_order = candidate_np[np.argsort(-coverage_score, kind="stable")]
        hard_order = candidate_np[np.argsort(-hardness_np, kind="stable")]
        random_score = (
            candidate_np.astype(np.uint64) * np.uint64(0x9E3779B1)
            + np.uint64(epoch * 0x85EBCA77)
            + np.uint64(batch_index * 0xC2B2AE3D)
            + np.uint64(salt * 0x27D4EB2F)
        )
        random_order = candidate_np[np.argsort(random_score, kind="stable")]
        requested = (
            int(round(maximum * self.config.region_coverage_sampling_fraction)),
            int(round(maximum * self.config.region_hard_sampling_fraction)),
        )
        requested = (requested[0], min(requested[1], maximum - requested[0]))
        requested_random = maximum - requested[0] - requested[1]
        index_to_endpoints = {
            int(index): (int(a), int(b))
            for index, a, b in zip(candidate_np, left_np, right_np)
        }
        selected: list[int] = []

        def consume(order: np.ndarray, target: int) -> None:
            if target <= 0:
                return
            before = len(selected)
            for raw_index in order.tolist():
                index = int(raw_index)
                if index in already_selected:
                    continue
                endpoint_i, endpoint_j = index_to_endpoints[index]
                cap = self.config.region_endpoint_maximum_reuse
                if (
                    endpoint_counts.get(endpoint_i, 0) >= cap
                    or endpoint_counts.get(endpoint_j, 0) >= cap
                ):
                    continue
                already_selected.add(index)
                selected.append(index)
                endpoint_counts[endpoint_i] = endpoint_counts.get(endpoint_i, 0) + 1
                endpoint_counts[endpoint_j] = endpoint_counts.get(endpoint_j, 0) + 1
                if len(selected) - before >= target:
                    break

        consume(coverage_order, requested[0])
        consume(hard_order, requested[1])
        consume(random_order, requested_random)
        if len(selected) < maximum:
            consume(hard_order, maximum - len(selected))
        if selected:
            output[torch.as_tensor(
                selected, dtype=torch.long, device=valid.device
            )] = True
        return output

    def _region_relation_loss(
        self,
        epoch: int,
        model: C2RUNet3Plus,
        output: C2ROutput,
        region_labels: torch.Tensor,
        region_confidence: torch.Tensor,
        region_kind: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        student_visible_mask: torch.Tensor,
        seed_pairs: SparsePairBatch,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        """优先采样Teacher已裁决的A/B冲突关系，再用稳定区域回放补足。

        A/B冲突只决定采样优先级；same/different目标始终来自经过持续确认
        的区域记忆。未经区域记忆裁决的原始冲突不会在此变成硬标签。
        """
        batch_indices = []
        left_indices = []
        right_indices = []
        targets = []
        confidences = []
        maximum = self.config.region_pair_count(epoch)
        device = output.embedding.device
        statistic_values = {
            "region_pair_budget": float(maximum),
            "region_conflict_candidate_pairs": 0.0,
            "region_conflict_pairs": 0.0,
            "region_conflict_positive_pairs": 0.0,
            "region_conflict_negative_pairs": 0.0,
            "region_conflict_budget_deferred_pairs": 0.0,
            "region_conflict_unique_endpoints": 0.0,
            "region_conflict_endpoint_coverage": 0.0,
            "region_replay_pairs": 0.0,
            "region_bottleneck_positive_pairs": 0.0,
            "region_replay_same_pairs": 0.0,
            "region_replay_different_pairs": 0.0,
            "region_unknown_conflict_pairs": 0.0,
            "region_duplicate_seed_pairs_rejected": 0.0,
            "region_unique_pair_endpoints": 0.0,
            "region_endpoint_coverage_fraction": 0.0,
            "region_maximum_endpoint_reuse": 0.0,
            "effective_region_weight_sum": 0.0,
        }
        ordinary_maximum = maximum
        labels_flat = region_labels.reshape(region_labels.shape[0], -1)
        confidence_flat = region_confidence.reshape(region_confidence.shape[0], -1)
        kind_flat = region_kind.reshape(region_kind.shape[0], -1)
        pseudo_a_flat = pseudo_a.reshape(pseudo_a.shape[0], -1)
        pseudo_b_flat = pseudo_b.reshape(pseudo_b.shape[0], -1)

        for batch_index in range(region_labels.shape[0]):
            resolved = torch.nonzero(
                (labels_flat[batch_index] > 0)
                & (confidence_flat[batch_index] > 0),
                as_tuple=False,
            ).flatten()
            if resolved.numel() < 2:
                continue
            resolved_labels = labels_flat[batch_index, resolved]
            order = torch.argsort(resolved_labels, stable=True)
            resolved = resolved[order]
            _, counts = torch.unique_consecutive(
                resolved_labels[order], return_counts=True
            )
            groups = list(torch.split(resolved, counts.tolist()))
            if not groups:
                continue

            same_parts = []
            same_confidence = []
            different_parts = []
            different_confidence = []
            # 先生成大于最终预算的候选池，再让A/B冲突关系优先进入预算。
            # 若先按普通same/different各截一半，稀少冲突关系常在截断前丢失。
            per_region = max(
                1, math.ceil(max(ordinary_maximum, 1) * 3 / len(groups))
            )
            for group_index, nodes in enumerate(groups):
                number = int(nodes.numel())
                if number < 2:
                    continue
                count = min(per_region, number * (number - 1))
                sequence = torch.arange(count, device=nodes.device)
                offset = (epoch * 104729 + group_index * 1543) % number
                left = nodes[(sequence + offset) % number]
                right = nodes[
                    (sequence + offset + max(number // 2, 1) + sequence // number)
                    % number
                ]
                source_cannot_link = _dual_source_cannot_link(
                    pseudo_a_flat[batch_index, left],
                    pseudo_a_flat[batch_index, right],
                    pseudo_b_flat[batch_index, left],
                    pseudo_b_flat[batch_index, right],
                )
                # 区域记忆若误合并A/B共同cannot-link，关系损失仍将其视为
                # different，而不是静默丢弃，保证双源证据始终优先于区域记忆。
                forced_left = left[source_cannot_link & (left != right)]
                forced_right = right[source_cannot_link & (left != right)]
                if forced_left.numel() > 0:
                    forced_pairs = torch.unique(
                        torch.sort(
                            torch.stack((forced_left, forced_right), dim=1), dim=1
                        ).values,
                        dim=0,
                    )
                    different_parts.append(forced_pairs)
                    different_confidence.append(torch.ones(
                        forced_pairs.shape[0], device=forced_pairs.device
                    ))
                valid = (left != right) & (~source_cannot_link)
                left, right = left[valid], right[valid]
                if left.numel() == 0:
                    continue
                same_pairs = torch.unique(
                    torch.sort(torch.stack((left, right), dim=1), dim=1).values,
                    dim=0,
                )
                left, right = same_pairs[:, 0], same_pairs[:, 1]
                same_parts.append(same_pairs)
                same_confidence.append(torch.minimum(
                    confidence_flat[batch_index, left],
                    confidence_flat[batch_index, right],
                ))
            group_pairs = self._nearest_region_group_pairs(
                groups,
                tuple(int(value) for value in region_labels.shape[-3:]),
            )
            per_group_pair = max(
                1,
                math.ceil(
                    max(ordinary_maximum, 1) * 6 / max(len(group_pairs), 1)
                ),
            )
            for pair_index, (left_group, right_group) in enumerate(group_pairs):
                left_nodes, right_nodes = groups[left_group], groups[right_group]
                left_count, right_count = int(left_nodes.numel()), int(right_nodes.numel())
                draw = min(
                    per_group_pair * 3,
                    left_count * right_count,
                )
                # 从笛卡尔积编号中无放回抽样，避免固定步长与区域大小
                # 存在公因数时只反复覆盖少数右端点。
                generator = np.random.default_rng(
                    self.config.random_seed
                    + epoch * 104729
                    + batch_index * 1543
                    + pair_index * 130363
                )
                flat_choices = generator.choice(
                    left_count * right_count,
                    size=draw,
                    replace=False,
                )
                flat_choices = torch.as_tensor(
                    flat_choices, dtype=torch.long, device=left_nodes.device
                )
                left = left_nodes[flat_choices // right_count]
                right = right_nodes[flat_choices % right_count]
                source_cannot_link = _dual_source_cannot_link(
                    pseudo_a_flat[batch_index, left],
                    pseudo_a_flat[batch_index, right],
                    pseudo_b_flat[batch_index, left],
                    pseudo_b_flat[batch_index, right],
                )
                audited_new = (
                    (kind_flat[batch_index, left] == 2)
                    | (kind_flat[batch_index, right] == 2)
                )
                source_conflict = _dual_source_relation_conflict(
                    pseudo_a_flat[batch_index, left],
                    pseudo_a_flat[batch_index, right],
                    pseudo_b_flat[batch_index, left],
                    pseudo_b_flat[batch_index, right],
                )
                valid = source_cannot_link | source_conflict | audited_new
                selected_cannot = source_cannot_link[valid]
                left, right = left[valid], right[valid]
                if left.numel() == 0:
                    continue
                different_parts.append(torch.stack((left, right), dim=1))
                pair_confidence = torch.minimum(
                    confidence_flat[batch_index, left],
                    confidence_flat[batch_index, right],
                )
                different_confidence.append(torch.where(
                    selected_cannot,
                    torch.ones_like(pair_confidence),
                    pair_confidence,
                ))
            candidate_pair_parts = []
            candidate_target_parts = []
            candidate_confidence_parts = []
            if same_parts:
                same_pairs = torch.cat(same_parts, dim=0)
                same_conf = torch.cat(same_confidence, dim=0)
                candidate_pair_parts.append(same_pairs)
                candidate_target_parts.append(torch.ones(
                    same_pairs.shape[0], device=same_pairs.device
                ))
                candidate_confidence_parts.append(same_conf)
            if different_parts:
                different_pairs = torch.cat(different_parts, dim=0)
                different_conf = torch.cat(different_confidence, dim=0)
                candidate_pair_parts.append(different_pairs)
                candidate_target_parts.append(torch.zeros(
                    different_pairs.shape[0], device=different_pairs.device
                ))
                candidate_confidence_parts.append(different_conf)
            if not candidate_pair_parts or ordinary_maximum <= 0:
                continue

            candidate_pairs = torch.cat(candidate_pair_parts, dim=0)
            candidate_targets = torch.cat(candidate_target_parts)
            candidate_confidence = torch.cat(candidate_confidence_parts)
            candidate_left = candidate_pairs[:, 0]
            candidate_right = candidate_pairs[:, 1]
            source_conflict = _dual_source_relation_conflict(
                pseudo_a_flat[batch_index, candidate_left],
                pseudo_a_flat[batch_index, candidate_right],
                pseudo_b_flat[batch_index, candidate_left],
                pseudo_b_flat[batch_index, candidate_right],
            )
            # Seed与Region去重：相同静态关系已经由L_seed监督时，不再浪费
            # Region预算重复计算。
            total_voxels = int(np.prod(region_labels.shape[-3:]))
            candidate_keys = candidate_left.long() * total_voxels + candidate_right.long()
            sample_seed_mask = seed_pairs.batch_index == batch_index
            if torch.any(sample_seed_mask):
                seed_left = torch.minimum(
                    seed_pairs.index_i[sample_seed_mask],
                    seed_pairs.index_j[sample_seed_mask],
                )
                seed_right = torch.maximum(
                    seed_pairs.index_i[sample_seed_mask],
                    seed_pairs.index_j[sample_seed_mask],
                )
                seed_keys = seed_left.long() * total_voxels + seed_right.long()
                duplicate_seed = torch.isin(candidate_keys, seed_keys)
            else:
                duplicate_seed = torch.zeros_like(source_conflict)

            embedding_flat = output.embedding.permute(0, 2, 3, 4, 1).reshape(
                output.embedding.shape[0], -1, output.embedding.shape[1]
            )
            boundary_flat = torch.sigmoid(
                output.boundary_logits[:, 0].reshape(output.embedding.shape[0], -1)
            )
            candidate_logits = model.relation_logits_from_nodes(
                embedding_flat[batch_index, candidate_left],
                embedding_flat[batch_index, candidate_right],
                boundary_flat[batch_index, candidate_left],
                boundary_flat[batch_index, candidate_right],
                detach_boundary=True,
            )
            candidate_probability = torch.sigmoid(candidate_logits).detach()
            hardness = torch.where(
                candidate_targets > 0.5,
                1.0 - candidate_probability,
                candidate_probability,
            )
            _, height, width = region_labels.shape[-3:]
            left_d = candidate_left // (height * width)
            right_d = candidate_right // (height * width)
            left_h = (candidate_left % (height * width)) // width
            right_h = (candidate_right % (height * width)) // width
            left_w = candidate_left % width
            right_w = candidate_right % width
            long_range = torch.maximum(
                torch.maximum((left_d - right_d).abs(), (left_h - right_h).abs()),
                (left_w - right_w).abs(),
            ) > self.config.local_radius

            positive = candidate_targets > 0.5
            negative = candidate_targets < 0.5
            unknown_conflict = (
                source_conflict & negative
                & (candidate_confidence < self.config.region_conflict_negative_min_confidence)
            )
            eligible = (~duplicate_seed) & (~unknown_conflict)
            pools = {
                "conflict_positive": eligible & source_conflict & positive,
                "conflict_negative": eligible & source_conflict & negative,
                "bottleneck_positive": (
                    eligible & (~source_conflict) & positive & long_range
                ),
                "replay_same": (
                    eligible & (~source_conflict) & positive & (~long_range)
                ),
                "replay_different": eligible & (~source_conflict) & negative,
            }
            fractions = self.config.region_sampling_fractions(
                self.config.stage(epoch) == "stable_refinement"
            )
            budgets = {
                name: int(round(ordinary_maximum * fraction))
                for name, fraction in fractions.items()
            }
            budget_error = ordinary_maximum - sum(budgets.values())
            budgets["replay_different"] += budget_error
            selected = torch.zeros_like(source_conflict)
            endpoint_counts: Dict[int, int] = {}
            selected_indices: set[int] = set()
            pool_selected: Dict[str, torch.Tensor] = {}
            for salt, name in enumerate((
                "conflict_positive", "conflict_negative",
                "bottleneck_positive", "replay_same", "replay_different",
            ), start=1):
                chosen = self._select_region_pool(
                    pools[name] & (~selected), budgets[name], hardness,
                    candidate_left, candidate_right, epoch, batch_index, salt,
                    endpoint_counts, selected_indices,
                )
                pool_selected[name] = chosen
                selected |= chosen
            remaining = ordinary_maximum - int(selected.sum().item())
            if remaining > 0:
                fallback = self._select_region_pool(
                    eligible & (~selected), remaining, hardness,
                    candidate_left, candidate_right, epoch, batch_index, 97,
                    endpoint_counts, selected_indices,
                )
                selected |= fallback
            if not torch.any(selected):
                continue

            selected_pairs = candidate_pairs[selected]
            selected_targets = candidate_targets[selected]
            selected_confidence = candidate_confidence[selected]
            selected_conflict_mask = source_conflict[selected]
            batch_indices.append(torch.full(
                (selected_pairs.shape[0],), batch_index,
                dtype=torch.long, device=selected_pairs.device,
            ))
            left_indices.append(selected_pairs[:, 0])
            right_indices.append(selected_pairs[:, 1])
            targets.append(selected_targets)
            confidences.append(selected_confidence)

            candidate_conflict_count = int(source_conflict.sum().item())
            selected_conflict_count = int(selected_conflict_mask.sum().item())
            candidate_conflict_endpoints = torch.unique(torch.cat((
                candidate_left[source_conflict],
                candidate_right[source_conflict],
            ))) if candidate_conflict_count else candidate_left[:0]
            selected_conflict_endpoints = torch.unique(torch.cat((
                selected_pairs[selected_conflict_mask, 0],
                selected_pairs[selected_conflict_mask, 1],
            ))) if selected_conflict_count else selected_pairs[:0, 0]
            statistic_values["region_conflict_candidate_pairs"] += float(
                candidate_conflict_count
            )
            statistic_values["region_conflict_pairs"] += float(
                selected_conflict_count
            )
            statistic_values["region_conflict_positive_pairs"] += float(
                (selected_conflict_mask & (selected_targets > 0.5)).sum().item()
            )
            statistic_values["region_conflict_negative_pairs"] += float(
                (selected_conflict_mask & (selected_targets < 0.5)).sum().item()
            )
            statistic_values["region_conflict_budget_deferred_pairs"] += float(
                max(candidate_conflict_count - selected_conflict_count, 0)
            )
            statistic_values["region_conflict_unique_endpoints"] += float(
                selected_conflict_endpoints.numel()
            )
            statistic_values["region_conflict_endpoint_coverage"] += float(
                selected_conflict_endpoints.numel()
                / max(int(candidate_conflict_endpoints.numel()), 1)
            )
            statistic_values["region_replay_pairs"] += float(
                selected_pairs.shape[0] - selected_conflict_count
            )
            statistic_values["region_bottleneck_positive_pairs"] += float(
                pool_selected["bottleneck_positive"].sum().item()
            )
            statistic_values["region_replay_same_pairs"] += float(
                pool_selected["replay_same"].sum().item()
            )
            statistic_values["region_replay_different_pairs"] += float(
                pool_selected["replay_different"].sum().item()
            )
            statistic_values["region_unknown_conflict_pairs"] += float(
                unknown_conflict.sum().item()
            )
            statistic_values["region_duplicate_seed_pairs_rejected"] += float(
                duplicate_seed.sum().item()
            )
            unique_selected_endpoints = torch.unique(torch.cat((
                selected_pairs[:, 0], selected_pairs[:, 1]
            )))
            candidate_endpoints = torch.unique(torch.cat((
                candidate_left[eligible], candidate_right[eligible]
            ))) if torch.any(eligible) else candidate_left[:0]
            statistic_values["region_unique_pair_endpoints"] += float(
                unique_selected_endpoints.numel()
            )
            statistic_values["region_endpoint_coverage_fraction"] += float(
                unique_selected_endpoints.numel()
                / max(int(candidate_endpoints.numel()), 1)
            )
            statistic_values["region_maximum_endpoint_reuse"] += float(
                max(endpoint_counts.values(), default=0)
            )

        if not batch_indices:
            zero = output.embedding.sum() * 0.0
            empty = torch.empty(0, device=device)
            return (
                zero, empty, empty, empty,
                {
                    key: torch.tensor(value, device=device)
                    for key, value in statistic_values.items()
                },
            )

        batch_index = torch.cat(batch_indices)
        index_i = torch.cat(left_indices)
        index_j = torch.cat(right_indices)
        hard_target = torch.cat(targets).to(output.embedding.dtype)
        pair_confidence = torch.cat(confidences).clamp(0.0, 1.0)
        embedding_flat = output.embedding.permute(0, 2, 3, 4, 1).reshape(
            output.embedding.shape[0], -1, output.embedding.shape[1]
        )
        boundary_flat = torch.sigmoid(
            output.boundary_logits[:, 0].reshape(output.embedding.shape[0], -1)
        )
        logits = model.relation_logits_from_nodes(
            embedding_flat[batch_index, index_i],
            embedding_flat[batch_index, index_j],
            boundary_flat[batch_index, index_i],
            boundary_flat[batch_index, index_j],
            detach_boundary=True,
        )
        visible_flat = student_visible_mask.reshape(student_visible_mask.shape[0], -1)
        # 复用与Seed侧完全相同的三档映射；不在此另行实现一份。
        _, visibility_weight = pair_visibility(
            visible_flat, batch_index, index_i, index_j, self.config
        )
        visibility_weight = visibility_weight.to(logits.dtype)
        weights = pair_confidence.to(logits.dtype) * visibility_weight
        statistic_values["effective_region_weight_sum"] = float(
            weights.detach().sum().item()
        )
        soft_target = 0.5 + pair_confidence.to(logits.dtype) * (
            hard_target - 0.5
        )
        values = F.binary_cross_entropy_with_logits(
            logits, soft_target, reduction="none"
        )
        return (
            _balanced_binary_mean(values, hard_target, weights),
            weights,
            hard_target,
            torch.sigmoid(logits).detach(),
            {
                key: torch.tensor(value, device=device)
                for key, value in statistic_values.items()
            },
        )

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
        student_visible_mask: torch.Tensor,
        region_labels: Optional[torch.Tensor],
        region_confidence: Optional[torch.Tensor],
        region_kind: Optional[torch.Tensor],
    ) -> C2RLossOutput:
        # Seed/Region读取边界概率，但不能绕过显式边界损失反向更新边界头。
        student_logits = model.relation_logits(
            student_output, pairs, detach_boundary=True
        )
        weights = self.config.loss_weights(epoch)
        zero = student_logits.sum() * 0.0
        seed, seed_weights = self._seed_relation_loss(epoch, student_logits, pairs)
        boundary, geometry_boundary_voxels, crossing_boundary_voxels = (
            self._boundary_loss(
                epoch,
                student_output,
                foreground_mask,
                dual_source_valid_mask,
                pseudo_a,
                pseudo_b,
                consensus_boundary_mask,
                intersection_hard_mask,
                region_labels,
                region_confidence,
                region_kind,
            )
        )
        if (
            region_labels is None
            or region_confidence is None
            or region_kind is None
        ):
            region_pair = zero
            region_transitivity = zero
            transitivity_triplets = torch.zeros(
                (), device=student_logits.device
            )
            region_weights = torch.empty(0, device=student_logits.device)
            region_targets = torch.empty(0, device=student_logits.device)
            region_probabilities = torch.empty(0, device=student_logits.device)
            region_sampling_diagnostics = {
                name: torch.zeros((), device=student_logits.device)
                for name in (
                    "region_pair_budget",
                    "region_conflict_candidate_pairs",
                    "region_conflict_pairs",
                    "region_conflict_positive_pairs",
                    "region_conflict_negative_pairs",
                    "region_conflict_budget_deferred_pairs",
                    "region_conflict_unique_endpoints",
                    "region_conflict_endpoint_coverage",
                    "region_replay_pairs",
                    "region_bottleneck_positive_pairs",
                    "region_replay_same_pairs",
                    "region_replay_different_pairs",
                    "region_unknown_conflict_pairs",
                    "region_duplicate_seed_pairs_rejected",
                    "region_unique_pair_endpoints",
                    "region_endpoint_coverage_fraction",
                    "region_maximum_endpoint_reuse",
                    "effective_region_weight_sum",
                )
            }
            number_of_regions = 0
        else:
            (
                region_pair,
                region_weights,
                region_targets,
                region_probabilities,
                region_sampling_diagnostics,
            ) = (
                self._region_relation_loss(
                    epoch,
                    model,
                    student_output,
                    region_labels,
                    region_confidence,
                    region_kind,
                    pseudo_a,
                    pseudo_b,
                    student_visible_mask,
                    pairs,
                )
            )
            region_transitivity, transitivity_triplets = (
                self._region_transitivity_loss(
                    epoch,
                    model,
                    student_output,
                    region_labels,
                    region_confidence,
                    student_visible_mask,
                )
            )
            number_of_regions = int(torch.unique(
                region_labels[region_labels > 0]
            ).numel())
        region = (
            region_pair
            + self.config.region_transitivity_weight * region_transitivity
        )
        components = {
            "seed": seed,
            "boundary": boundary,
            "region": region,
        }
        total = sum(components[name] * weights[name] for name in components)
        seed_probability = torch.sigmoid(student_logits).detach()
        seed_consensus = pairs.source_confidence > 0.5
        seed_same = seed_consensus & (pairs.source_target > 0.5)
        seed_different = seed_consensus & (pairs.source_target < 0.5)
        region_same = region_targets > 0.5
        region_different = region_targets < 0.5
        diagnostics = {
            "seed_pairs": (seed_weights > 0).sum().detach(),
            "region_pairs": (region_weights > 0).sum().detach(),
            "regions": float(number_of_regions),
            "geometry_boundary_voxels": geometry_boundary_voxels.detach(),
            "crossing_boundary_voxels": crossing_boundary_voxels.detach(),
            "region_relation_loss": region_pair.detach(),
            "region_transitivity_loss": region_transitivity.detach(),
            "transitivity_triplets": transitivity_triplets.detach(),
            "seed_pair_budget": float(self.config.seed_pair_count(epoch)),
            "effective_seed_weight_sum": seed_weights.detach().sum(),
            "seed_same_probability": _masked_mean(
                seed_probability, seed_same
            ).detach(),
            "seed_different_probability": _masked_mean(
                seed_probability, seed_different
            ).detach(),
            "region_same_probability": _masked_mean(
                region_probabilities, region_same
            ).detach(),
            "region_different_probability": _masked_mean(
                region_probabilities, region_different
            ).detach(),
            **{
                name: value.detach()
                for name, value in region_sampling_diagnostics.items()
            },
        }
        return C2RLossOutput(
            total=total,
            components=components,
            diagnostics=diagnostics,
        )


def run_self_test() -> None:
    torch.manual_seed(7)
    config = CFG.with_updates(
        volume_shape=(16, 16, 16),
        progressive_seed_pair_count=12_288,
        stable_seed_pair_count=12_288,
        progressive_region_pair_count=4,
        stable_region_pair_count=4,
    )
    model = C2RUNet3Plus(config)
    inputs = torch.randn(1, 1, 16, 16, 16)
    output = model(inputs)
    pairs = SparsePairBatch(
        batch_index=torch.zeros(6, dtype=torch.long),
        index_i=torch.tensor([0, 1, 2, 3, 4, 5]),
        index_j=torch.tensor([1, 2, 3, 4, 5, 6]),
        relation_a=torch.tensor([1., 0., 1., 0., 1., 1.]),
        relation_b=torch.tensor([1., 0., 1., 0., 1., 0.]),
        source_target=torch.tensor([1., 0., 1., 0., 1., .5]),
        source_confidence=torch.tensor([1., 1., 1., 1., 1., 0.]),
        core_pair_mask=torch.tensor([1., 1., 0., 0., 0., 0.]),
        visibility_weight=torch.ones(6),
        visible_endpoint_count=torch.full((6,), 2),
        pair_type=torch.ones(6, dtype=torch.long),
        spatial_shape=(16, 16, 16),
        statistics=[],
    )
    foreground = torch.ones(1, 16, 16, 16, dtype=torch.bool)
    pseudo_a = torch.zeros(1, 16, 16, 16, dtype=torch.long)
    pseudo_b = torch.zeros(1, 16, 16, 16, dtype=torch.long)
    pseudo_a.reshape(-1)[:7] = torch.tensor([1, 1, 1, 1, 2, 2, 2])
    pseudo_b.reshape(-1)[:7] = torch.tensor([11, 11, 12, 12, 11, 11, 11])
    dual_valid = (pseudo_a > 0) & (pseudo_b > 0)
    consensus_boundary = torch.zeros_like(foreground)
    consensus_boundary.reshape(-1)[3] = True
    intersection_hard = torch.zeros_like(foreground)
    labels = torch.zeros(1, 16, 16, 16, dtype=torch.long)
    labels.reshape(-1)[:4] = 1
    labels.reshape(-1)[4:7] = 2
    confidence = (labels > 0).float()
    region_kind = torch.zeros_like(labels)
    region_kind[labels == 1] = 1
    region_kind[labels == 2] = 2

    computer = C2RLossComputer(config)
    warmup = computer(
        1, model, output, pairs,
        foreground, dual_valid, pseudo_a, pseudo_b,
        consensus_boundary, intersection_hard,
        foreground, None, None, None,
    )
    progressive = computer(
        60, model, output, pairs,
        foreground, dual_valid, pseudo_a, pseudo_b,
        consensus_boundary, intersection_hard,
        foreground, labels, confidence, region_kind,
    )

    forced_labels = torch.zeros_like(labels)
    forced_labels.reshape(-1)[:4] = 1
    forced_confidence = (forced_labels > 0).float()
    forced_kind = (forced_labels > 0).long()
    forced_a, forced_b = torch.zeros_like(pseudo_a), torch.zeros_like(pseudo_b)
    forced_a.reshape(-1)[:4] = torch.tensor([1, 2, 3, 4])
    forced_b.reshape(-1)[:4] = torch.tensor([11, 12, 13, 14])
    _, forced_weights, forced_targets, _, _ = computer._region_relation_loss(
        60, model, output, forced_labels, forced_confidence, forced_kind,
        forced_a, forced_b, foreground, pairs,
    )
    assert int((forced_weights > 0).sum()) > 0
    assert torch.all(forced_targets == 0)
    assert set(progressive.components) == {"seed", "boundary", "region"}
    assert int(warmup.diagnostics["seed_pairs"]) == 2
    assert int(progressive.diagnostics["seed_pairs"]) == 5
    assert int(progressive.diagnostics["region_pairs"]) <= 4
    assert int(progressive.diagnostics["region_conflict_pairs"]) > 0
    assert int(progressive.diagnostics["region_conflict_positive_pairs"]) > 0
    assert int(progressive.diagnostics["region_conflict_negative_pairs"]) > 0
    assert int(progressive.diagnostics["transitivity_triplets"]) > 0
    assert torch.isfinite(warmup.total) and torch.isfinite(progressive.total)
    progressive.total.backward()
    assert model.projection[0].weight.grad is not None
    assert model.boundary_head[-1].weight.grad is not None
    print("C2R three-loss self-test passed.")
    print("warmup seed pairs   :", int(warmup.diagnostics["seed_pairs"]))
    print("progressive seed    :", float(progressive.components["seed"].detach()))
    print("progressive boundary:", float(progressive.components["boundary"].detach()))
    print("progressive region  :", float(progressive.components["region"].detach()))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        raise SystemExit("用法：python c2r_losses.py self-test")

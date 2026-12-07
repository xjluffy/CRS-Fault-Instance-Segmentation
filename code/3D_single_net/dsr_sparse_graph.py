"""DSR-FIS 的稀疏关系图聚类与稀疏图传播。

训练阶段把 A/B 两套伪标签只解释为“点对是否属于同一实例”的
置换不变约束，不要求两套标签的实例编号一致。严格共识核心提供
高置信种子，EMA Teacher 嵌入提供边的连续关系概率；非核心点通过
稀疏空间图传播得到前两名软实例归属。

推理阶段没有伪标签时，使用高置信嵌入关系边自动形成核心连通分量，
随后沿同一张稀疏图传播。该模块不修改网络输入体素，也不进行体素
下采样；稀疏化只发生在聚类/传播关系图中。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components

from dsr_config import CFG


@dataclass(frozen=True)
class SparseGraphClusteringResult:
    """一个前景点集的稀疏图分区结果。"""

    point_labels: torch.Tensor
    core_point_mask: torch.Tensor
    point_confidence: torch.Tensor
    membership_labels: torch.Tensor
    membership_probabilities: torch.Tensor
    cluster_centers: torch.Tensor
    number_of_edges: int
    number_of_positive_core_edges: int
    number_of_negative_edges: int
    constraint_violation_ratio: float
    mean_membership_entropy: float
    number_of_core_points: int
    number_of_propagated_points: int
    number_of_unresolved_points: int


class SparseRelationGraphClusterer:
    """双源约束的稀疏图核心聚类与软标签传播器。"""

    def __init__(
        self,
        spatial_radius: int = CFG.graph_spatial_radius,
        core_relation_probability: float = (
            CFG.graph_core_relation_probability
        ),
        negative_relation_probability: float = (
            CFG.graph_negative_relation_probability
        ),
        propagation_relation_probability: float = (
            CFG.graph_propagation_relation_probability
        ),
        propagation_iterations: int = CFG.graph_propagation_iterations,
        propagation_alpha: float = CFG.graph_propagation_alpha,
        propagation_min_probability: float = (
            CFG.graph_propagation_min_probability
        ),
        propagation_min_margin: float = CFG.graph_propagation_min_margin,
        min_core_points: int = CFG.training_core_min_points,
        relation_sharpness: float = CFG.relation_sharpness,
        delta_d: float = CFG.delta_d,
    ):
        if spatial_radius <= 0:
            raise ValueError("spatial_radius 必须大于0")
        if not 0.5 < core_relation_probability < 1.0:
            raise ValueError("核心关系概率阈值必须位于(0.5,1)")
        if not 0.0 < negative_relation_probability < 0.5:
            raise ValueError("负关系概率阈值必须位于(0,0.5)")
        if not 0.5 <= propagation_relation_probability < 1.0:
            raise ValueError("传播关系概率阈值必须位于[0.5,1)")
        if propagation_iterations <= 0:
            raise ValueError("图传播迭代次数必须大于0")
        if not 0.0 < propagation_alpha <= 1.0:
            raise ValueError("传播系数必须位于(0,1]")
        if min_core_points <= 0:
            raise ValueError("核心实例最少点数必须大于0")
        self.spatial_radius = int(spatial_radius)
        self.core_relation_probability = float(core_relation_probability)
        self.negative_relation_probability = float(
            negative_relation_probability
        )
        self.propagation_relation_probability = float(
            propagation_relation_probability
        )
        self.propagation_iterations = int(propagation_iterations)
        self.propagation_alpha = float(propagation_alpha)
        self.propagation_min_probability = float(
            propagation_min_probability
        )
        self.propagation_min_margin = float(propagation_min_margin)
        self.min_core_points = int(min_core_points)
        self.relation_sharpness = float(relation_sharpness)
        self.delta_d = float(delta_d)

    @staticmethod
    def _as_numpy(
        tensor: torch.Tensor,
        dtype: Optional[np.dtype] = None,
    ) -> np.ndarray:
        array = tensor.detach().cpu().contiguous().numpy()
        return array if dtype is None else array.astype(dtype, copy=False)

    def _spatial_edges(
        self,
        foreground_indices: np.ndarray,
        spatial_shape: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """构造轴向半径邻域；每条无向边只保存一次。"""
        depth, height, width = (int(value) for value in spatial_shape)
        plane = height * width
        indices = foreground_indices.astype(np.int64, copy=False)
        coordinate_d = indices // plane
        remainder = indices % plane
        coordinate_h = remainder // width
        coordinate_w = remainder % width
        coordinates = (coordinate_d, coordinate_h, coordinate_w)
        steps = (plane, width, 1)
        limits = (depth, height, width)
        source_parts = []
        target_parts = []

        for axis, step in enumerate(steps):
            coordinate = coordinates[axis]
            for radius in range(1, self.spatial_radius + 1):
                valid_source = np.flatnonzero(coordinate + radius < limits[axis])
                if valid_source.size == 0:
                    continue
                target_linear = indices[valid_source] + radius * step
                target_position = np.searchsorted(indices, target_linear)
                in_bounds = target_position < indices.size
                matched = np.zeros_like(in_bounds, dtype=bool)
                matched[in_bounds] = (
                    indices[target_position[in_bounds]]
                    == target_linear[in_bounds]
                )
                if np.any(matched):
                    source_parts.append(valid_source[matched])
                    target_parts.append(target_position[matched])

        if not source_parts:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        return (
            np.concatenate(source_parts).astype(np.int64, copy=False),
            np.concatenate(target_parts).astype(np.int64, copy=False),
        )

    def _relation_probability(
        self,
        embeddings: np.ndarray,
        source: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        distance = np.linalg.norm(
            embeddings[source] - embeddings[target],
            axis=1,
        )
        logits = self.relation_sharpness * (
            1.0 - 2.0 * distance / self.delta_d
        )
        logits = np.clip(logits, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    @staticmethod
    def _source_relations(
        source: np.ndarray,
        target: np.ndarray,
        pseudo_a: Optional[np.ndarray],
        pseudo_b: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        size = source.size
        if pseudo_a is None or pseudo_b is None:
            false = np.zeros(size, dtype=bool)
            return false, false, false
        valid = (
            (pseudo_a[source] > 0)
            & (pseudo_a[target] > 0)
            & (pseudo_b[source] > 0)
            & (pseudo_b[target] > 0)
        )
        same_a = pseudo_a[source] == pseudo_a[target]
        same_b = pseudo_b[source] == pseudo_b[target]
        consensus_same = valid & same_a & same_b
        consensus_different = valid & (~same_a) & (~same_b)
        source_conflict = valid & (same_a != same_b)
        return consensus_same, consensus_different, source_conflict

    def _core_partition(
        self,
        number_of_points: int,
        source: np.ndarray,
        target: np.ndarray,
        probability: np.ndarray,
        requested_core: np.ndarray,
        consensus_same: np.ndarray,
        consensus_different: np.ndarray,
        has_dual_source: bool,
        trust_requested_core: bool,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        endpoint_core = requested_core[source] & requested_core[target]
        if has_dual_source:
            positive = (
                endpoint_core
                & consensus_same
            )
        elif trust_requested_core:
            positive = endpoint_core
        else:
            positive = endpoint_core & (
                probability >= self.core_relation_probability
            )
        positive &= ~consensus_different

        if not np.any(positive):
            return (
                np.zeros(number_of_points, dtype=np.int64),
                np.zeros(number_of_points, dtype=bool),
                0,
            )

        rows = np.concatenate((source[positive], target[positive]))
        cols = np.concatenate((target[positive], source[positive]))
        graph = coo_matrix(
            (np.ones(rows.size, dtype=np.uint8), (rows, cols)),
            shape=(number_of_points, number_of_points),
        ).tocsr()
        _, component = connected_components(
            graph,
            directed=False,
            return_labels=True,
        )
        active_nodes = np.zeros(number_of_points, dtype=bool)
        active_nodes[source[positive]] = True
        active_nodes[target[positive]] = True
        counts = np.bincount(component[active_nodes])
        stable_components = np.flatnonzero(counts >= self.min_core_points)
        stable_mask = active_nodes & np.isin(component, stable_components)
        labels = np.zeros(number_of_points, dtype=np.int64)
        if np.any(stable_mask):
            unique_components = np.unique(component[stable_mask])
            remap = np.zeros(int(component.max()) + 1, dtype=np.int64)
            remap[unique_components] = np.arange(
                1, unique_components.size + 1, dtype=np.int64
            )
            labels[stable_mask] = remap[component[stable_mask]]
        return labels, stable_mask, int(np.count_nonzero(positive))

    def _propagate(
        self,
        core_labels: np.ndarray,
        core_mask: np.ndarray,
        source: np.ndarray,
        target: np.ndarray,
        probability: np.ndarray,
        consensus_same: np.ndarray,
        consensus_different: np.ndarray,
        source_conflict: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        number_of_points = core_labels.size
        number_of_clusters = int(core_labels.max(initial=0))
        membership_labels = np.zeros((number_of_points, 2), dtype=np.int64)
        membership_probabilities = np.zeros(
            (number_of_points, 2), dtype=np.float32
        )
        if number_of_clusters == 0:
            return (
                core_labels.copy(),
                np.zeros(number_of_points, dtype=np.float32),
                membership_labels,
                membership_probabilities,
            )

        edge_weight = np.clip(
            (probability - self.propagation_relation_probability)
            / max(1.0 - self.propagation_relation_probability, 1e-6),
            0.0,
            1.0,
        ).astype(np.float32)
        edge_weight[consensus_same] = np.maximum(
            edge_weight[consensus_same], probability[consensus_same]
        )
        edge_weight[source_conflict] *= CFG.graph_conflict_edge_weight
        edge_weight[consensus_different] = 0.0
        keep = edge_weight > 0.0
        if not np.any(keep):
            confidence = core_mask.astype(np.float32)
            membership_labels[core_mask, 0] = core_labels[core_mask]
            membership_probabilities[core_mask, 0] = 1.0
            return core_labels.copy(), confidence, membership_labels, membership_probabilities

        rows = np.concatenate((source[keep], target[keep]))
        cols = np.concatenate((target[keep], source[keep]))
        values = np.concatenate((edge_weight[keep], edge_weight[keep]))
        adjacency = coo_matrix(
            (values, (rows, cols)),
            shape=(number_of_points, number_of_points),
            dtype=np.float32,
        ).tocsr()
        row_sum = np.asarray(adjacency.sum(axis=1)).reshape(-1)
        inverse_degree = np.zeros_like(row_sum, dtype=np.float32)
        nonzero_degree = row_sum > 0.0
        inverse_degree[nonzero_degree] = 1.0 / row_sum[nonzero_degree]
        transition: csr_matrix = diags(inverse_degree) @ adjacency

        seed = np.zeros(
            (number_of_points, number_of_clusters), dtype=np.float32
        )
        core_positions = np.flatnonzero(core_mask)
        seed[core_positions, core_labels[core_positions] - 1] = 1.0
        scores = seed.copy()
        for _ in range(self.propagation_iterations):
            propagated = transition @ scores
            scores = self.propagation_alpha * propagated
            scores[core_positions] = seed[core_positions]

        score_sum = scores.sum(axis=1, keepdims=True)
        valid_score = score_sum[:, 0] > 1e-12
        scores[valid_score] /= score_sum[valid_score]
        if number_of_clusters == 1:
            first_index = np.zeros(number_of_points, dtype=np.int64)
            first_probability = scores[:, 0]
            second_index = np.zeros(number_of_points, dtype=np.int64)
            second_probability = np.zeros(number_of_points, dtype=np.float32)
        else:
            top_two = np.argpartition(scores, -2, axis=1)[:, -2:]
            top_values = np.take_along_axis(scores, top_two, axis=1)
            order = np.argsort(top_values, axis=1)[:, ::-1]
            sorted_index = np.take_along_axis(top_two, order, axis=1)
            sorted_values = np.take_along_axis(top_values, order, axis=1)
            first_index = sorted_index[:, 0]
            second_index = sorted_index[:, 1]
            first_probability = sorted_values[:, 0]
            second_probability = sorted_values[:, 1]
        margin = first_probability - second_probability
        membership_labels[:, 0] = first_index + 1
        membership_labels[:, 1] = second_index + 1
        membership_probabilities[:, 0] = first_probability
        membership_probabilities[:, 1] = second_probability
        membership_labels[~valid_score] = 0
        membership_probabilities[~valid_score] = 0.0
        membership_labels[core_positions, 0] = core_labels[core_positions]
        membership_labels[core_positions, 1] = 0
        membership_probabilities[core_positions, 0] = 1.0
        membership_probabilities[core_positions, 1] = 0.0

        accepted = (
            valid_score
            & (~core_mask)
            & (first_probability >= self.propagation_min_probability)
            & (margin >= self.propagation_min_margin)
        )
        labels = core_labels.copy()
        labels[accepted] = first_index[accepted] + 1
        soft_certainty = np.clip(
            0.5 * first_probability + 0.5 * margin,
            0.0,
            1.0,
        ).astype(np.float32)
        confidence = (
            CFG.graph_unresolved_relation_weight * soft_certainty
        ).astype(np.float32)
        confidence[accepted] = (
            CFG.training_propagated_point_weight
            * soft_certainty[accepted]
        )
        confidence[core_mask] = 1.0
        confidence[~valid_score] = 0.0
        return labels, confidence, membership_labels, membership_probabilities

    @staticmethod
    def _cluster_centers(
        embeddings: np.ndarray,
        labels: np.ndarray,
        confidence: np.ndarray,
    ) -> np.ndarray:
        centers = []
        for label_value in range(1, int(labels.max(initial=0)) + 1):
            mask = labels == label_value
            if not np.any(mask):
                continue
            weights = np.maximum(confidence[mask], 1e-6)
            centers.append(
                np.average(embeddings[mask], axis=0, weights=weights)
            )
        if not centers:
            return np.empty((0, embeddings.shape[1]), dtype=np.float32)
        return np.asarray(centers, dtype=np.float32)

    def cluster(
        self,
        embeddings: torch.Tensor,
        foreground_indices: torch.Tensor,
        spatial_shape: Sequence[int],
        core_point_mask: Optional[torch.Tensor] = None,
        pseudo_a_labels: Optional[torch.Tensor] = None,
        pseudo_b_labels: Optional[torch.Tensor] = None,
    ) -> SparseGraphClusteringResult:
        """对前景嵌入进行核心图聚类，并传播软实例归属。"""
        if embeddings.ndim != 2:
            raise ValueError("embeddings 必须是[N,C]")
        if foreground_indices.ndim != 1:
            raise ValueError("foreground_indices 必须是[N]")
        if embeddings.shape[0] != foreground_indices.numel():
            raise ValueError("嵌入数与前景位置数不一致")
        number_of_points = int(foreground_indices.numel())
        if number_of_points == 0:
            raise ValueError("稀疏关系图至少需要一个前景点")

        embedding_np = self._as_numpy(embeddings.float(), np.float32)
        index_np = self._as_numpy(foreground_indices.long(), np.int64)
        if not np.all(index_np[:-1] <= index_np[1:]):
            raise ValueError("foreground_indices 必须按升序排列")
        if core_point_mask is None:
            requested_core = np.ones(number_of_points, dtype=bool)
        else:
            requested_core = self._as_numpy(core_point_mask.bool(), np.bool_)
        pseudo_a = (
            None
            if pseudo_a_labels is None
            else self._as_numpy(pseudo_a_labels.long(), np.int64)
        )
        pseudo_b = (
            None
            if pseudo_b_labels is None
            else self._as_numpy(pseudo_b_labels.long(), np.int64)
        )
        if (pseudo_a is None) != (pseudo_b is None):
            raise ValueError("pseudo_a_labels和pseudo_b_labels必须同时提供")
        if pseudo_a is not None and (
            pseudo_a.shape != (number_of_points,)
            or pseudo_b.shape != (number_of_points,)
        ):
            raise ValueError("前景伪标签必须是[N]")

        source, target = self._spatial_edges(index_np, spatial_shape)
        if source.size == 0:
            raise RuntimeError("前景中没有可构图的空间邻接边")
        probability = self._relation_probability(
            embedding_np, source, target
        )
        (
            consensus_same,
            consensus_different,
            source_conflict,
        ) = self._source_relations(source, target, pseudo_a, pseudo_b)
        core_labels, actual_core, positive_count = self._core_partition(
            number_of_points=number_of_points,
            source=source,
            target=target,
            probability=probability,
            requested_core=requested_core,
            consensus_same=consensus_same,
            consensus_different=consensus_different,
            has_dual_source=pseudo_a is not None,
            trust_requested_core=core_point_mask is not None,
        )
        if not np.any(actual_core):
            raise RuntimeError(
                "稀疏图未形成满足最少点数的可靠核心组件；"
                "请检查共识核心、嵌入尺度或核心关系阈值"
            )
        (
            labels,
            confidence,
            membership_labels,
            membership_probabilities,
        ) = self._propagate(
            core_labels=core_labels,
            core_mask=actual_core,
            source=source,
            target=target,
            probability=probability,
            consensus_same=consensus_same,
            consensus_different=consensus_different,
            source_conflict=source_conflict,
        )
        centers = self._cluster_centers(embedding_np, labels, confidence)

        negative = consensus_different | (
            (probability <= self.negative_relation_probability)
            & (~consensus_same)
        )
        if np.any(negative):
            both_assigned = (
                (labels[source[negative]] > 0)
                & (labels[target[negative]] > 0)
            )
            if np.any(both_assigned):
                violation = np.mean(
                    labels[source[negative]][both_assigned]
                    == labels[target[negative]][both_assigned]
                )
            else:
                violation = 0.0
        else:
            violation = 0.0
        probabilities = membership_probabilities
        entropy = -np.sum(
            np.where(
                probabilities > 0.0,
                probabilities * np.log(np.maximum(probabilities, 1e-12)),
                0.0,
            ),
            axis=1,
        )
        entropy_mask = probabilities.sum(axis=1) > 0.0
        mean_entropy = (
            float(entropy[entropy_mask].mean())
            if np.any(entropy_mask)
            else 0.0
        )
        core_count = int(np.count_nonzero(actual_core))
        propagated_count = int(np.count_nonzero((labels > 0) & (~actual_core)))
        unresolved_count = number_of_points - core_count - propagated_count
        return SparseGraphClusteringResult(
            point_labels=torch.from_numpy(labels).long(),
            core_point_mask=torch.from_numpy(actual_core).bool(),
            point_confidence=torch.from_numpy(confidence).float(),
            membership_labels=torch.from_numpy(membership_labels).long(),
            membership_probabilities=torch.from_numpy(
                membership_probabilities
            ).float(),
            cluster_centers=torch.from_numpy(centers).float(),
            number_of_edges=int(source.size),
            number_of_positive_core_edges=positive_count,
            number_of_negative_edges=int(np.count_nonzero(negative)),
            constraint_violation_ratio=float(violation),
            mean_membership_entropy=mean_entropy,
            number_of_core_points=core_count,
            number_of_propagated_points=propagated_count,
            number_of_unresolved_points=unresolved_count,
        )


def run_self_test() -> None:
    shape = (12, 12, 12)
    labels = torch.zeros(shape, dtype=torch.long)
    labels[2:5, 2:10, 2:10] = 1
    labels[7:10, 2:10, 2:10] = 2
    foreground = labels > 0
    indices = torch.nonzero(foreground.reshape(-1), as_tuple=False).squeeze(1)
    point_labels = labels.reshape(-1)[indices]
    embeddings = torch.zeros(indices.numel(), 6)
    embeddings[point_labels == 1, 0] = -0.7
    embeddings[point_labels == 2, 0] = 0.7
    embeddings += 0.01 * torch.randn_like(embeddings)
    pseudo_a = point_labels.clone()
    pseudo_b = torch.where(point_labels == 1, 11, 27)
    core = torch.ones_like(point_labels, dtype=torch.bool)
    # 留出两层作为非核心传播点。
    coordinates_d = indices // (shape[1] * shape[2])
    core[(coordinates_d == 4) | (coordinates_d == 9)] = False
    result = SparseRelationGraphClusterer(min_core_points=8).cluster(
        embeddings=embeddings,
        foreground_indices=indices,
        spatial_shape=shape,
        core_point_mask=core,
        pseudo_a_labels=pseudo_a,
        pseudo_b_labels=pseudo_b,
    )
    if result.cluster_centers.shape[0] != 2:
        raise AssertionError("应恢复两个实例")
    if result.number_of_propagated_points <= 0:
        raise AssertionError("非核心点应通过稀疏图传播")
    assigned = result.point_labels > 0
    recovered = result.point_labels[assigned]
    truth = point_labels[assigned]
    same_truth = truth[:, None] == truth[None, :]
    same_recovered = recovered[:, None] == recovered[None, :]
    if not torch.equal(same_truth, same_recovered):
        raise AssertionError("恢复分区与真值关系不一致")
    if result.membership_probabilities.shape != (indices.numel(), 2):
        raise AssertionError("软归属形状错误")
    print("SparseRelationGraphClusterer self-test passed.")
    print("foreground points      :", indices.numel())
    print("graph edges            :", result.number_of_edges)
    print("number of clusters     :", result.cluster_centers.shape[0])
    print("core points            :", result.number_of_core_points)
    print("propagated points      :", result.number_of_propagated_points)
    print("unresolved points      :", result.number_of_unresolved_points)
    print("constraint violation   :", result.constraint_violation_ratio)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("self-test",))
    args = parser.parse_args()
    if args.command == "self-test":
        run_self_test()


if __name__ == "__main__":
    main()

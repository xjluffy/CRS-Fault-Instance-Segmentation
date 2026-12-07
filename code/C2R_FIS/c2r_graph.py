from __future__ import annotations

import sys
from dataclasses import dataclass
from itertools import product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as scipy_connected_components

from c2r_config import CFG, C2RConfig
from c2r_reuse import build_strict_consensus_core_mask


class UnionFind:
    def __init__(self, size: int):
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[value] != value:
            next_value = int(self.parent[value])
            self.parent[value] = root
            value = next_value
        return root

    def union(self, left: int, right: int) -> None:
        root_left = self.find(int(left))
        root_right = self.find(int(right))
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1

    def components(self, active_nodes: np.ndarray) -> List[np.ndarray]:
        groups: Dict[int, List[int]] = {}
        for node in np.asarray(active_nodes, dtype=np.int64).tolist():
            groups.setdefault(self.find(node), []).append(node)
        return [np.asarray(values, dtype=np.int64) for values in groups.values()]


@dataclass
class SparseGraphTopology:
    """只由binary和A/B决定、可跨epoch复用的静态图部分。"""

    spatial_shape: Tuple[int, int, int]
    linear_indices: np.ndarray
    label_a: np.ndarray
    label_b: np.ndarray
    edge_i: np.ndarray
    edge_j: np.ndarray
    must_link: np.ndarray
    cannot_link: np.ndarray
    conflict: np.ndarray
    core_node_mask: np.ndarray

    @property
    def number_of_nodes(self) -> int:
        return int(self.linear_indices.size)

    @property
    def number_of_edges(self) -> int:
        return int(self.edge_i.size)


@dataclass
class SparseVoxelGraph:
    spatial_shape: Tuple[int, int, int]
    linear_indices: np.ndarray
    coordinates: np.ndarray
    embedding: np.ndarray
    boundary_probability: np.ndarray
    label_a: np.ndarray
    label_b: np.ndarray
    edge_i: np.ndarray
    edge_j: np.ndarray
    relation_probability: np.ndarray
    must_link: np.ndarray
    cannot_link: np.ndarray
    conflict: np.ndarray
    core_node_mask: np.ndarray
    relation_scale: float = 8.0
    relation_bias: float = 0.0
    boundary_penalty: float = 2.0

    @property
    def number_of_nodes(self) -> int:
        return int(self.linear_indices.size)

    @property
    def number_of_edges(self) -> int:
        return int(self.edge_i.size)

    def node_index_from_linear(self) -> Dict[int, int]:
        return {
            int(linear): node
            for node, linear in enumerate(self.linear_indices.tolist())
        }


@dataclass
class RegionDescriptor:
    region_id: int
    node_indices: np.ndarray
    prototype: np.ndarray


@dataclass
class GraphProposal:
    kind: str
    node_indices: np.ndarray
    linear_indices: np.ndarray
    prototype: np.ndarray
    target_region_id: int
    confidence: float
    internal_probability: float
    external_probability: float
    cannot_link_ratio: float
    margin: float


def _half_neighbour_offsets(radius: int) -> List[Tuple[int, int, int]]:
    offsets = []
    for offset in product((-1, 0, 1), repeat=3):
        if offset == (0, 0, 0):
            continue
        if offset > (0, 0, 0):
            offsets.append(offset)
    for distance in range(2, radius + 1):
        offsets.extend(((distance, 0, 0), (0, distance, 0), (0, 0, distance)))
    return offsets


def _sigmoid_numpy(values: np.ndarray) -> np.ndarray:
    positive = values >= 0
    output = np.empty_like(values, dtype=np.float32)
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


def components_from_sparse_edges(
    number_of_nodes: int,
    active_nodes: np.ndarray,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
) -> List[np.ndarray]:
    """用SciPy的C实现求连通分量，避免逐边执行Python Union-Find。"""
    active = np.asarray(active_nodes, dtype=np.int64)
    if active.size == 0:
        return []
    if edge_i.size == 0:
        return [np.asarray([node], dtype=np.int64) for node in active.tolist()]
    adjacency = coo_matrix(
        (
            np.ones(edge_i.size, dtype=np.uint8),
            (
                np.asarray(edge_i, dtype=np.int64),
                np.asarray(edge_j, dtype=np.int64),
            ),
        ),
        shape=(number_of_nodes, number_of_nodes),
    ).tocsr()
    _, labels = scipy_connected_components(
        adjacency, directed=False, return_labels=True
    )
    active_labels = labels[active]
    order = np.argsort(active_labels, kind="stable")
    ordered_nodes = active[order]
    ordered_labels = active_labels[order]
    boundaries = np.flatnonzero(ordered_labels[1:] != ordered_labels[:-1]) + 1
    return [
        component.astype(np.int64, copy=False)
        for component in np.split(ordered_nodes, boundaries)
    ]


def build_sparse_graph_topology(
    foreground_mask: torch.Tensor,
    pseudo_a: Optional[torch.Tensor] = None,
    pseudo_b: Optional[torch.Tensor] = None,
    consensus_core_mask: Optional[torch.Tensor] = None,
    config: C2RConfig = CFG,
) -> SparseGraphTopology:
    """建立可缓存的前景节点、局部边和双源关系约束。"""
    foreground = foreground_mask.detach().cpu().numpy().astype(bool, copy=False)
    if foreground.ndim != 3:
        raise ValueError("foreground_mask 必须是 [D,H,W]")
    spatial_shape = tuple(int(value) for value in foreground.shape)
    linear_indices = np.flatnonzero(foreground.reshape(-1)).astype(np.uint32)
    if linear_indices.size > config.maximum_graph_nodes:
        raise RuntimeError(
            f"前景节点数 {linear_indices.size} 超过安全上限 "
            f"{config.maximum_graph_nodes}；请检查 binary 或调高配置"
        )
    coordinates = np.column_stack(np.unravel_index(linear_indices, spatial_shape)).astype(
        np.int32, copy=False
    )
    node_map = np.full(int(np.prod(spatial_shape)), -1, dtype=np.int32)
    node_map[linear_indices] = np.arange(linear_indices.size, dtype=np.int32)
    node_map = node_map.reshape(spatial_shape)

    edge_i_parts: List[np.ndarray] = []
    edge_j_parts: List[np.ndarray] = []
    shape_array = np.asarray(spatial_shape, dtype=np.int32)
    for offset_tuple in _half_neighbour_offsets(config.graph_spatial_radius):
        offset = np.asarray(offset_tuple, dtype=np.int32)
        targets = coordinates + offset[None, :]
        valid = np.all((targets >= 0) & (targets < shape_array[None, :]), axis=1)
        if not np.any(valid):
            continue
        source_nodes = np.flatnonzero(valid).astype(np.int64)
        target_coordinates = targets[valid]
        target_nodes = node_map[
            target_coordinates[:, 0], target_coordinates[:, 1], target_coordinates[:, 2]
        ].astype(np.int32)
        connected = target_nodes >= 0
        if np.any(connected):
            edge_i_parts.append(source_nodes[connected].astype(np.int32, copy=False))
            edge_j_parts.append(target_nodes[connected])

    if edge_i_parts:
        edge_i = np.concatenate(edge_i_parts).astype(np.int32, copy=False)
        edge_j = np.concatenate(edge_j_parts).astype(np.int32, copy=False)
    else:
        edge_i = np.empty(0, dtype=np.int32)
        edge_j = np.empty(0, dtype=np.int32)

    if pseudo_a is None:
        label_a = np.zeros(linear_indices.size, dtype=np.uint16)
    else:
        label_a = pseudo_a.detach().cpu().reshape(-1).numpy()[linear_indices]
        if np.any(label_a < 0) or np.any(label_a > np.iinfo(np.uint16).max):
            raise ValueError("pseudo_a超出uint16范围")
        label_a = label_a.astype(np.uint16, copy=False)
    if pseudo_b is None:
        label_b = np.zeros(linear_indices.size, dtype=np.uint16)
    else:
        label_b = pseudo_b.detach().cpu().reshape(-1).numpy()[linear_indices]
        if np.any(label_b < 0) or np.any(label_b > np.iinfo(np.uint16).max):
            raise ValueError("pseudo_b超出uint16范围")
        label_b = label_b.astype(np.uint16, copy=False)
    dual_valid_edges = (
        (label_a[edge_i] > 0) & (label_a[edge_j] > 0)
        & (label_b[edge_i] > 0) & (label_b[edge_j] > 0)
    )
    same_a = label_a[edge_i] == label_a[edge_j]
    same_b = label_b[edge_i] == label_b[edge_j]
    must_link = dual_valid_edges & same_a & same_b
    cannot_link = dual_valid_edges & (~same_a) & (~same_b)
    conflict = dual_valid_edges & np.logical_xor(same_a, same_b)

    if consensus_core_mask is None:
        core_node_mask = np.zeros(linear_indices.size, dtype=bool)
    else:
        core_node_mask = (
            consensus_core_mask.detach().cpu().reshape(-1).numpy()[linear_indices].astype(bool)
        )
    return SparseGraphTopology(
        spatial_shape=spatial_shape,
        linear_indices=linear_indices,
        label_a=label_a,
        label_b=label_b,
        edge_i=edge_i,
        edge_j=edge_j,
        must_link=must_link,
        cannot_link=cannot_link,
        conflict=conflict,
        core_node_mask=core_node_mask,
    )


def materialize_sparse_voxel_graph(
    topology: SparseGraphTopology,
    embedding: torch.Tensor,
    boundary_probability: torch.Tensor,
    relation_scale: float,
    relation_bias: float,
    boundary_penalty: float,
    boundary_is_logits: bool = False,
) -> SparseVoxelGraph:
    """在静态拓扑上更新Teacher特征、边界和动态关系概率。"""
    spatial_shape = topology.spatial_shape
    if embedding.ndim == 5:
        if embedding.shape[0] != 1:
            raise ValueError("单个图只接受一个体数据")
        embedding = embedding[0]
    if embedding.ndim != 4 or tuple(embedding.shape[-3:]) != spatial_shape:
        raise ValueError("embedding 必须是 [C,D,H,W] 且空间尺寸一致")
    if boundary_probability.ndim == 5:
        boundary_probability = boundary_probability[0, 0]
    elif boundary_probability.ndim == 4:
        boundary_probability = boundary_probability[0]
    if tuple(boundary_probability.shape) != spatial_shape:
        raise ValueError("boundary_probability 空间尺寸不一致")

    linear_indices = topology.linear_indices
    device_indices = torch.as_tensor(
        linear_indices.astype(np.int64, copy=False),
        dtype=torch.long,
        device=embedding.device,
    )
    # 在Teacher所在设备上先抽取前景，只传输稀疏节点而不是完整特征体。
    embedding_nodes_tensor = (
        embedding.detach().permute(1, 2, 3, 0)
        .reshape(-1, embedding.shape[0])
        .index_select(0, device_indices)
        .float()
    )
    if boundary_probability.device != embedding.device:
        raise ValueError("embedding与boundary必须位于同一设备")
    boundary_nodes_tensor = (
        boundary_probability.detach().reshape(-1)
        .index_select(0, device_indices)
        .float()
    )
    if boundary_is_logits:
        boundary_nodes_tensor = torch.sigmoid(boundary_nodes_tensor)
    sparse_node_values = torch.cat(
        (embedding_nodes_tensor, boundary_nodes_tensor[:, None]), dim=1
    ).cpu().numpy()
    embedding_nodes = sparse_node_values[:, :-1]
    boundary_nodes = sparse_node_values[:, -1].astype(np.float32, copy=False)
    norms = np.linalg.norm(embedding_nodes, axis=1, keepdims=True)
    embedding_nodes = embedding_nodes / np.maximum(norms, 1e-6)
    edge_i, edge_j = topology.edge_i, topology.edge_j
    if edge_i.size:
        cosine = np.sum(embedding_nodes[edge_i] * embedding_nodes[edge_j], axis=1)
        mean_boundary = 0.5 * (boundary_nodes[edge_i] + boundary_nodes[edge_j])
        boundary_modulation = 1.0 - 0.5 * cosine
        logits = (
            relation_scale * cosine
            + relation_bias
            - boundary_penalty * mean_boundary * boundary_modulation
        )
        relation_probability = _sigmoid_numpy(logits.astype(np.float32, copy=False))
    else:
        relation_probability = np.empty(0, dtype=np.float32)
    coordinates = np.column_stack(
        np.unravel_index(linear_indices, spatial_shape)
    ).astype(np.int32, copy=False)
    return SparseVoxelGraph(
        spatial_shape=spatial_shape,
        linear_indices=linear_indices,
        coordinates=coordinates,
        embedding=embedding_nodes,
        boundary_probability=boundary_nodes,
        label_a=topology.label_a,
        label_b=topology.label_b,
        edge_i=edge_i,
        edge_j=edge_j,
        relation_probability=relation_probability,
        must_link=topology.must_link,
        cannot_link=topology.cannot_link,
        conflict=topology.conflict,
        core_node_mask=topology.core_node_mask,
        relation_scale=float(relation_scale),
        relation_bias=float(relation_bias),
        boundary_penalty=float(boundary_penalty),
    )


def build_sparse_voxel_graph(
    foreground_mask: torch.Tensor,
    embedding: torch.Tensor,
    boundary_probability: torch.Tensor,
    relation_scale: float,
    relation_bias: float,
    boundary_penalty: float,
    pseudo_a: Optional[torch.Tensor] = None,
    pseudo_b: Optional[torch.Tensor] = None,
    consensus_core_mask: Optional[torch.Tensor] = None,
    config: C2RConfig = CFG,
    boundary_is_logits: bool = False,
) -> SparseVoxelGraph:
    """兼容入口：先建静态拓扑，再填充本轮Teacher动态量。"""
    topology = build_sparse_graph_topology(
        foreground_mask, pseudo_a, pseudo_b, consensus_core_mask, config
    )
    return materialize_sparse_voxel_graph(
        topology,
        embedding,
        boundary_probability,
        relation_scale,
        relation_bias,
        boundary_penalty,
        boundary_is_logits=boundary_is_logits,
    )


def build_consensus_core_mask(
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
    foreground_mask: torch.Tensor,
    config: C2RConfig = CFG,
) -> torch.Tensor:
    return build_strict_consensus_core_mask(
        pseudo_a=pseudo_a.detach().cpu(),
        pseudo_b=pseudo_b.detach().cpu(),
        foreground_mask=foreground_mask.detach().cpu(),
        minimum_iou=config.strict_consensus_min_iou,
    ).bool()


def extract_seed_components(
    graph: SparseVoxelGraph,
    config: C2RConfig = CFG,
) -> List[np.ndarray]:
    """只用 A/B 都同意的 must-link 边，把严格核心拆成空间连通种子。"""
    active = np.flatnonzero(graph.core_node_mask)
    if active.size == 0:
        return []
    seed_edge = (
        graph.core_node_mask[graph.edge_i]
        & graph.core_node_mask[graph.edge_j]
        & graph.must_link
    )
    components = components_from_sparse_edges(
        graph.number_of_nodes,
        active,
        graph.edge_i[seed_edge],
        graph.edge_j[seed_edge],
    )
    return [component for component in components if component.size >= config.seed_min_voxels]


def describe_regions(
    graph: SparseVoxelGraph,
    point_region: np.ndarray,
) -> Dict[int, RegionDescriptor]:
    descriptors: Dict[int, RegionDescriptor] = {}
    positive_nodes = np.flatnonzero(point_region > 0)
    if positive_nodes.size == 0:
        return descriptors
    positive_labels = point_region[positive_nodes]
    order = np.argsort(positive_labels, kind="stable")
    ordered_nodes = positive_nodes[order]
    ordered_labels = positive_labels[order]
    boundaries = np.flatnonzero(ordered_labels[1:] != ordered_labels[:-1]) + 1
    for nodes in np.split(ordered_nodes, boundaries):
        region_id = int(point_region[nodes[0]])
        prototype = graph.embedding[nodes].mean(axis=0)
        prototype /= max(float(np.linalg.norm(prototype)), 1e-6)
        descriptors[region_id] = RegionDescriptor(
            region_id=region_id,
            node_indices=nodes,
            prototype=prototype.astype(np.float32),
        )
    return descriptors


def _source_relation_ratios(
    graph: SparseVoxelGraph,
    left_nodes: np.ndarray,
    right_nodes: np.ndarray,
    maximum_per_side: int = 32,
) -> Tuple[float, float, float]:
    left = left_nodes[np.linspace(0, left_nodes.size - 1, min(left_nodes.size, maximum_per_side)).astype(int)]
    right = right_nodes[np.linspace(0, right_nodes.size - 1, min(right_nodes.size, maximum_per_side)).astype(int)]
    valid = (
        (graph.label_a[left, None] > 0) & (graph.label_a[right][None, :] > 0)
        & (graph.label_b[left, None] > 0) & (graph.label_b[right][None, :] > 0)
    )
    if not np.any(valid):
        return 0.0, 0.0, 0.0
    same_a = graph.label_a[left, None] == graph.label_a[right][None, :]
    same_b = graph.label_b[left, None] == graph.label_b[right][None, :]
    must = same_a & same_b & valid
    cannot = (~same_a) & (~same_b) & valid
    conflict = np.logical_xor(same_a, same_b) & valid
    denominator = float(valid.sum())
    return (
        float(must.sum() / denominator),
        float(cannot.sum() / denominator),
        float(conflict.sum() / denominator),
    )


def select_mutual_best_pairs(
    candidates: Sequence[Tuple[int, int, float]],
    margin_threshold: float,
    score_threshold: float,
    single_candidate_score_threshold: float,
) -> List[Tuple[int, int, float]]:
    """统一的互为最佳裁决；返回区域对及两侧较小的有效margin。"""
    options: Dict[int, List[Tuple[float, int]]] = {}
    for first, second, score in candidates:
        options.setdefault(first, []).append((score, second))
        options.setdefault(second, []).append((score, first))
    best: Dict[int, Tuple[int, float, float, bool]] = {}
    for region_id, values in options.items():
        values.sort(key=lambda value: value[0], reverse=True)
        best_score, other_region = values[0]
        has_second = len(values) > 1
        second_score = values[1][0] if has_second else best_score
        best[region_id] = (
            other_region, best_score, best_score - second_score, has_second
        )
    accepted: List[Tuple[int, int, float]] = []
    for first_region, (
        second_region, first_score, first_margin, first_has_second
    ) in best.items():
        if first_region >= second_region or second_region not in best:
            continue
        (
            reverse_region, second_score, second_margin, second_has_second
        ) = best[second_region]
        first_rank_valid = (
            first_margin >= margin_threshold
            if first_has_second
            else first_score >= single_candidate_score_threshold
        )
        second_rank_valid = (
            second_margin >= margin_threshold
            if second_has_second
            else second_score >= single_candidate_score_threshold
        )
        if (
            reverse_region == first_region
            and min(first_score, second_score) >= score_threshold
            and first_rank_valid
            and second_rank_valid
        ):
            accepted.append((
                first_region,
                second_region,
                min(
                    first_margin if first_has_second else first_score,
                    second_margin if second_has_second else second_score,
                ),
            ))
    return accepted


def propose_unresolved_regions(
    graph: SparseVoxelGraph,
    point_region: np.ndarray,
    relation_scale: float,
    relation_bias: float,
    config: C2RConfig = CFG,
    stable_mode: bool = False,
) -> List[GraphProposal]:
    """Teacher 只生成区域提案；本函数不改变任何历史记忆。"""
    if point_region.shape != (graph.number_of_nodes,):
        raise ValueError("point_region 长度与图节点数不一致")
    unresolved = point_region == 0
    positive_edge = (
        unresolved[graph.edge_i]
        & unresolved[graph.edge_j]
        & (~graph.cannot_link)
        & (
            (graph.relation_probability >= config.graph_positive_probability)
            | (
                graph.must_link
                & (
                    graph.relation_probability
                    >= config.graph_relaxed_must_probability
                )
            )
        )
    )
    components = [
        component for component in components_from_sparse_edges(
            graph.number_of_nodes,
            np.flatnonzero(unresolved),
            graph.edge_i[positive_edge],
            graph.edge_j[positive_edge],
        )
        if component.size >= config.candidate_min_voxels
    ]
    stable = describe_regions(graph, point_region)
    proposals: List[GraphProposal] = []
    if not stable:
        return proposals

    policy = config.region_policy(stable_mode)

    node_component = np.full(graph.number_of_nodes, -1, dtype=np.int32)
    for component_index, component in enumerate(components):
        node_component[component] = component_index

    edge_component_i = node_component[graph.edge_i]
    edge_component_j = node_component[graph.edge_j]
    internal_edges = (
        (edge_component_i >= 0)
        & (edge_component_i == edge_component_j)
    )
    internal_sums = np.bincount(
        edge_component_i[internal_edges],
        weights=graph.relation_probability[internal_edges],
        minlength=len(components),
    )
    internal_counts = np.bincount(
        edge_component_i[internal_edges],
        minlength=len(components),
    )
    internal_probabilities = np.divide(
        internal_sums,
        internal_counts,
        out=np.zeros(len(components), dtype=np.float64),
        where=internal_counts > 0,
    )

    for component_index, nodes in enumerate(components):
        internal_probability = float(internal_probabilities[component_index])
        prototype = graph.embedding[nodes].mean(axis=0)
        prototype /= max(float(np.linalg.norm(prototype)), 1e-6)

        scores: List[Tuple[float, int, float]] = []
        all_cannot_ratios = []
        for region_id, descriptor in stable.items():
            cosine = float(np.clip(np.dot(prototype, descriptor.prototype), -1.0, 1.0))
            logit = relation_scale * cosine + relation_bias
            prototype_probability = float(_sigmoid_numpy(np.asarray([logit], dtype=np.float32))[0])
            must_ratio, cannot_ratio, _ = _source_relation_ratios(
                graph, nodes, descriptor.node_indices
            )
            source_bonus = (
                config.graph_source_must_bonus * must_ratio
                - config.graph_source_cannot_penalty * cannot_ratio
            )
            score = float(np.clip(prototype_probability + source_bonus, 0.0, 1.0))
            scores.append((score, region_id, cannot_ratio))
            all_cannot_ratios.append(cannot_ratio)

        scores.sort(reverse=True)
        best_score, best_region, best_cannot = scores[0]
        second_score = scores[1][0] if len(scores) > 1 else 0.0
        margin = best_score - second_score
        if (
            best_score >= policy.relation_probability
            and margin >= policy.margin
            and best_cannot <= policy.maximum_cannot_link_ratio
        ):
            confidence = internal_probability * best_score * (1.0 - best_cannot)
            proposals.append(GraphProposal(
                kind="attach", node_indices=nodes, linear_indices=graph.linear_indices[nodes],
                prototype=prototype.astype(np.float32), target_region_id=int(best_region),
                confidence=float(confidence), internal_probability=internal_probability,
                external_probability=best_score, cannot_link_ratio=best_cannot, margin=margin,
            ))
            continue

        external_cannot = float(np.mean(all_cannot_ratios)) if all_cannot_ratios else 0.0
        if (
            policy.allow_new_instances
            and nodes.size >= config.new_instance_min_voxels
            and internal_probability >= policy.new_instance_internal_probability
            and best_score <= policy.new_instance_external_probability_max
            and external_cannot
            >= policy.reliable_separation_cannot_link_ratio
        ):
            confidence = internal_probability * (1.0 - best_score) * external_cannot
            proposals.append(GraphProposal(
                kind="new", node_indices=nodes, linear_indices=graph.linear_indices[nodes],
                prototype=prototype.astype(np.float32), target_region_id=0,
                confidence=float(confidence), internal_probability=internal_probability,
                external_probability=best_score, cannot_link_ratio=external_cannot, margin=margin,
            ))
    return proposals


def run_self_test() -> None:
    shape = (12, 12, 12)
    foreground = torch.zeros(shape, dtype=torch.bool)
    foreground[2:10, 2:5, 2:5] = True
    foreground[2:10, 7:10, 7:10] = True
    pseudo_a = torch.zeros(shape, dtype=torch.long)
    pseudo_b = torch.zeros(shape, dtype=torch.long)
    pseudo_a[2:10, 2:5, 2:5] = 1
    pseudo_a[2:10, 7:10, 7:10] = 2
    pseudo_b[2:10, 2:5, 2:5] = 11
    pseudo_b[2:10, 7:10, 7:10] = 27
    core = foreground.clone()
    embedding = torch.zeros(4, *shape)
    embedding[0, 2:10, 2:5, 2:5] = 1.0
    embedding[1, 2:10, 7:10, 7:10] = 1.0
    graph = build_sparse_voxel_graph(
        foreground, embedding, torch.zeros(shape), 8.0, 0.0, 2.0,
        pseudo_a=pseudo_a, pseudo_b=pseudo_b, consensus_core_mask=core,
        config=CFG.with_updates(volume_shape=shape, seed_min_voxels=4),
    )
    seeds = extract_seed_components(graph, CFG.with_updates(volume_shape=shape, seed_min_voxels=4))
    assert graph.number_of_nodes == int(foreground.sum())
    assert len(seeds) == 2
    assert np.all(graph.relation_probability[graph.must_link] > 0.99)
    print("C2R sparse graph self-test passed.")
    print("nodes:", graph.number_of_nodes, "edges:", graph.number_of_edges, "seeds:", len(seeds))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        raise SystemExit("用法：python c2r_graph.py self-test")

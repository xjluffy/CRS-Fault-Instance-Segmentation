from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

from c2r_config import CFG, C2RConfig
from c2r_data import build_c2r_dataloader
from c2r_graph import (
    SparseVoxelGraph,
    build_sparse_voxel_graph,
    components_from_sparse_edges,
    select_mutual_best_pairs,
)
from c2r_model import C2RUNet3Plus
from c2r_reuse import InstanceMetricEvaluator, macro_average_metrics


def _compact_positive_labels(node_labels: np.ndarray) -> np.ndarray:
    positive = np.unique(node_labels[node_labels > 0])
    mapping = np.zeros(int(node_labels.max(initial=0)) + 1, dtype=np.int32)
    mapping[positive] = np.arange(1, positive.size + 1, dtype=np.int32)
    return mapping[node_labels]


def _apply_component_merges(
    node_labels: np.ndarray,
    accepted: List[Tuple[int, int]],
) -> Tuple[np.ndarray, int]:
    parent = np.arange(int(node_labels.max()) + 1, dtype=np.int32)

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = int(parent[value])
        return value

    merges = 0
    for first, second in accepted:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[max(root_first, root_second)] = min(root_first, root_second)
            merges += 1
    positive = node_labels > 0
    output = node_labels.copy()
    output[positive] = np.asarray([
        find(int(value)) for value in node_labels[positive]
    ], dtype=np.int32)
    return _compact_positive_labels(output), merges


def _merge_reliable_core_components(
    graph: SparseVoxelGraph,
    node_labels: np.ndarray,
    config: C2RConfig,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """只合并互为最佳且有多条可靠接口边支持的核心组件。"""
    merges = 0
    candidates_seen = 0
    merge_probability = (
        config.inference_interface_probability_weight
        * config.inference_core_relation_probability
        + (1.0 - config.inference_interface_probability_weight)
        * config.inference_relation_probability
    )
    for _ in range(config.inference_component_merge_steps):
        left = node_labels[graph.edge_i]
        right = node_labels[graph.edge_j]
        cross = (left > 0) & (right > 0) & (left != right)
        if not np.any(cross):
            break
        cross_indices = np.flatnonzero(cross)
        component_i = np.minimum(left[cross_indices], right[cross_indices])
        component_j = np.maximum(left[cross_indices], right[cross_indices])
        key_base = int(node_labels.max()) + 1
        keys = component_i.astype(np.int64) * key_base + component_j
        unique_keys, inverse = np.unique(keys, return_inverse=True)
        interface_count = np.bincount(inverse)
        reliable = (
            graph.relation_probability[cross_indices]
            >= config.inference_relation_probability
        ) & (
            0.5 * (
                graph.boundary_probability[graph.edge_i[cross_indices]]
                + graph.boundary_probability[graph.edge_j[cross_indices]]
            ) <= config.inference_core_max_boundary_probability
        )
        support_count = np.bincount(
            inverse, weights=reliable.astype(np.int32), minlength=unique_keys.size
        )
        probability_sum = np.bincount(
            inverse,
            weights=(graph.relation_probability[cross_indices] * reliable),
            minlength=unique_keys.size,
        )
        mean_probability = np.divide(
            probability_sum,
            support_count,
            out=np.zeros(unique_keys.size, dtype=np.float64),
            where=support_count > 0,
        )
        support_fraction = support_count / np.maximum(interface_count, 1)
        eligible = (
            (support_count >= config.inference_min_support_edges)
            & (support_fraction
               >= config.inference_component_merge_min_support_fraction)
            & (mean_probability >= merge_probability)
        )
        if not np.any(eligible):
            break

        candidate_left = unique_keys[eligible] // key_base
        candidate_right = unique_keys[eligible] % key_base
        candidate_score = mean_probability[eligible]
        candidates_seen += int(candidate_score.size)
        candidates = [
            (int(first), int(second), float(score))
            for first, second, score in zip(
            candidate_left.tolist(),
            candidate_right.tolist(),
            candidate_score.tolist(),
            )
        ]
        accepted = select_mutual_best_pairs(
            candidates,
            config.inference_attach_margin,
            0.0,
            config.inference_single_candidate_probability,
        )
        if not accepted:
            break
        node_labels, accepted_count = _apply_component_merges(
            node_labels, [pair[:2] for pair in accepted]
        )
        merges += accepted_count
    return node_labels, {
        "component_merge_candidates": float(candidates_seen),
        "component_merges": float(merges),
    }


def _pca_surface_normal(
    coordinates: np.ndarray,
    maximum_planarity_ratio: float,
    maximum_samples: int | None = None,
) -> np.ndarray | None:
    """以PCA最小特征向量估计薄面法向；退化成线/非薄面时拒绝。"""
    points = np.asarray(coordinates, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 3:
        return None
    if maximum_samples is not None and points.shape[0] > maximum_samples:
        positions = np.linspace(
            0, points.shape[0] - 1, maximum_samples
        ).astype(np.int64)
        points = points[positions]
    centered = points - points.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(points.shape[0] - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if float(eigenvalues[1]) <= 1e-6:
        return None
    if float(eigenvalues[0] / eigenvalues[1]) > maximum_planarity_ratio:
        return None
    normal = eigenvectors[:, 0]
    return normal / max(float(np.linalg.norm(normal)), 1e-6)


def _merge_pca_aligned_clusters(
    graph: SparseVoxelGraph,
    node_labels: np.ndarray,
    config: C2RConfig,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """按全局PCA几何筛选，并允许模型明确的低关系概率否决合并。

    PCA法向具有正负号歧义，先把第二法向翻转到与第一法向同向，再用
    二者的角平分法向计算重心差的法向投影。每次只接受得分最好的一个
    合并并重新估计描述符，避免一次传递闭包把尚未重新审核的簇连锁合并。
    """
    if not config.inference_pca_merge_enabled:
        return node_labels, {
            "pca_merge_candidates": 0.0,
            "pca_merge_reliable_candidates": 0.0,
            "pca_merge_relation_vetoes": 0.0,
            "pca_merges": 0.0,
            "pca_merge_mean_model_relation_probability": 0.0,
            "pca_merge_mean_normal_similarity": 0.0,
            "pca_merge_mean_normal_angle_degrees": 0.0,
            "pca_merge_mean_centroid_normal_projection": 0.0,
        }

    labels = node_labels.copy()
    candidates_seen = 0
    reliable_candidates = 0
    relation_vetoes = 0
    merges = 0
    accepted_similarities: List[float] = []
    accepted_projections: List[float] = []
    accepted_relation_probabilities: List[float] = []
    minimum_size = config.inference_pca_merge_min_cluster_voxels
    similarity_threshold = math.cos(math.radians(
        config.inference_pca_merge_max_normal_angle_degrees
    ))
    projection_threshold = (
        config.inference_pca_merge_max_centroid_normal_projection
    )

    # 最多K-1次合并；每次合并后重新计算全局PCA和重心。
    while True:
        descriptors: Dict[int, Dict[str, object]] = {}
        for region_id in np.unique(labels[labels > 0]).tolist():
            nodes = np.flatnonzero(labels == int(region_id))
            if nodes.size < minimum_size:
                continue
            coordinates = graph.coordinates[nodes].astype(np.float64, copy=False)
            prototype = graph.embedding[nodes].mean(axis=0)
            prototype_norm = float(np.linalg.norm(prototype))
            if prototype_norm > 1e-6:
                prototype = prototype / prototype_norm
            else:
                prototype = None
            descriptors[int(region_id)] = {
                "centroid": coordinates.mean(axis=0),
                "normal": _pca_surface_normal(
                    coordinates,
                    config.inference_pca_merge_max_planarity_ratio,
                    config.inference_pca_merge_maximum_global_samples,
                ),
                "prototype": prototype,
                "mean_boundary": float(np.mean(
                    graph.boundary_probability[nodes]
                )),
            }
        region_ids = sorted(descriptors)
        best: Tuple[float, int, int, float, float, float] | None = None
        for position, first_region_id in enumerate(region_ids):
            first = descriptors[first_region_id]
            for second_region_id in region_ids[position + 1:]:
                second = descriptors[second_region_id]
                candidates_seen += 1
                first_normal = first["normal"]
                second_normal = second["normal"]
                if first_normal is None or second_normal is None:
                    continue
                signed_similarity = float(np.dot(first_normal, second_normal))
                if signed_similarity < 0.0:
                    second_normal = -second_normal
                similarity = float(np.clip(
                    np.dot(first_normal, second_normal), 0.0, 1.0
                ))
                common_normal = first_normal + second_normal
                common_norm = float(np.linalg.norm(common_normal))
                if common_norm <= 1e-6:
                    continue
                common_normal = common_normal / common_norm
                centroid_delta = second["centroid"] - first["centroid"]
                projection = abs(float(np.dot(centroid_delta, common_normal)))
                if (
                    similarity < similarity_threshold
                    or projection > projection_threshold
                ):
                    continue
                reliable_candidates += 1
                model_relation_probability = 1.0
                first_prototype = first["prototype"]
                second_prototype = second["prototype"]
                if first_prototype is not None and second_prototype is not None:
                    cosine = float(np.clip(
                        np.dot(first_prototype, second_prototype), -1.0, 1.0
                    ))
                    mean_boundary = 0.5 * (
                        float(first["mean_boundary"])
                        + float(second["mean_boundary"])
                    )
                    relation_logit = (
                        graph.relation_scale * cosine
                        + graph.relation_bias
                        - graph.boundary_penalty
                        * mean_boundary
                        * (1.0 - 0.5 * cosine)
                    )
                    model_relation_probability = float(
                        1.0 / (1.0 + math.exp(-float(np.clip(
                            relation_logit, -60.0, 60.0
                        ))))
                    )
                if (
                    config.inference_pca_merge_relation_veto_enabled
                    and model_relation_probability
                    < config.graph_negative_probability
                ):
                    relation_vetoes += 1
                    continue
                angle = math.degrees(math.acos(similarity))
                score = (
                    angle / max(config.inference_pca_merge_max_normal_angle_degrees, 1e-6)
                    + projection / max(projection_threshold, 1e-6)
                )
                proposal = (
                    score, first_region_id, second_region_id,
                    similarity, projection, model_relation_probability,
                )
                if best is None or proposal < best:
                    best = proposal

        if best is None:
            break
        (
            _, first_region_id, second_region_id, similarity, projection,
            model_relation_probability,
        ) = best
        labels[labels == second_region_id] = first_region_id
        labels = _compact_positive_labels(labels)
        merges += 1
        accepted_similarities.append(similarity)
        accepted_projections.append(projection)
        accepted_relation_probabilities.append(model_relation_probability)
    return labels, {
        "pca_merge_candidates": float(candidates_seen),
        "pca_merge_reliable_candidates": float(reliable_candidates),
        "pca_merge_relation_vetoes": float(relation_vetoes),
        "pca_merges": float(merges),
        "pca_merge_mean_model_relation_probability": float(np.mean(
            accepted_relation_probabilities
        )) if accepted_relation_probabilities else 0.0,
        "pca_merge_mean_normal_similarity": float(np.mean(
            accepted_similarities
        )) if accepted_similarities else 0.0,
        "pca_merge_mean_normal_angle_degrees": float(np.mean([
            math.degrees(math.acos(float(np.clip(value, 0.0, 1.0))))
            for value in accepted_similarities
        ])) if accepted_similarities else 0.0,
        "pca_merge_mean_centroid_normal_projection": float(np.mean(
            accepted_projections
        )) if accepted_projections else 0.0,
    }


def _propagate_unresolved_nodes(
    graph: SparseVoxelGraph,
    node_labels: np.ndarray,
    config: C2RConfig,
    *,
    probability_threshold: float | None = None,
    minimum_support: int | None = None,
    margin_threshold: float | None = None,
    maximum_steps: int | None = None,
) -> Tuple[np.ndarray, int]:
    """同步局部传播；可在末尾用更宽松但仍带margin的参数填补空洞。"""
    probability_threshold = (
        config.inference_relation_probability
        if probability_threshold is None else float(probability_threshold)
    )
    minimum_support = (
        config.inference_min_support_edges
        if minimum_support is None else int(minimum_support)
    )
    margin_threshold = (
        config.inference_attach_margin
        if margin_threshold is None else float(margin_threshold)
    )
    maximum_steps = (
        config.inference_propagation_steps
        if maximum_steps is None else int(maximum_steps)
    )
    assigned_before = int(np.count_nonzero(node_labels))
    for _ in range(maximum_steps):
        left_label = node_labels[graph.edge_i]
        right_label = node_labels[graph.edge_j]
        relation_valid = (
            graph.relation_probability >= probability_threshold
        )
        left_unresolved = (left_label == 0) & (right_label > 0) & relation_valid
        right_unresolved = (right_label == 0) & (left_label > 0) & relation_valid
        candidate_nodes = np.concatenate((
            graph.edge_i[left_unresolved], graph.edge_j[right_unresolved],
        )).astype(np.int64, copy=False)
        candidate_regions = np.concatenate((
            right_label[left_unresolved], left_label[right_unresolved],
        )).astype(np.int64, copy=False)
        candidate_scores = np.concatenate((
            graph.relation_probability[left_unresolved],
            graph.relation_probability[right_unresolved],
        )).astype(np.float32, copy=False)
        if candidate_nodes.size == 0:
            break

        key_base = int(node_labels.max(initial=0)) + 1
        keys = candidate_nodes * max(key_base, 1) + candidate_regions
        unique_keys, inverse = np.unique(keys, return_inverse=True)
        support = np.bincount(inverse)
        mean_score = np.bincount(
            inverse, weights=candidate_scores
        ) / np.maximum(support, 1)
        nodes = unique_keys // max(key_base, 1)
        regions = unique_keys % max(key_base, 1)
        order = np.lexsort((-mean_score, nodes))
        ordered_nodes = nodes[order]
        starts = np.r_[0, np.flatnonzero(
            ordered_nodes[1:] != ordered_nodes[:-1]
        ) + 1]
        group_sizes = np.diff(np.r_[starts, order.size])
        best_positions = order[starts]
        best_nodes = nodes[best_positions]
        best_regions = regions[best_positions]
        best_scores = mean_score[best_positions]
        best_support = support[best_positions]
        second_scores = np.zeros_like(best_scores)
        has_second = group_sizes > 1
        second_scores[has_second] = mean_score[order[starts[has_second] + 1]]
        accepted = (
            (best_support >= minimum_support)
            & (best_scores >= probability_threshold)
            & ((best_scores - second_scores) >= margin_threshold)
        )
        if not np.any(accepted):
            break
        node_labels[best_nodes[accepted]] = best_regions[accepted]
    return node_labels, int(np.count_nonzero(node_labels)) - assigned_before


def partition_inference_graph_with_diagnostics(
    graph: SparseVoxelGraph,
    config: C2RConfig = CFG,
    *,
    on_core_partition: Callable[[SparseVoxelGraph, np.ndarray], None] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """关系/边界核心分区、局部传播、接口合并与末端填充，最后执行PCA几何簇合并。

    返回 (最终分割, PCA合并前分割, 诊断)。PCA合并前分割是核心连通、
    传播、可靠接口合并与末端填充完成之后、全局PCA法向夹角+重心法向
    投影距离合并之前的实例标签，用于对比该几何合并步骤的增益。
    """
    edge_boundary = 0.5 * (
        graph.boundary_probability[graph.edge_i]
        + graph.boundary_probability[graph.edge_j]
    )
    core_positive = (
        graph.relation_probability >= config.inference_core_relation_probability
    ) & (
        edge_boundary <= config.inference_core_max_boundary_probability
    )
    components = components_from_sparse_edges(
        graph.number_of_nodes,
        np.arange(graph.number_of_nodes, dtype=np.int64),
        graph.edge_i[core_positive],
        graph.edge_j[core_positive],
    )
    components.sort(key=lambda values: int(values.size), reverse=True)
    node_labels = np.zeros(graph.number_of_nodes, dtype=np.int32)
    next_label = 1
    for component in components:
        if component.size < config.inference_min_instance_voxels:
            continue
        node_labels[component] = next_label
        next_label += 1

    core_components_before_merge = int(np.unique(
        node_labels[node_labels > 0]
    ).size)
    core_assigned = int(np.count_nonzero(node_labels))
    if on_core_partition is not None:
        on_core_partition(graph, node_labels.copy())
    node_labels, first_propagated = _propagate_unresolved_nodes(
        graph, node_labels, config
    )
    interface_diagnostics = {"component_merge_candidates": 0.0, "component_merges": 0.0}
    second_propagated = 0
    if config.inference_component_merge_enabled:
        node_labels, interface_diagnostics = _merge_reliable_core_components(
            graph, node_labels, config
        )
        node_labels, second_propagated = _propagate_unresolved_nodes(
            graph, node_labels, config
        )
    # 最后只沿现有局部边填充仍未解析的薄弱前景点。它不能创建新实例，
    # 也不能跨越图中不存在的间隙，因此主要减少交叉/边缘处的0值空洞。
    node_labels, final_filled = _propagate_unresolved_nodes(
        graph,
        node_labels,
        config,
        probability_threshold=config.inference_final_fill_probability,
        minimum_support=1,
        margin_threshold=config.inference_final_fill_margin,
        maximum_steps=config.inference_final_fill_steps,
    )
    components_before_pca_merge = int(np.unique(
        node_labels[node_labels > 0]
    ).size)
    # 保存PCA几何合并前的状态：实例数与诊断量components_before_pca_merge一致。
    pre_pca_node_labels = node_labels.copy()
    # 该步骤严格位于当前最终分割之后，只改变实例ID，不参与Teacher记忆、
    # L_region或任何训练梯度。
    node_labels, pca_diagnostics = _merge_pca_aligned_clusters(
        graph, node_labels, config
    )
    core_components_after_merge = int(np.unique(
        node_labels[node_labels > 0]
    ).size)

    output = np.zeros(int(np.prod(graph.spatial_shape)), dtype=np.int64)
    resolved = node_labels > 0
    output[graph.linear_indices[resolved]] = node_labels[resolved]
    pre_pca_output = np.zeros_like(output)
    pre_resolved = pre_pca_node_labels > 0
    pre_pca_output[graph.linear_indices[pre_resolved]] = pre_pca_node_labels[
        pre_resolved
    ]
    diagnostics = {
        "graph_nodes": float(graph.number_of_nodes),
        "core_components_before_merge": float(core_components_before_merge),
        "components_before_pca_merge": float(components_before_pca_merge),
        "core_components_after_merge": float(core_components_after_merge),
        "core_assigned_fraction": float(core_assigned / max(graph.number_of_nodes, 1)),
        "final_assigned_fraction": float(np.count_nonzero(resolved) / max(graph.number_of_nodes, 1)),
        "relation_rejected_edge_fraction": float(
            np.mean(graph.relation_probability < config.inference_core_relation_probability)
        ) if graph.relation_probability.size else 0.0,
        "boundary_rejected_edge_fraction": float(np.mean(
            (graph.relation_probability >= config.inference_core_relation_probability)
            & (edge_boundary > config.inference_core_max_boundary_probability)
        )) if graph.relation_probability.size else 0.0,
        "propagated_nodes": float(first_propagated + second_propagated),
        "final_fill_nodes": float(final_filled),
        "component_merge_candidates": (
            interface_diagnostics["component_merge_candidates"]
            + pca_diagnostics["pca_merge_candidates"]
        ),
        "component_merges": (
            interface_diagnostics["component_merges"]
            + pca_diagnostics["pca_merges"]
        ),
        **pca_diagnostics,
    }
    return (
        output.reshape(graph.spatial_shape),
        pre_pca_output.reshape(graph.spatial_shape),
        diagnostics,
    )


def partition_inference_graph(
    graph: SparseVoxelGraph,
    config: C2RConfig = CFG,
) -> np.ndarray:
    return partition_inference_graph_with_diagnostics(graph, config)[0]


@torch.inference_mode()
def _predict_volume_graph(
    model: C2RUNet3Plus,
    binary: torch.Tensor,
    device: torch.device,
    config: C2RConfig = CFG,
    *,
    on_core_partition: Callable[[SparseVoxelGraph, np.ndarray], None] | None = None,
) -> Tuple[np.ndarray, np.ndarray, SparseVoxelGraph, Dict[str, float]]:
    model.eval()
    if binary.ndim == 4:
        binary = binary.unsqueeze(0)
    foreground_mask = binary[0, 0].detach().cpu() > 0.5
    binary = binary.to(device, non_blocking=True)
    output = model(binary)
    embedding = output.embedding
    boundary_logits = output.boundary_logits
    if config.inference_flip_tta:
        flipped_input = torch.flip(binary, dims=(4,))
        flipped_output = model(flipped_input)
        flipped_embedding = torch.flip(flipped_output.embedding, dims=(4,))
        flipped_boundary_logits = torch.flip(
            flipped_output.boundary_logits, dims=(4,)
        )
        embedding = torch.nn.functional.normalize(
            output.embedding + flipped_embedding,
            p=2,
            dim=1,
            eps=1e-6,
        )
        boundary_logits = 0.5 * (
            output.boundary_logits + flipped_boundary_logits
        )
    relation_scale, relation_bias, boundary_penalty = torch.stack((
        model.relation_scale,
        model.relation_bias,
        model.boundary_penalty,
    )).detach().float().cpu().tolist()
    graph = build_sparse_voxel_graph(
        foreground_mask=foreground_mask,
        embedding=embedding[0],
        boundary_probability=boundary_logits[0, 0],
        relation_scale=relation_scale,
        relation_bias=relation_bias,
        boundary_penalty=boundary_penalty,
        config=config,
        boundary_is_logits=True,
    )
    prediction, pre_pca_prediction, diagnostics = (
        partition_inference_graph_with_diagnostics(
            graph, config, on_core_partition=on_core_partition
        )
    )
    return prediction, pre_pca_prediction, graph, diagnostics


@torch.inference_mode()
def predict_volume(
    model: C2RUNet3Plus,
    binary: torch.Tensor,
    device: torch.device,
    config: C2RConfig = CFG,
) -> np.ndarray:
    prediction, _, _, _ = _predict_volume_graph(model, binary, device, config)
    return prediction


def _graph_validation_diagnostics(
    graph: SparseVoxelGraph,
    prediction: np.ndarray,
    clean: torch.Tensor,
    config: C2RConfig,
) -> Dict[str, float]:
    clean_numpy = clean.detach().cpu().numpy()
    node_labels = clean_numpy.reshape(-1)[graph.linear_indices]
    valid = (
        (node_labels[graph.edge_i] > 0)
        & (node_labels[graph.edge_j] > 0)
    )
    same = valid & (node_labels[graph.edge_i] == node_labels[graph.edge_j])
    different = valid & (~same)
    positive = graph.relation_probability >= config.inference_relation_probability

    def rate(mask: np.ndarray) -> float:
        return float(positive[mask].mean()) if np.any(mask) else 0.0

    return {
        "predicted_instances": float(np.unique(prediction[prediction > 0]).size),
        "ground_truth_instances": float(np.unique(clean_numpy[clean_numpy > 0]).size),
        "positive_edge_fraction": float(positive.mean()) if positive.size else 0.0,
        "same_instance_positive_edge_rate": rate(same),
        "cross_instance_positive_edge_rate": rate(different),
    }


@torch.inference_mode()
def evaluate_split(
    model: C2RUNet3Plus,
    split: str,
    device: torch.device,
    config: C2RConfig = CFG,
    save_directory: Path | None = None,
    *,
    save_pre_pca: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """评估一个划分；save_pre_pca=True时额外输出未经PCA几何合并的分割。

    save_pre_pca 是评估期诊断开关：为True时每个样本额外保存
    `{sample_id}.pre_pca.dat`——核心连通、传播、可靠接口合并与末端填充
    之后、全局PCA法向夹角+重心法向投影距离合并之前的实例标签，并在
    指标中附带`pre_pca_`前缀的实例指标用于前后对比。训练期每10轮验证
    保持默认False，不增加验证耗时，也不写额外文件。
    """
    loader = build_c2r_dataloader(split, config, shuffle=False)
    evaluator = InstanceMetricEvaluator()
    volume_results: List[Dict[str, float]] = []
    if save_directory is not None:
        save_directory.mkdir(parents=True, exist_ok=True)
    for batch in loader:
        sample_id = str(batch["sample_id"][0])
        prediction, pre_pca_prediction, graph, inference_diagnostics = (
            _predict_volume_graph(model, batch["binary"], device, config)
        )
        metrics = evaluator.evaluate(
            prediction=prediction,
            ground_truth=batch["clean"][0],
            foreground_mask=batch["clean_valid_mask"][0],
        )
        metrics = {
            "sample_id": sample_id,
            **metrics,
            **_graph_validation_diagnostics(
                graph, prediction, batch["clean"][0], config
            ),
            **inference_diagnostics,
        }
        if save_pre_pca:
            pre_metrics = evaluator.evaluate(
                prediction=pre_pca_prediction,
                ground_truth=batch["clean"][0],
                foreground_mask=batch["clean_valid_mask"][0],
            )
            metrics.update({
                f"pre_pca_{key}": value
                for key, value in pre_metrics.items()
            })
        volume_results.append(metrics)
        if save_directory is not None:
            prediction.astype(np.float32).tofile(save_directory / f"{sample_id}.dat")
            if save_pre_pca:
                pre_pca_prediction.astype(np.float32).tofile(
                    save_directory / f"{sample_id}.pre_pca.dat"
                )
    macro = macro_average_metrics(volume_results)
    for key in (
        "predicted_instances", "ground_truth_instances",
        "positive_edge_fraction", "same_instance_positive_edge_rate",
        "cross_instance_positive_edge_rate",
        "core_components_before_merge", "core_components_after_merge",
        "components_before_pca_merge",
        "core_assigned_fraction", "final_assigned_fraction",
        "relation_rejected_edge_fraction", "boundary_rejected_edge_fraction",
        "component_merge_candidates", "component_merges", "propagated_nodes",
        "final_fill_nodes",
        "pca_merge_candidates", "pca_merge_reliable_candidates",
        "pca_merge_relation_vetoes", "pca_merges",
        "pca_merge_mean_model_relation_probability",
        "pca_merge_mean_normal_similarity",
        "pca_merge_mean_normal_angle_degrees",
        "pca_merge_mean_centroid_normal_projection",
    ):
        macro[key] = float(np.mean([float(values[key]) for values in volume_results]))
    if save_pre_pca and volume_results:
        for key in volume_results[0]:
            if str(key).startswith("pre_pca_"):
                macro[key] = float(np.mean([
                    float(values[key]) for values in volume_results
                ]))
    return macro, volume_results


def _torch_load(path: Path, device: torch.device) -> Dict[str, object]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_inference_model(
    checkpoint_path: Path,
    device: torch.device,
    config: C2RConfig = CFG,
) -> C2RUNet3Plus:
    checkpoint = _torch_load(checkpoint_path, device)
    saved_config = checkpoint.get("config", {})
    saved_relation_version = saved_config.get("relation_design_version")
    saved_region_version = saved_config.get("region_design_version")
    if saved_relation_version != config.relation_design_version:
        raise RuntimeError(
            "检查点使用旧版点对关系公式，不能由当前C2R静默推理："
            f"saved={saved_relation_version}, current="
            f"{config.relation_design_version}。请使用新版程序重新训练。"
        )
    if saved_region_version != config.region_design_version:
        raise RuntimeError(
            "检查点未使用当前无训练桥接/PCA后处理区域规则，不能静默推理："
            f"saved={saved_region_version}, current="
            f"{config.region_design_version}。请使用新版程序重新训练。"
        )
    model = C2RUNet3Plus(config).to(device)
    state = checkpoint.get("inference_model")
    if state is None:
        state = checkpoint.get("teacher", {}).get("model")
    if state is None:
        state = checkpoint.get("model")
    if state is None:
        state = checkpoint.get("student")
    if state is None:
        raise KeyError("检查点不包含 inference_model/teacher/model/student")
    model.load_state_dict(state)
    model.eval()
    return model


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="C2R-FIS 验证、测试与预测")
    parser.add_argument("command", choices=("val", "test"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    model = load_inference_model(args.checkpoint, device)
    output = args.output or args.checkpoint.parent / f"{args.command}_predictions"
    macro, volumes = evaluate_split(
        model, args.command, device, CFG, output, save_pre_pca=True
    )
    result = {"split": args.command, "macro": macro, "volumes": volumes}
    metrics_path = output.parent / f"{args.command}_metrics.json"
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(macro, ensure_ascii=False, indent=2))
    print("predictions:", output)
    print("metrics:", metrics_path)


def run_self_test() -> None:
    shape = (8, 8, 8)
    config = CFG.with_updates(
        volume_shape=shape, inference_min_instance_voxels=2,
        inference_relation_probability=0.75,
    )
    from c2r_graph import build_sparse_voxel_graph
    foreground = torch.zeros(shape, dtype=torch.bool)
    foreground[1:4, 1:3, 1:3] = True
    foreground[5:7, 5:7, 5:7] = True
    embedding = torch.zeros(3, *shape)
    embedding[0, 1:4, 1:3, 1:3] = 1.0
    embedding[1, 5:7, 5:7, 5:7] = 1.0
    graph = build_sparse_voxel_graph(
        foreground_mask=foreground,
        embedding=embedding,
        boundary_probability=torch.zeros(shape),
        relation_scale=8.0,
        relation_bias=0.0,
        boundary_penalty=2.0,
        config=config,
    )
    labels = partition_inference_graph(graph, config)
    assert set(np.unique(labels).tolist()) == {0, 1, 2}
    assert np.all(labels[foreground.numpy()] > 0)
    # 一条低关系概率的边不能把两个完整实例合并成一条链。
    gap_graph = SparseVoxelGraph(
        spatial_shape=(1, 1, 10),
        linear_indices=np.arange(10, dtype=np.int64),
        coordinates=np.column_stack((
            np.zeros(10, dtype=np.int32),
            np.zeros(10, dtype=np.int32),
            np.arange(10, dtype=np.int32),
        )),
        embedding=np.zeros((10, 2), dtype=np.float32),
        boundary_probability=np.zeros(10, dtype=np.float32),
        label_a=np.zeros(10, dtype=np.uint16),
        label_b=np.zeros(10, dtype=np.uint16),
        edge_i=np.arange(9, dtype=np.int32),
        edge_j=np.arange(1, 10, dtype=np.int32),
        relation_probability=np.asarray(
            [0.95] * 4 + [0.5] + [0.95] * 4, dtype=np.float32
        ),
        must_link=np.zeros(9, dtype=bool),
        cannot_link=np.zeros(9, dtype=bool),
        conflict=np.zeros(9, dtype=bool),
        core_node_mask=np.zeros(10, dtype=bool),
    )
    gap_labels = partition_inference_graph(
        gap_graph,
        config.with_updates(
            volume_shape=(1, 1, 10), inference_min_instance_voxels=2
        ),
    )
    assert set(np.unique(gap_labels).tolist()) == {1, 2}
    # 多条中高置信接口边可以修复同一实例被核心阈值切开的情况。
    fragment_edge_i = np.asarray(
        [0, 1, 2, 3, 5, 6, 7, 8, 3, 4, 4], dtype=np.int32
    )
    fragment_edge_j = np.asarray(
        [1, 2, 3, 4, 6, 7, 8, 9, 5, 5, 6], dtype=np.int32
    )
    fragment_probability = np.asarray(
        [0.95] * 8 + [0.88, 0.88, 0.88], dtype=np.float32
    )
    fragment_graph = SparseVoxelGraph(
        spatial_shape=(1, 1, 10),
        linear_indices=np.arange(10, dtype=np.int64),
        coordinates=gap_graph.coordinates.copy(),
        embedding=np.zeros((10, 2), dtype=np.float32),
        boundary_probability=np.zeros(10, dtype=np.float32),
        label_a=np.zeros(10, dtype=np.uint16),
        label_b=np.zeros(10, dtype=np.uint16),
        edge_i=fragment_edge_i,
        edge_j=fragment_edge_j,
        relation_probability=fragment_probability,
        must_link=np.zeros(fragment_edge_i.size, dtype=bool),
        cannot_link=np.zeros(fragment_edge_i.size, dtype=bool),
        conflict=np.zeros(fragment_edge_i.size, dtype=bool),
        core_node_mask=np.zeros(10, dtype=bool),
    )
    fragment_labels, fragment_pre_labels, fragment_diagnostics = (
        partition_inference_graph_with_diagnostics(
            fragment_graph,
            config.with_updates(
                volume_shape=(1, 1, 10), inference_min_instance_voxels=2,
                inference_core_relation_probability=0.90,
            ),
        )
    )
    assert set(np.unique(fragment_labels).tolist()) == {1}
    assert fragment_diagnostics["component_merges"] == 1.0
    # 退化线状簇没有可靠PCA法向，PCA合并前后必须完全一致。
    assert np.array_equal(fragment_labels, fragment_pre_labels)
    disconnected_shape = (4, 10, 16)
    disconnected_foreground = torch.zeros(disconnected_shape, dtype=torch.bool)
    disconnected_foreground[1, 2:8, 2:6] = True
    disconnected_foreground[1, 2:8, 8:12] = True
    disconnected_embedding = torch.zeros(3, *disconnected_shape)
    disconnected_embedding[0, disconnected_foreground] = 1.0
    disconnected_graph = build_sparse_voxel_graph(
        foreground_mask=disconnected_foreground,
        embedding=disconnected_embedding,
        boundary_probability=torch.zeros(disconnected_shape),
        relation_scale=8.0,
        relation_bias=0.0,
        boundary_penalty=2.0,
        config=config.with_updates(volume_shape=disconnected_shape),
    )
    disconnected_labels, disconnected_pre_labels, disconnected_diagnostics = (
        partition_inference_graph_with_diagnostics(
            disconnected_graph,
            config.with_updates(
                volume_shape=disconnected_shape, inference_min_instance_voxels=2,
            ),
        )
    )
    assert set(np.unique(disconnected_labels).tolist()) == {0, 1}
    assert disconnected_diagnostics["pca_merges"] == 1.0
    # PCA合并前必须仍是两个实例；合并后只剩一个。
    assert set(np.unique(disconnected_pre_labels).tolist()) == {0, 1, 2}
    assert disconnected_diagnostics["components_before_pca_merge"] == 2.0

    # 同样的几何候选若具有方向相反的簇原型，模型关系概率接近0，必须
    # 否决PCA合并；这验证几何只能提名，不能覆盖模型的明确反对。
    veto_embedding = disconnected_graph.embedding.copy()
    veto_embedding[disconnected_graph.coordinates[:, 2] >= 8] *= -1.0
    veto_graph = replace(disconnected_graph, embedding=veto_embedding)
    veto_labels, _, veto_diagnostics = partition_inference_graph_with_diagnostics(
        veto_graph,
        config.with_updates(
            volume_shape=disconnected_shape,
            inference_min_instance_voxels=2,
            inference_pca_merge_relation_veto_enabled=True,
        ),
    )
    assert set(np.unique(veto_labels).tolist()) == {0, 1, 2}
    assert veto_diagnostics["pca_merge_relation_vetoes"] >= 1.0
    assert veto_diagnostics["pca_merges"] == 0.0

    # 反例：两个簇虽然接近，但全局法向正交，不得被PCA后处理误合并。
    orthogonal_shape = (12, 12, 12)
    orthogonal_foreground = torch.zeros(orthogonal_shape, dtype=torch.bool)
    orthogonal_foreground[2, 2:8, 2:8] = True
    orthogonal_foreground[2:8, 9, 2:8] = True
    orthogonal_embedding = torch.zeros(3, *orthogonal_shape)
    orthogonal_embedding[0, orthogonal_foreground] = 1.0
    orthogonal_graph = build_sparse_voxel_graph(
        foreground_mask=orthogonal_foreground,
        embedding=orthogonal_embedding,
        boundary_probability=torch.zeros(orthogonal_shape),
        relation_scale=8.0,
        relation_bias=0.0,
        boundary_penalty=2.0,
        config=config.with_updates(volume_shape=orthogonal_shape),
    )
    orthogonal_labels = np.where(
        orthogonal_graph.coordinates[:, 1] < 9, 1, 2
    ).astype(np.int32)
    orthogonal_merged, orthogonal_diagnostics = _merge_pca_aligned_clusters(
        orthogonal_graph,
        orthogonal_labels,
        config.with_updates(volume_shape=orthogonal_shape),
    )
    assert set(np.unique(orthogonal_merged).tolist()) == {1, 2}
    assert orthogonal_diagnostics["pca_merge_candidates"] >= 1.0
    assert orthogonal_diagnostics["pca_merges"] == 0.0

    # 反例：两个平行薄面法向一致，但重心法向投影为5个体素，超过默认3。
    parallel_foreground = torch.zeros(orthogonal_shape, dtype=torch.bool)
    parallel_foreground[2, 2:8, 2:8] = True
    parallel_foreground[7, 2:8, 2:8] = True
    parallel_embedding = torch.zeros(3, *orthogonal_shape)
    parallel_embedding[0, parallel_foreground] = 1.0
    parallel_graph = build_sparse_voxel_graph(
        foreground_mask=parallel_foreground,
        embedding=parallel_embedding,
        boundary_probability=torch.zeros(orthogonal_shape),
        relation_scale=8.0,
        relation_bias=0.0,
        boundary_penalty=2.0,
        config=config.with_updates(volume_shape=orthogonal_shape),
    )
    parallel_labels = np.where(
        parallel_graph.coordinates[:, 0] < 7, 1, 2
    ).astype(np.int32)
    parallel_merged, parallel_diagnostics = _merge_pca_aligned_clusters(
        parallel_graph,
        parallel_labels,
        config.with_updates(volume_shape=orthogonal_shape),
    )
    assert set(np.unique(parallel_merged).tolist()) == {1, 2}
    assert parallel_diagnostics["pca_merges"] == 0.0
    print("C2R inference self-test passed.")
    print("instances:", int(labels.max()))
    print("fragment repair merges:", fragment_diagnostics["component_merges"])
    print("PCA final merges:", disconnected_diagnostics["pca_merges"])
    print("PCA model-relation vetoes:", veto_diagnostics["pca_merge_relation_vetoes"])
    print("pre-PCA instances:", int(disconnected_pre_labels.max()))
    print("orthogonal PCA merges:", orthogonal_diagnostics["pca_merges"])
    print("separated parallel merges:", parallel_diagnostics["pca_merges"])


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        run_cli()

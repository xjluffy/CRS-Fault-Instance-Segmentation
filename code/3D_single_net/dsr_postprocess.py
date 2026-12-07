import argparse
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from sklearn.metrics import adjusted_rand_score

from dsr_augment import SpatialTransform3D
from dsr_config import CFG
from dsr_mean_shift import SpatialStratifiedMeanShift
from dsr_sparse_graph import SparseRelationGraphClusterer


@dataclass
class ClusterResult:
    """一个三维体的实例聚类结果。"""

    labels: torch.Tensor
    cluster_centers: torch.Tensor

    number_of_clusters: int
    number_of_foreground_points: int
    was_subsampled: bool
    number_of_fit_points: int
    number_of_core_points: int = 0
    number_of_propagated_points: int = 0
    number_of_fallback_points: int = 0
    clustering_backend: str = "mean_shift"


class MeanShiftInstanceClusterer:
    """
    将六维实例嵌入转换为三维实例标签。

    输入：
        embedding:       [C,D,H,W]
        foreground_mask: [D,H,W]

    输出：
        labels: [D,H,W]

    约定：
        0   表示背景
        1~K 表示预测实例
    """

    def __init__(
        self,
        bandwidth: float = CFG.mean_shift_bandwidth,
        max_fit_points: int = CFG.mean_shift_max_fit_points,
        assignment_chunk_size: int = (
            CFG.mean_shift_assignment_chunk
        ),
        spatial_bin_size: int = (
            CFG.mean_shift_spatial_bin_size
        ),
        random_seed: int = CFG.random_seed,
        refinement_enabled: bool = (
            CFG.postprocess_refinement_enabled
        ),
        core_distance_ratio: float = (
            CFG.postprocess_core_distance_ratio
        ),
        core_margin_ratio: float = (
            CFG.postprocess_core_margin_ratio
        ),
        min_core_points_per_cluster: int = (
            CFG.postprocess_min_core_points_per_cluster
        ),
        propagation_iterations: int = (
            CFG.postprocess_propagation_iterations
        ),
        min_propagation_neighbors: int = (
            CFG.postprocess_min_propagation_neighbors
        ),
        embedding_distance_weight: float = (
            CFG.postprocess_embedding_distance_weight
        ),
        partition_backend: str = CFG.teacher_partition_backend,
    ):
        self.bandwidth = float(bandwidth)
        self.max_fit_points = int(
            max_fit_points
        )

        self.assignment_chunk_size = int(
            assignment_chunk_size
        )

        self.random_seed = int(
            random_seed
        )
        self.spatial_bin_size = int(
            spatial_bin_size
        )
        self.refinement_enabled = bool(
            refinement_enabled
        )
        self.core_distance_ratio = float(
            core_distance_ratio
        )
        self.core_margin_ratio = float(
            core_margin_ratio
        )
        self.min_core_points_per_cluster = int(
            min_core_points_per_cluster
        )
        self.propagation_iterations = int(
            propagation_iterations
        )
        self.min_propagation_neighbors = int(
            min_propagation_neighbors
        )
        self.embedding_distance_weight = float(
            embedding_distance_weight
        )
        self.partition_backend = str(partition_backend)
        if self.partition_backend not in {
            "mean_shift",
            "sparse_relation_graph",
        }:
            raise ValueError("partition_backend必须是mean_shift或sparse_relation_graph")

        if self.core_distance_ratio <= 0.0:
            raise ValueError("core_distance_ratio 必须大于0")

        if self.core_margin_ratio < 0.0:
            raise ValueError("core_margin_ratio 不能小于0")

        if self.min_core_points_per_cluster <= 0:
            raise ValueError("min_core_points_per_cluster 必须大于0")

        if self.propagation_iterations < 0:
            raise ValueError("propagation_iterations 不能小于0")

        if not 1 <= self.min_propagation_neighbors <= 6:
            raise ValueError("min_propagation_neighbors 必须位于[1,6]")

        if self.embedding_distance_weight < 0.0:
            raise ValueError("embedding_distance_weight 不能小于0")

        self._point_clusterer = (
            SpatialStratifiedMeanShift(
                bandwidth=self.bandwidth,
                max_fit_points=self.max_fit_points,
                assignment_chunk_size=(
                    self.assignment_chunk_size
                ),
                spatial_bin_size=(
                    self.spatial_bin_size
                ),
                random_seed=self.random_seed,
            )
        )
        self._graph_clusterer = SparseRelationGraphClusterer(
            min_core_points=self.min_core_points_per_cluster,
        )

    def cluster_points(
        self,
        embeddings: torch.Tensor,
        sample_id: str,
        seed_epoch: int = 0,
        foreground_indices: Optional[
            torch.Tensor
        ] = None,
        spatial_shape: Optional[
            Sequence[int]
        ] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """
        对前景点嵌入执行 MeanShift。

        embeddings:
            CPU Tensor，[N,C]

        foreground_indices / spatial_shape:
            当前景点超过 max_fit_points 时必须提供，用于
            体素空间分层抽样。

        返回：
            point_labels:    [N]，编号从1开始
            cluster_centers: [K,C]
            was_subsampled
        """
        result = self._point_clusterer.cluster(
            embeddings=embeddings,
            sample_id=sample_id,
            seed_epoch=seed_epoch,
            foreground_indices=foreground_indices,
            spatial_shape=spatial_shape,
        )

        return (
            result.point_labels,
            result.cluster_centers,
            result.was_subsampled,
        )

    @staticmethod
    def _six_neighbour_indices(
        linear_indices: torch.Tensor,
        spatial_shape: Sequence[int],
    ) -> torch.Tensor:
        """返回每个展平体素的六邻域索引，越界位置记为-1。"""
        depth, height, width = (
            int(value) for value in spatial_shape
        )
        plane = height * width

        coordinate_d = linear_indices // plane
        remainder = linear_indices % plane
        coordinate_h = remainder // width
        coordinate_w = remainder % width

        invalid = torch.full_like(linear_indices, -1)
        neighbours = (
            torch.where(
                coordinate_d > 0,
                linear_indices - plane,
                invalid,
            ),
            torch.where(
                coordinate_d + 1 < depth,
                linear_indices + plane,
                invalid,
            ),
            torch.where(
                coordinate_h > 0,
                linear_indices - width,
                invalid,
            ),
            torch.where(
                coordinate_h + 1 < height,
                linear_indices + width,
                invalid,
            ),
            torch.where(
                coordinate_w > 0,
                linear_indices - 1,
                invalid,
            ),
            torch.where(
                coordinate_w + 1 < width,
                linear_indices + 1,
                invalid,
            ),
        )

        return torch.stack(neighbours, dim=1)

    def _select_high_confidence_cores(
        self,
        embeddings: torch.Tensor,
        initial_labels: torch.Tensor,
        cluster_centers: torch.Tensor,
    ) -> torch.Tensor:
        """
        根据“离所属中心近、离竞争中心远”选取高置信核心。

        每个实例至少保留少量离所属中心最近的种子，避免小实例
        因绝对阈值没有核心而在传播阶段消失。
        """
        number_of_points = int(embeddings.shape[0])
        number_of_clusters = int(cluster_centers.shape[0])

        if number_of_points == 0:
            return torch.zeros(0, dtype=torch.bool)

        if number_of_clusters <= 1:
            return torch.ones(number_of_points, dtype=torch.bool)

        if torch.any(initial_labels <= 0) or torch.any(
            initial_labels > number_of_clusters
        ):
            raise ValueError("MeanShift 点标签超出聚类中心范围")

        assigned_center_indices = initial_labels.long() - 1
        assigned_centers = cluster_centers[
            assigned_center_indices
        ]
        assigned_distances = torch.linalg.vector_norm(
            embeddings - assigned_centers,
            dim=1,
        )

        competitor_distances = torch.empty(
            number_of_points,
            dtype=torch.float32,
        )

        chunk_size = max(1, self.assignment_chunk_size)
        for start in range(0, number_of_points, chunk_size):
            end = min(start + chunk_size, number_of_points)
            distances = torch.cdist(
                embeddings[start:end],
                cluster_centers,
            )
            row_indices = torch.arange(end - start)
            distances[
                row_indices,
                assigned_center_indices[start:end],
            ] = float("inf")
            competitor_distances[start:end] = distances.min(dim=1).values

        distance_threshold = (
            self.core_distance_ratio * self.bandwidth
        )
        margin_threshold = (
            self.core_margin_ratio * self.bandwidth
        )
        margins = competitor_distances - assigned_distances

        core_mask = (
            (assigned_distances <= distance_threshold)
            & (margins >= margin_threshold)
        )

        for cluster_label in range(1, number_of_clusters + 1):
            cluster_positions = torch.nonzero(
                initial_labels == cluster_label,
                as_tuple=False,
            ).squeeze(1)

            if cluster_positions.numel() == 0:
                continue

            required = min(
                self.min_core_points_per_cluster,
                int(cluster_positions.numel()),
            )
            current = int(core_mask[cluster_positions].sum().item())

            if current >= required:
                continue

            closest_order = torch.argsort(
                assigned_distances[cluster_positions]
            )
            forced_positions = cluster_positions[
                closest_order[:required]
            ]
            core_mask[forced_positions] = True

        return core_mask

    def _refine_ambiguous_points(
        self,
        embeddings: torch.Tensor,
        foreground_indices: torch.Tensor,
        spatial_shape: Sequence[int],
        initial_labels: torch.Tensor,
        cluster_centers: torch.Tensor,
    ) -> Tuple[torch.Tensor, int, int, int]:
        """
        固定高置信核心，并把模糊点向六邻域稳定实例传播。

        邻域候选先按已解析邻居数量投票，再以点到候选中心的
        嵌入距离打破平票。传播条件不足的点保留原MeanShift标签，
        因而不会产生前景未标号或删除小实例的问题。
        """
        initial_labels = initial_labels.detach().long().cpu()
        embeddings = embeddings.detach().float().cpu()
        foreground_indices = foreground_indices.detach().long().cpu()
        cluster_centers = cluster_centers.detach().float().cpu()

        number_of_points = int(initial_labels.numel())
        if number_of_points == 0:
            return initial_labels, 0, 0, 0

        if not self.refinement_enabled:
            return initial_labels, number_of_points, 0, 0

        core_mask = self._select_high_confidence_cores(
            embeddings=embeddings,
            initial_labels=initial_labels,
            cluster_centers=cluster_centers,
        )

        refined_labels = initial_labels.clone()
        resolved_points = core_mask.clone()
        total_voxels = int(np.prod(tuple(spatial_shape)))
        resolved_dense_labels = torch.zeros(
            total_voxels,
            dtype=torch.long,
        )
        resolved_dense_labels[
            foreground_indices[core_mask]
        ] = initial_labels[core_mask]

        propagated_count = 0
        bandwidth = max(self.bandwidth, 1e-8)

        for _ in range(self.propagation_iterations):
            unresolved_positions = torch.nonzero(
                ~resolved_points,
                as_tuple=False,
            ).squeeze(1)

            if unresolved_positions.numel() == 0:
                break

            unresolved_linear = foreground_indices[
                unresolved_positions
            ]
            neighbour_indices = self._six_neighbour_indices(
                unresolved_linear,
                spatial_shape,
            )
            valid_neighbours = neighbour_indices >= 0
            safe_neighbour_indices = neighbour_indices.clamp_min(0)
            candidate_labels = resolved_dense_labels[
                safe_neighbour_indices
            ]
            candidate_labels[~valid_neighbours] = 0
            candidate_valid = candidate_labels > 0

            if not torch.any(candidate_valid):
                break

            # 每个邻居槽位代表一个候选标签；相同标签在六邻域
            # 中出现几次，就是该槽位的空间支持度。
            equal_labels = (
                candidate_labels.unsqueeze(2)
                == candidate_labels.unsqueeze(1)
            )
            supports = (
                equal_labels
                & candidate_valid.unsqueeze(2)
                & candidate_valid.unsqueeze(1)
            ).sum(dim=2)

            safe_center_indices = (
                candidate_labels.clamp_min(1) - 1
            )
            candidate_centers = cluster_centers[
                safe_center_indices
            ]
            point_embeddings = embeddings[
                unresolved_positions
            ].unsqueeze(1)
            candidate_distances = torch.linalg.vector_norm(
                point_embeddings - candidate_centers,
                dim=2,
            )

            scores = supports.float() - (
                self.embedding_distance_weight
                * candidate_distances
                / bandwidth
            )
            scores[~candidate_valid] = float("-inf")
            best_slots = scores.argmax(dim=1)
            row_indices = torch.arange(
                unresolved_positions.numel()
            )
            best_support = supports[
                row_indices,
                best_slots,
            ]
            accepted = (
                best_support
                >= self.min_propagation_neighbors
            )

            if not torch.any(accepted):
                break

            accepted_positions = unresolved_positions[accepted]
            accepted_labels = candidate_labels[
                row_indices[accepted],
                best_slots[accepted],
            ]
            accepted_linear = foreground_indices[
                accepted_positions
            ]

            refined_labels[accepted_positions] = accepted_labels
            resolved_points[accepted_positions] = True
            resolved_dense_labels[accepted_linear] = accepted_labels
            propagated_count += int(accepted.sum().item())

        core_count = int(core_mask.sum().item())
        fallback_count = number_of_points - core_count - propagated_count

        return (
            refined_labels,
            core_count,
            propagated_count,
            fallback_count,
        )

    @torch.no_grad()
    def cluster_volume(
        self,
        embedding: torch.Tensor,
        foreground_mask: torch.Tensor,
        sample_id: str,
        seed_epoch: int = 0,
    ) -> ClusterResult:
        """
        聚类一个三维体。

        embedding:
            [C,D,H,W]，也允许 [1,C,D,H,W]

        foreground_mask:
            [D,H,W]，也允许 [1,D,H,W]
        """
        if embedding.ndim == 5:
            if embedding.shape[0] != 1:
                raise ValueError(
                    "cluster_volume 只处理一个样本"
                )

            embedding = embedding[0]

        if foreground_mask.ndim == 4:
            if foreground_mask.shape[0] != 1:
                raise ValueError(
                    "cluster_volume 只处理一个样本"
                )

            foreground_mask = (
                foreground_mask[0]
            )

        if embedding.ndim != 4:
            raise ValueError(
                "embedding 必须是 [C,D,H,W]"
            )

        if foreground_mask.ndim != 3:
            raise ValueError(
                "foreground_mask 必须是 [D,H,W]"
            )

        if (
            tuple(embedding.shape[-3:])
            != tuple(foreground_mask.shape)
        ):
            raise ValueError(
                "embedding 和 foreground_mask "
                "空间尺寸不一致"
            )

        embedding_cpu = (
            embedding
            .detach()
            .float()
            .cpu()
        )

        foreground_cpu = (
            foreground_mask
            .detach()
            .bool()
            .cpu()
        )

        flattened_foreground = (
            foreground_cpu.reshape(-1)
        )

        flattened_embedding = (
            embedding_cpu
            .permute(1, 2, 3, 0)
            .reshape(
                -1,
                embedding_cpu.shape[0],
            )
        )

        foreground_embeddings = (
            flattened_embedding[
                flattened_foreground
            ]
        )

        foreground_indices = torch.nonzero(
            flattened_foreground,
            as_tuple=False,
        ).squeeze(1).long()

        if foreground_indices.numel() == 0:
            return ClusterResult(
                labels=torch.zeros_like(foreground_cpu, dtype=torch.long),
                cluster_centers=torch.empty(
                    0, embedding_cpu.shape[0], dtype=torch.float32
                ),
                number_of_clusters=0,
                number_of_foreground_points=0,
                was_subsampled=False,
                number_of_fit_points=0,
                clustering_backend=self.partition_backend,
            )

        if self.partition_backend == "sparse_relation_graph":
            graph_result = self._graph_clusterer.cluster(
                embeddings=foreground_embeddings,
                foreground_indices=foreground_indices,
                spatial_shape=foreground_cpu.shape,
            )
            refined_point_labels = graph_result.point_labels.clone()
            cluster_centers = graph_result.cluster_centers
            unresolved = refined_point_labels <= 0
            number_of_fallback_points = int(unresolved.sum().item())
            # 推理输出必须保留binary给出的全部前景。极少数没有可靠
            # 图路径的点只在最终输出阶段回退到最近核心中心；这些点
            # 不会反向进入训练期Lvar/Ldist。
            if number_of_fallback_points > 0:
                if cluster_centers.shape[0] == 0:
                    raise RuntimeError("稀疏图推理没有形成任何核心实例")
                unresolved_positions = torch.nonzero(
                    unresolved, as_tuple=False
                ).squeeze(1)
                for start in range(
                    0, unresolved_positions.numel(), self.assignment_chunk_size
                ):
                    positions = unresolved_positions[
                        start : start + self.assignment_chunk_size
                    ]
                    distances = torch.cdist(
                        foreground_embeddings[positions], cluster_centers
                    )
                    refined_point_labels[positions] = (
                        distances.argmin(dim=1).long() + 1
                    )
            number_of_core_points = graph_result.number_of_core_points
            number_of_propagated_points = (
                graph_result.number_of_propagated_points
            )
            was_subsampled = False
            number_of_fit_points = int(foreground_indices.numel())
        else:
            (
                point_labels,
                cluster_centers,
                was_subsampled,
            ) = self.cluster_points(
                embeddings=foreground_embeddings,
                sample_id=sample_id,
                seed_epoch=seed_epoch,
                foreground_indices=foreground_indices,
                spatial_shape=foreground_cpu.shape,
            )
            (
                refined_point_labels,
                number_of_core_points,
                number_of_propagated_points,
                number_of_fallback_points,
            ) = self._refine_ambiguous_points(
                embeddings=foreground_embeddings,
                foreground_indices=foreground_indices,
                spatial_shape=foreground_cpu.shape,
                initial_labels=point_labels,
                cluster_centers=cluster_centers,
            )
            number_of_fit_points = min(
                int(flattened_foreground.sum()), self.max_fit_points
            )

        dense_labels = torch.zeros(
            flattened_foreground.shape[0],
            dtype=torch.long,
        )

        dense_labels[
            flattened_foreground
        ] = refined_point_labels.long()

        dense_labels = dense_labels.reshape(
            foreground_cpu.shape
        )

        number_of_clusters = int(
            cluster_centers.shape[0]
        )

        return ClusterResult(
            labels=dense_labels,
            cluster_centers=(
                cluster_centers
            ),
            number_of_clusters=(
                number_of_clusters
            ),
            number_of_foreground_points=int(
                flattened_foreground.sum()
            ),
            was_subsampled=was_subsampled,
            number_of_fit_points=number_of_fit_points,
            number_of_core_points=number_of_core_points,
            number_of_propagated_points=(
                number_of_propagated_points
            ),
            number_of_fallback_points=(
                number_of_fallback_points
            ),
            clustering_backend=self.partition_backend,
        )

    @torch.no_grad()
    def cluster_batch(
        self,
        embeddings: torch.Tensor,
        foreground_masks: torch.Tensor,
        sample_ids: Sequence[str],
        seed_epoch: int = 0,
    ) -> Tuple[
        torch.Tensor,
        List[ClusterResult],
    ]:
        """
        聚类一个 batch。

        embeddings:
            [B,C,D,H,W]

        foreground_masks:
            [B,D,H,W]

        返回：
            dense_labels: [B,D,H,W]
            results: 每个样本的详细结果
        """
        if embeddings.ndim != 5:
            raise ValueError(
                "embeddings 必须是 [B,C,D,H,W]"
            )

        if foreground_masks.ndim != 4:
            raise ValueError(
                "foreground_masks 必须是 [B,D,H,W]"
            )

        batch_size = embeddings.shape[0]

        if foreground_masks.shape[0] != batch_size:
            raise ValueError(
                "embedding 和 mask 的 batch 不一致"
            )

        if len(sample_ids) != batch_size:
            raise ValueError(
                "sample_ids 数量与 batch_size 不一致"
            )

        results = []

        for batch_index in range(batch_size):
            result = self.cluster_volume(
                embedding=embeddings[
                    batch_index
                ],
                foreground_mask=(
                    foreground_masks[
                        batch_index
                    ]
                ),
                sample_id=str(
                    sample_ids[batch_index]
                ),
                seed_epoch=seed_epoch,
            )

            results.append(result)

        dense_labels = torch.stack(
            [
                result.labels
                for result in results
            ],
            dim=0,
        )

        return dense_labels, results


def run_self_test() -> None:
    shape = (10, 10, 10)

    embedding = torch.zeros(
        CFG.embedding_dim,
        *shape,
        dtype=torch.float32,
    )

    foreground = torch.zeros(
        shape,
        dtype=torch.bool,
    )

    instance_1 = torch.zeros_like(
        foreground
    )
    instance_1[1:5, 2:6, 2:6] = True

    instance_2 = torch.zeros_like(
        foreground
    )
    instance_2[5:9, 2:6, 2:6] = True

    foreground = (
        instance_1 | instance_2
    )

    # 两个在嵌入空间中明显分开的实例。
    embedding[
        :,
        instance_1,
    ] = 0.0

    embedding[
        :,
        instance_2,
    ] = 3.0

    clusterer = MeanShiftInstanceClusterer(
        bandwidth=0.6,
        max_fit_points=1000,
        assignment_chunk_size=100,
        random_seed=CFG.random_seed,
    )

    result = clusterer.cluster_volume(
        embedding=embedding,
        foreground_mask=foreground,
        sample_id="syn_postprocess_test",
        seed_epoch=5,
    )

    if result.number_of_clusters != 2:
        raise AssertionError(
            "应得到2个实例，实际得到"
            f"{result.number_of_clusters}个"
        )

    if not torch.all(
        result.labels[foreground] > 0
    ):
        raise AssertionError(
            "部分前景点没有实例编号"
        )

    if not torch.all(
        result.labels[~foreground] == 0
    ):
        raise AssertionError(
            "背景点被错误分配了实例编号"
        )

    # ----------------------------------------------
    # 高置信核心与模糊点局部传播
    # ----------------------------------------------
    refine_shape = (5, 5, 5)
    refine_indices = torch.arange(
        int(np.prod(refine_shape)),
        dtype=torch.long,
    )
    refine_coordinates_d = refine_indices // (
        refine_shape[1] * refine_shape[2]
    )
    refine_initial_labels = torch.where(
        refine_coordinates_d < 3,
        torch.ones_like(refine_indices),
        torch.full_like(refine_indices, 2),
    )
    refine_embeddings = torch.where(
        (refine_coordinates_d < 3).unsqueeze(1),
        torch.zeros(
            refine_indices.numel(),
            CFG.embedding_dim,
        ),
        torch.full(
            (
                refine_indices.numel(),
                CFG.embedding_dim,
            ),
            2.0,
        ),
    )
    ambiguous_linear = 1 * 25 + 2 * 5 + 2
    refine_initial_labels[ambiguous_linear] = 2
    refine_embeddings[ambiguous_linear] = 1.1
    refine_centers = torch.stack(
        (
            torch.zeros(CFG.embedding_dim),
            torch.full((CFG.embedding_dim,), 2.0),
        ),
        dim=0,
    )

    (
        refined_labels,
        refined_core_count,
        refined_propagated_count,
        refined_fallback_count,
    ) = clusterer._refine_ambiguous_points(
        embeddings=refine_embeddings,
        foreground_indices=refine_indices,
        spatial_shape=refine_shape,
        initial_labels=refine_initial_labels,
        cluster_centers=refine_centers,
    )

    if int(refined_labels[ambiguous_linear]) != 1:
        raise AssertionError("模糊点没有传播到局部高置信实例")

    if refined_propagated_count < 1:
        raise AssertionError("模糊点局部传播没有实际生效")

    if (
        refined_core_count
        + refined_propagated_count
        + refined_fallback_count
        != refine_indices.numel()
    ):
        raise AssertionError("核心/传播/回退点数统计不守恒")

    # ----------------------------------------------
    # 空间变换后聚类关系必须保持不变
    # ----------------------------------------------
    transform = SpatialTransform3D(
        permutation=(2, 0, 1),
        flips=(True, False, True),
    )

    transformed_embedding = transform.apply(
        embedding
    )

    transformed_foreground = transform.apply(
        foreground
    )

    transformed_result = (
        clusterer.cluster_volume(
            embedding=transformed_embedding,
            foreground_mask=(
                transformed_foreground
            ),
            sample_id=(
                "syn_postprocess_test"
            ),
            seed_epoch=5,
        )
    )

    recovered_labels = transform.invert(
        transformed_result.labels
    )

    relation_ari = adjusted_rand_score(
        result.labels[
            foreground
        ].numpy(),
        recovered_labels[
            foreground
        ].numpy(),
    )

    if not np.isclose(
        relation_ari,
        1.0,
    ):
        raise AssertionError(
            "空间变换前后聚类关系不一致"
        )

    # ----------------------------------------------
    # 空前景
    # ----------------------------------------------
    empty_result = clusterer.cluster_volume(
        embedding=torch.zeros_like(
            embedding
        ),
        foreground_mask=torch.zeros_like(
            foreground
        ),
        sample_id="empty",
        seed_epoch=0,
    )

    if empty_result.number_of_clusters != 0:
        raise AssertionError(
            "空前景不应产生实例"
        )

    if torch.any(empty_result.labels != 0):
        raise AssertionError(
            "空前景输出应全部为0"
        )

    # ----------------------------------------------
    # Batch 接口
    # ----------------------------------------------
    batch_embeddings = torch.stack(
        (
            embedding,
            transformed_embedding,
        ),
        dim=0,
    )

    batch_masks = torch.stack(
        (
            foreground,
            transformed_foreground,
        ),
        dim=0,
    )

    batch_labels, batch_results = (
        clusterer.cluster_batch(
            embeddings=batch_embeddings,
            foreground_masks=batch_masks,
            sample_ids=(
                "sample_1",
                "sample_2",
            ),
            seed_epoch=0,
        )
    )

    if batch_labels.shape != (
        2,
        *shape,
    ):
        raise AssertionError(
            "batch 聚类输出形状错误"
        )

    if len(batch_results) != 2:
        raise AssertionError(
            "batch 结果数量错误"
        )

    # ----------------------------------------------
    # 与 EMATeacherManager 的实现做数值一致性检查
    # ----------------------------------------------
    from dsr_ema_teacher import (
        EMATeacherManager,
        TinyEmbeddingNetwork,
    )

    tiny_network = TinyEmbeddingNetwork()

    teacher_manager = EMATeacherManager(
        student_model=tiny_network,
        mean_shift_bandwidth=0.6,
        max_mean_shift_points=1000,
        mean_shift_assignment_chunk=100,
        random_seed=CFG.random_seed,
    )

    foreground_embeddings = (
        embedding
        .permute(1, 2, 3, 0)
        .reshape(
            -1,
            CFG.embedding_dim,
        )[foreground.reshape(-1)]
    )

    (
        teacher_point_labels,
        teacher_cluster_count,
        teacher_was_subsampled,
    ) = teacher_manager._run_mean_shift(
        embeddings=foreground_embeddings,
        sample_id="same_implementation",
        epoch=5,
    )

    (
        inference_point_labels,
        inference_centers,
        inference_was_subsampled,
    ) = clusterer.cluster_points(
        embeddings=foreground_embeddings,
        sample_id="same_implementation",
        seed_epoch=5,
    )

    if not torch.equal(
        teacher_point_labels,
        inference_point_labels,
    ):
        raise AssertionError(
            "Teacher 和推理 MeanShift 标签不一致"
        )

    if (
        teacher_cluster_count
        != inference_centers.shape[0]
    ):
        raise AssertionError(
            "Teacher 和推理聚类数不一致"
        )

    if (
        teacher_was_subsampled
        != inference_was_subsampled
    ):
        raise AssertionError(
            "Teacher 和推理抽样状态不一致"
        )

    print("MeanShiftInstanceClusterer self-test passed.")
    print(
        "foreground points       :",
        result.number_of_foreground_points,
    )
    print(
        "number of clusters      :",
        result.number_of_clusters,
    )
    print(
        "cluster centers shape   :",
        tuple(
            result.cluster_centers.shape
        ),
    )
    print(
        "core/propagated/fallback:",
        result.number_of_core_points,
        "/",
        result.number_of_propagated_points,
        "/",
        result.number_of_fallback_points,
    )
    print(
        "background remains zero :",
        True,
    )
    print(
        "spatial relation ARI    :",
        relation_ari,
    )
    print(
        "empty foreground handled:",
        True,
    )
    print(
        "batch output shape      :",
        tuple(batch_labels.shape),
    )
    print(
        "teacher/inference equal :",
        True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DSR-FIS MeanShift 后处理自检"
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

import argparse
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    min_weight_full_bipartite_matching,
)
from sklearn.metrics import adjusted_rand_score

from dsr_augment import SpatialTransform3D
from dsr_config import CFG
from dsr_mean_shift import (
    PointClusteringResult,
    SpatialStratifiedMeanShift,
)
from dsr_pair_sampler import (
    DualSourcePairSampler,
    SparsePairBatch,
)
from dsr_sparse_graph import SparseRelationGraphClusterer


@dataclass
class TeacherSnapshot:
    """
    某个样本在一次关系记忆更新时的教师快照。

    foreground_indices:
        原始坐标中前景体素的线性位置，[N]。

    embeddings:
        对应前景位置的教师嵌入，[N,C]。

    partition_labels:
        MeanShift 临时实例编号，[N]。
    """

    epoch: int
    spatial_shape: Tuple[int, int, int]

    foreground_indices: torch.Tensor
    embeddings: torch.Tensor
    partition_labels: torch.Tensor
    core_point_mask: torch.Tensor
    point_confidence: torch.Tensor
    membership_labels: torch.Tensor
    membership_probabilities: torch.Tensor
    cluster_centers: torch.Tensor

    number_of_clusters: int
    mean_shift_was_subsampled: bool
    number_of_fit_points: int
    clustering_mode: str
    number_of_core_points: int
    number_of_propagated_points: int
    number_of_unresolved_points: int
    graph_number_of_edges: int = 0
    graph_constraint_violation_ratio: float = 0.0
    graph_mean_membership_entropy: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "spatial_shape": self.spatial_shape,
            "foreground_indices": (
                self.foreground_indices
            ),
            "embeddings": self.embeddings,
            "partition_labels": (
                self.partition_labels
            ),
            "core_point_mask": self.core_point_mask,
            "point_confidence": self.point_confidence,
            "membership_labels": self.membership_labels,
            "membership_probabilities": self.membership_probabilities,
            "cluster_centers": (
                self.cluster_centers
            ),
            "number_of_clusters": (
                self.number_of_clusters
            ),
            "mean_shift_was_subsampled": (
                self.mean_shift_was_subsampled
            ),
            "number_of_fit_points": (
                self.number_of_fit_points
            ),
            "clustering_mode": (
                self.clustering_mode
            ),
            "number_of_core_points": self.number_of_core_points,
            "number_of_propagated_points": (
                self.number_of_propagated_points
            ),
            "number_of_unresolved_points": (
                self.number_of_unresolved_points
            ),
            "graph_number_of_edges": self.graph_number_of_edges,
            "graph_constraint_violation_ratio": (
                self.graph_constraint_violation_ratio
            ),
            "graph_mean_membership_entropy": (
                self.graph_mean_membership_entropy
            ),
        }

    @classmethod
    def from_dict(
        cls,
        state: Dict[str, Any],
    ) -> "TeacherSnapshot":
        embeddings = state["embeddings"].cpu()
        partition_labels = state[
            "partition_labels"
        ].cpu()

        core_point_mask = state.get(
            "core_point_mask"
        )
        if core_point_mask is None:
            core_point_mask = partition_labels > 0

        point_confidence = state.get(
            "point_confidence"
        )
        if point_confidence is None:
            point_confidence = (
                partition_labels > 0
            ).float()

        membership_labels = state.get("membership_labels")
        membership_probabilities = state.get(
            "membership_probabilities"
        )
        if membership_labels is None or membership_probabilities is None:
            membership_labels = torch.zeros(
                len(partition_labels), 2, dtype=torch.long
            )
            membership_probabilities = torch.zeros(
                len(partition_labels), 2, dtype=torch.float32
            )
            assigned = partition_labels > 0
            membership_labels[assigned, 0] = partition_labels[assigned].long()
            membership_probabilities[assigned, 0] = 1.0

        cluster_centers = state.get(
            "cluster_centers"
        )

        # 兼容升级前的训练检查点：旧快照没有显式保存中心，
        # 可由旧嵌入和分区标签恢复中心。
        if cluster_centers is None:
            recovered_centers = []

            for label_value in torch.unique(
                partition_labels
            ).tolist():
                label_value = int(label_value)

                if label_value <= 0:
                    continue

                instance_mask = (
                    partition_labels
                    == label_value
                )

                if instance_mask.any():
                    recovered_centers.append(
                        embeddings[
                            instance_mask
                        ].float().mean(dim=0)
                    )

            if recovered_centers:
                cluster_centers = torch.stack(
                    recovered_centers,
                    dim=0,
                )
            else:
                cluster_centers = torch.empty(
                    0,
                    embeddings.shape[1],
                    dtype=torch.float32,
                )

        return cls(
            epoch=int(state["epoch"]),
            spatial_shape=tuple(
                state["spatial_shape"]
            ),
            foreground_indices=state[
                "foreground_indices"
            ].cpu(),
            embeddings=embeddings,
            partition_labels=partition_labels,
            core_point_mask=(
                core_point_mask.bool().cpu()
            ),
            point_confidence=(
                point_confidence.float().cpu()
            ),
            membership_labels=membership_labels.long().cpu(),
            membership_probabilities=(
                membership_probabilities.float().cpu()
            ),
            cluster_centers=(
                cluster_centers.float().cpu()
            ),
            number_of_clusters=int(
                state["number_of_clusters"]
            ),
            mean_shift_was_subsampled=bool(
                state["mean_shift_was_subsampled"]
            ),
            number_of_fit_points=int(
                state.get(
                    "number_of_fit_points",
                    min(
                        len(partition_labels),
                        CFG.mean_shift_max_fit_points,
                    ),
                )
            ),
            clustering_mode=str(
                state.get(
                    "clustering_mode",
                    "full_mean_shift",
                )
            ),
            number_of_core_points=int(
                state.get(
                    "number_of_core_points",
                    int(core_point_mask.sum().item()),
                )
            ),
            number_of_propagated_points=int(
                state.get(
                    "number_of_propagated_points",
                    0,
                )
            ),
            number_of_unresolved_points=int(
                state.get(
                    "number_of_unresolved_points",
                    int((partition_labels <= 0).sum().item()),
                )
            ),
            graph_number_of_edges=int(
                state.get("graph_number_of_edges", 0)
            ),
            graph_constraint_violation_ratio=float(
                state.get("graph_constraint_violation_ratio", 0.0)
            ),
            graph_mean_membership_entropy=float(
                state.get("graph_mean_membership_entropy", 0.0)
            ),
        )


@dataclass
class SampleRelationMemory:
    """当前、上一轮及冻结关系集成所需的最近快照。"""

    current: TeacherSnapshot
    previous: Optional[TeacherSnapshot]
    recent_snapshots: List[TeacherSnapshot] = field(
        default_factory=list
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current": self.current.to_dict(),
            "previous": (
                None
                if self.previous is None
                else self.previous.to_dict()
            ),
            "recent_snapshots": [
                snapshot.to_dict()
                for snapshot in self.recent_snapshots
            ],
        }

    @classmethod
    def from_dict(
        cls,
        state: Dict[str, Any],
    ) -> "SampleRelationMemory":
        previous_state = state.get("previous")

        current = TeacherSnapshot.from_dict(
            state["current"]
        )
        previous = (
            None
            if previous_state is None
            else TeacherSnapshot.from_dict(
                previous_state
            )
        )

        recent_states = state.get(
            "recent_snapshots"
        )

        if recent_states:
            recent_snapshots = [
                TeacherSnapshot.from_dict(
                    snapshot_state
                )
                for snapshot_state in recent_states
            ]
        else:
            # 兼容没有快照集成字段的旧内存结构。策略字符串仍会
            # 阻止旧硬冻结检查点被误用于正式续训。
            recent_snapshots = [
                snapshot
                for snapshot in (
                    previous,
                    current,
                )
                if snapshot is not None
            ]

        return cls(
            current=current,
            previous=previous,
            recent_snapshots=recent_snapshots,
        )


@dataclass(frozen=True)
class MeanShiftRefreshResult:
    """一次训练期Teacher分区刷新的执行与门控结果。"""

    scheduled: bool
    ran: bool
    accepted: bool
    reason: str
    old_cluster_count: int = 0
    new_cluster_count: int = 0
    partition_ari: float = float("nan")
    reassignment_ratio: float = float("nan")
    cluster_count_change_ratio: float = float("nan")
    memory_epoch: int = 0
    core_points: int = 0
    propagated_points: int = 0
    unresolved_points: int = 0
    partition_backend: str = CFG.teacher_partition_backend
    graph_number_of_edges: int = 0
    graph_constraint_violation_ratio: float = float("nan")
    graph_mean_membership_entropy: float = float("nan")

    def __bool__(self) -> bool:
        """兼容旧调用：只有新快照被接受时结果为 True。"""
        return self.accepted

    def to_dict(self) -> Dict[str, Any]:
        return {
            "partition_backend": self.partition_backend,
            "partition_scheduled": self.scheduled,
            "partition_ran": self.ran,
            "partition_accepted": self.accepted,
            "partition_refresh_reason": self.reason,
            "partition_old_cluster_count": self.old_cluster_count,
            "partition_new_cluster_count": self.new_cluster_count,
            "partition_ari": self.partition_ari,
            "partition_reassignment_ratio": self.reassignment_ratio,
            "partition_cluster_count_change_ratio": (
                self.cluster_count_change_ratio
            ),
            "partition_core_points": self.core_points,
            "partition_propagated_points": self.propagated_points,
            "partition_unresolved_points": self.unresolved_points,
            "graph_number_of_edges": self.graph_number_of_edges,
            "graph_constraint_violation_ratio": (
                self.graph_constraint_violation_ratio
            ),
            "graph_mean_membership_entropy": (
                self.graph_mean_membership_entropy
            ),
            "mean_shift_scheduled": self.scheduled,
            "mean_shift_ran": self.ran,
            "mean_shift_accepted": self.accepted,
            "mean_shift_refresh_reason": self.reason,
            "mean_shift_old_cluster_count": self.old_cluster_count,
            "mean_shift_new_cluster_count": self.new_cluster_count,
            "mean_shift_partition_ari": self.partition_ari,
            "mean_shift_reassignment_ratio": self.reassignment_ratio,
            "mean_shift_cluster_count_change_ratio": (
                self.cluster_count_change_ratio
            ),
            "relation_memory_epoch": self.memory_epoch,
            "mean_shift_core_points": self.core_points,
            "mean_shift_propagated_points": self.propagated_points,
            "mean_shift_unresolved_points": self.unresolved_points,
        }


class EMATeacherManager:
    """
    管理 EMA Teacher、MeanShift 分区和时间关系记忆。

    该类不是 nn.Module。真正的教师网络保存在 self.teacher 中。
    """

    def __init__(
        self,
        student_model: nn.Module,
        ema_decay: float = CFG.ema_decay,
        mean_shift_bandwidth: float = (
            CFG.mean_shift_bandwidth
        ),
        max_mean_shift_points: int = (
            CFG.mean_shift_max_fit_points
        ),
        mean_shift_assignment_chunk: int = (
            CFG.mean_shift_assignment_chunk
        ),
        mean_shift_spatial_bin_size: int = (
            CFG.mean_shift_spatial_bin_size
        ),
        snapshot_dtype: torch.dtype = torch.float16,
        random_seed: int = CFG.random_seed,
    ):
        if not 0.0 < ema_decay < 1.0:
            raise ValueError(
                "ema_decay 必须位于 (0,1)"
            )

        if mean_shift_bandwidth <= 0:
            raise ValueError(
                "mean_shift_bandwidth 必须大于 0"
            )

        if max_mean_shift_points <= 0:
            raise ValueError(
                "max_mean_shift_points 必须大于 0"
            )

        if mean_shift_assignment_chunk <= 0:
            raise ValueError(
                "mean_shift_assignment_chunk 必须大于 0"
            )

        if mean_shift_spatial_bin_size <= 0:
            raise ValueError(
                "mean_shift_spatial_bin_size 必须大于 0"
            )

        self.ema_decay = float(ema_decay)

        self.mean_shift_bandwidth = float(
            mean_shift_bandwidth
        )

        self.max_mean_shift_points = int(
            max_mean_shift_points
        )

        self.mean_shift_assignment_chunk = int(
            mean_shift_assignment_chunk
        )
        self.mean_shift_spatial_bin_size = int(
            mean_shift_spatial_bin_size
        )

        self.snapshot_dtype = snapshot_dtype
        self.random_seed = int(random_seed)

        self._point_clusterer = (
            SpatialStratifiedMeanShift(
                bandwidth=self.mean_shift_bandwidth,
                max_fit_points=(
                    self.max_mean_shift_points
                ),
                assignment_chunk_size=(
                    self.mean_shift_assignment_chunk
                ),
                spatial_bin_size=(
                    self.mean_shift_spatial_bin_size
                ),
                random_seed=self.random_seed,
            )
        )
        self._graph_clusterer = SparseRelationGraphClusterer()

        self.teacher = copy.deepcopy(
            student_model
        )

        self.initialized = False

        self.memories: Dict[
            str,
            SampleRelationMemory,
        ] = {}

        self.last_refresh_results: Dict[
            str,
            MeanShiftRefreshResult,
        ] = {}

        self._freeze_teacher_parameters()

    def _freeze_teacher_parameters(self) -> None:
        self.teacher.eval()

        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)

    def initialize_from_student(
        self,
        student_model: nn.Module,
        clear_relation_memory: bool = True,
    ) -> None:
        """
        预热结束后调用。

        Teacher 从当前 Student 完整复制，而不是从随机初始化状态
        开始 EMA。
        """
        self.teacher.load_state_dict(
            student_model.state_dict(),
            strict=True,
        )

        try:
            student_device = next(
                student_model.parameters()
            ).device

            self.teacher.to(student_device)
        except StopIteration:
            pass

        self._freeze_teacher_parameters()
        self.initialized = True

        if clear_relation_memory:
            self.memories.clear()
            self.last_refresh_results.clear()

    @torch.no_grad()
    def update(
        self,
        student_model: nn.Module,
    ) -> None:
        """
        每次 Student optimizer.step() 后调用。

        theta_T =
            alpha * theta_T
            + (1-alpha) * theta_S
        """
        if not self.initialized:
            raise RuntimeError(
                "EMA Teacher 尚未由 Student 初始化"
            )

        teacher_parameters = dict(
            self.teacher.named_parameters()
        )

        student_parameters = dict(
            student_model.named_parameters()
        )

        if (
            teacher_parameters.keys()
            != student_parameters.keys()
        ):
            raise RuntimeError(
                "Student 和 Teacher 参数结构不一致"
            )

        for name, teacher_parameter in (
            teacher_parameters.items()
        ):
            student_parameter = (
                student_parameters[name]
            )

            teacher_parameter.mul_(
                self.ema_decay
            ).add_(
                student_parameter.detach(),
                alpha=1.0 - self.ema_decay,
            )

        # GroupNorm 没有运行均值，但复制其他可能存在的 buffer。
        teacher_buffers = dict(
            self.teacher.named_buffers()
        )

        student_buffers = dict(
            student_model.named_buffers()
        )

        if teacher_buffers.keys() != student_buffers.keys():
            raise RuntimeError(
                "Student 和 Teacher buffer 结构不一致"
            )

        for name, teacher_buffer in (
            teacher_buffers.items()
        ):
            teacher_buffer.copy_(
                student_buffers[name].detach()
            )

        self.teacher.eval()

    @torch.no_grad()
    def predict(
        self,
        teacher_input: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher 弱增强视图前向传播。"""
        if not self.initialized:
            raise RuntimeError(
                "EMA Teacher 尚未初始化"
            )

        self.teacher.eval()

        return self.teacher(
            teacher_input
        ).detach()

    def should_refresh_memory(
        self,
        epoch: int,
    ) -> bool:
        """兼容接口：返回本轮是否按日程刷新核心聚类。"""
        return CFG.should_run_mean_shift(epoch)

    @staticmethod
    def _partition_change_statistics(
        old_snapshot: TeacherSnapshot,
        new_snapshot: TeacherSnapshot,
    ) -> Tuple[float, float, float]:
        """返回 ARI、匹配后重分配率和聚类数量变化率。"""
        if not torch.equal(
            old_snapshot.foreground_indices,
            new_snapshot.foreground_indices,
        ):
            raise ValueError(
                "新旧 MeanShift 快照的前景位置不一致"
            )

        old_labels = (
            old_snapshot.partition_labels
            .detach()
            .cpu()
            .numpy()
            .astype(np.int64, copy=False)
        )
        new_labels = (
            new_snapshot.partition_labels
            .detach()
            .cpu()
            .numpy()
            .astype(np.int64, copy=False)
        )

        if old_labels.size == 0:
            raise ValueError("MeanShift 快照不包含前景点")

        partition_ari = float(
            adjusted_rand_score(
                old_labels,
                new_labels,
            )
        )

        _, old_inverse = np.unique(
            old_labels,
            return_inverse=True,
        )
        _, new_inverse = np.unique(
            new_labels,
            return_inverse=True,
        )
        old_label_count = int(old_inverse.max()) + 1
        new_label_count = int(new_inverse.max()) + 1

        # 将簇数较少的一侧作为行，并为每行增加一个低权重
        # dummy 列。这样即使合并/拆分导致重叠图没有完整匹配，
        # 也能求得“允许未匹配”的精确最大权匹配；同时避免构造
        # K_old×K_new 的稠密矩阵。
        if old_label_count <= new_label_count:
            row_indices = old_inverse
            column_indices = new_inverse
            small_count = old_label_count
            large_count = new_label_count
        else:
            row_indices = new_inverse
            column_indices = old_inverse
            small_count = new_label_count
            large_count = old_label_count

        dummy_rows = np.arange(
            small_count,
            dtype=np.int64,
        )
        overlap_graph = coo_matrix(
            (
                np.concatenate(
                    (
                        np.ones(
                            old_labels.size,
                            dtype=np.float64,
                        ),
                        np.full(
                            small_count,
                            0.5,
                            dtype=np.float64,
                        ),
                    )
                ),
                (
                    np.concatenate(
                        (row_indices, dummy_rows)
                    ),
                    np.concatenate(
                        (
                            column_indices,
                            large_count + dummy_rows,
                        )
                    ),
                ),
            ),
            shape=(
                small_count,
                large_count + small_count,
            ),
        ).tocsr()

        matched_rows, matched_columns = (
            min_weight_full_bipartite_matching(
                overlap_graph,
                maximize=True,
            )
        )
        real_matches = matched_columns < large_count
        matched_points = int(
            np.asarray(
                overlap_graph[
                    matched_rows[real_matches],
                    matched_columns[real_matches],
                ]
            ).reshape(-1).sum()
        )
        reassignment_ratio = float(
            1.0 - matched_points / old_labels.size
        )

        old_count = max(
            int(old_snapshot.number_of_clusters),
            1,
        )
        cluster_count_change_ratio = float(
            abs(
                int(new_snapshot.number_of_clusters)
                - int(old_snapshot.number_of_clusters)
            )
            / old_count
        )

        return (
            partition_ari,
            reassignment_ratio,
            cluster_count_change_ratio,
        )

    @staticmethod
    def _stable_candidate_is_acceptable(
        partition_ari: float,
        reassignment_ratio: float,
        cluster_count_change_ratio: float,
    ) -> Tuple[bool, str]:
        failed_checks = []

        if partition_ari < CFG.stable_refresh_min_partition_ari:
            failed_checks.append("partition_ari")

        if (
            reassignment_ratio
            > CFG.stable_refresh_max_reassignment_ratio
        ):
            failed_checks.append("reassignment_ratio")

        if (
            cluster_count_change_ratio
            > CFG.stable_refresh_max_cluster_count_change_ratio
        ):
            failed_checks.append("cluster_count_change_ratio")

        if failed_checks:
            return False, "rejected:" + ",".join(failed_checks)

        return True, "accepted:stable_gate_passed"

    @staticmethod
    def _make_transform(
        permutation: Sequence[int],
        flips: Sequence[bool],
    ) -> SpatialTransform3D:
        return SpatialTransform3D(
            permutation=tuple(
                int(value)
                for value in permutation
            ),
            flips=tuple(
                bool(value)
                for value in flips
            ),
        )

    def _run_mean_shift(
        self,
        embeddings: torch.Tensor,
        sample_id: str,
        epoch: int,
        foreground_indices: Optional[
            torch.Tensor
        ] = None,
        spatial_shape: Optional[
            Sequence[int]
        ] = None,
    ) -> Tuple[
        torch.Tensor,
        int,
        bool,
    ]:
        """
        对前景嵌入执行一次完整 MeanShift。

        该兼容包装保留原来的返回格式。
        """
        result = self._point_clusterer.cluster(
            embeddings=embeddings,
            sample_id=sample_id,
            seed_epoch=epoch,
            foreground_indices=foreground_indices,
            spatial_shape=spatial_shape,
        )

        return (
            result.point_labels,
            int(result.cluster_centers.shape[0]),
            result.was_subsampled,
        )

    def _cluster_teacher_embeddings(
        self,
        embeddings: torch.Tensor,
        foreground_indices: torch.Tensor,
        spatial_shape: Sequence[int],
        sample_id: str,
        epoch: int,
    ) -> PointClusteringResult:
        return self._point_clusterer.cluster(
            embeddings=embeddings,
            sample_id=sample_id,
            seed_epoch=epoch,
            foreground_indices=foreground_indices,
            spatial_shape=spatial_shape,
        )

    @staticmethod
    def _six_neighbour_indices(
        linear_indices: torch.Tensor,
        spatial_shape: Sequence[int],
    ) -> torch.Tensor:
        depth, height, width = (
            int(value) for value in spatial_shape
        )
        plane = height * width
        coordinate_d = linear_indices // plane
        remainder = linear_indices % plane
        coordinate_h = remainder // width
        coordinate_w = remainder % width
        invalid = torch.full_like(linear_indices, -1)
        return torch.stack(
            (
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
            ),
            dim=1,
        )

    def _propagate_from_consensus_core(
        self,
        foreground_embeddings: torch.Tensor,
        foreground_indices: torch.Tensor,
        core_point_mask: torch.Tensor,
        core_labels: torch.Tensor,
        cluster_centers: torch.Tensor,
        spatial_shape: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int, int]:
        """
        固定严格共识核心，只向同时满足原型距离、中心间隔和
        六邻域支持的模糊点传播。未通过的点保留标签0。
        """
        embeddings = foreground_embeddings.detach().float().cpu()
        indices = foreground_indices.detach().long().cpu()
        core_mask = core_point_mask.detach().bool().cpu()
        centers = cluster_centers.detach().float().cpu()
        core_labels = core_labels.detach().long().cpu()

        number_of_points = int(indices.numel())
        labels = torch.zeros(number_of_points, dtype=torch.long)
        confidence = torch.zeros(number_of_points, dtype=torch.float32)
        core_positions = torch.nonzero(
            core_mask,
            as_tuple=False,
        ).squeeze(1)

        if core_positions.numel() != core_labels.numel():
            raise ValueError("核心位置数与MeanShift核心标签数不一致")

        labels[core_positions] = core_labels
        confidence[core_positions] = 1.0

        if (
            CFG.training_propagation_iterations <= 0
            or number_of_points == int(core_positions.numel())
        ):
            unresolved = number_of_points - int(core_positions.numel())
            return (
                labels,
                confidence,
                int(core_positions.numel()),
                0,
                unresolved,
            )

        unresolved_positions = torch.nonzero(
            ~core_mask,
            as_tuple=False,
        ).squeeze(1)
        nearest_labels = torch.zeros(
            number_of_points,
            dtype=torch.long,
        )
        prototype_eligible = torch.zeros(
            number_of_points,
            dtype=torch.bool,
        )
        chunk_size = max(1, self.mean_shift_assignment_chunk)
        distance_threshold = (
            CFG.training_propagation_distance_ratio
            * self.mean_shift_bandwidth
        )
        margin_threshold = (
            CFG.training_propagation_margin_ratio
            * self.mean_shift_bandwidth
        )

        for start in range(0, unresolved_positions.numel(), chunk_size):
            positions = unresolved_positions[
                start : start + chunk_size
            ]
            distances = torch.cdist(
                embeddings[positions],
                centers,
            )
            nearest_distance, nearest_index = distances.min(dim=1)
            if centers.shape[0] > 1:
                two_nearest = torch.topk(
                    distances,
                    k=2,
                    largest=False,
                    dim=1,
                ).values
                margin = two_nearest[:, 1] - two_nearest[:, 0]
            else:
                margin = torch.full_like(
                    nearest_distance,
                    float("inf"),
                )
            nearest_labels[positions] = nearest_index.long() + 1
            prototype_eligible[positions] = (
                (nearest_distance <= distance_threshold)
                & (margin >= margin_threshold)
            )

        total_voxels = int(np.prod(tuple(spatial_shape)))
        dense_labels = torch.zeros(total_voxels, dtype=torch.long)
        dense_labels[indices[core_positions]] = labels[core_positions]
        resolved = core_mask.clone()
        propagated_count = 0

        for _ in range(CFG.training_propagation_iterations):
            candidates = torch.nonzero(
                (~resolved) & prototype_eligible,
                as_tuple=False,
            ).squeeze(1)
            if candidates.numel() == 0:
                break
            candidate_linear = indices[candidates]
            neighbours = self._six_neighbour_indices(
                candidate_linear,
                spatial_shape,
            )
            valid_neighbours = neighbours >= 0
            neighbour_labels = dense_labels[
                neighbours.clamp_min(0)
            ]
            neighbour_labels[~valid_neighbours] = 0
            proposed_labels = nearest_labels[candidates]
            support = (
                neighbour_labels
                == proposed_labels.unsqueeze(1)
            ).sum(dim=1)
            accepted = (
                support
                >= CFG.training_propagation_min_neighbors
            )
            if not torch.any(accepted):
                break
            accepted_positions = candidates[accepted]
            accepted_labels = nearest_labels[accepted_positions]
            labels[accepted_positions] = accepted_labels
            confidence[accepted_positions] = (
                CFG.training_propagated_point_weight
            )
            resolved[accepted_positions] = True
            dense_labels[indices[accepted_positions]] = accepted_labels
            propagated_count += int(accepted.sum().item())

        core_count = int(core_positions.numel())
        unresolved_count = number_of_points - core_count - propagated_count
        return (
            labels,
            confidence,
            core_count,
            propagated_count,
            unresolved_count,
        )

    def _create_snapshot(
        self,
        sample_id: str,
        epoch: int,
        teacher_embedding: torch.Tensor,
        foreground_mask: torch.Tensor,
        consensus_core_mask: torch.Tensor,
        pseudo_a: Optional[torch.Tensor],
        pseudo_b: Optional[torch.Tensor],
        permutation: Sequence[int],
        flips: Sequence[bool],
    ) -> TeacherSnapshot:
        """
        将当前增强坐标中的教师输出恢复到原始坐标后保存。
        """
        if teacher_embedding.ndim == 5:
            if teacher_embedding.shape[0] != 1:
                raise ValueError(
                    "单样本快照要求 batch_size=1"
                )

            teacher_embedding = (
                teacher_embedding[0]
            )

        if foreground_mask.ndim == 4:
            if foreground_mask.shape[0] != 1:
                raise ValueError(
                    "单样本快照要求 batch_size=1"
                )

            foreground_mask = (
                foreground_mask[0]
            )

        if consensus_core_mask.ndim == 4:
            if consensus_core_mask.shape[0] != 1:
                raise ValueError(
                    "单样本快照要求batch_size=1"
                )
            consensus_core_mask = consensus_core_mask[0]

        if pseudo_a is not None and pseudo_a.ndim == 4:
            if pseudo_a.shape[0] != 1:
                raise ValueError("单样本快照要求pseudo_a batch_size=1")
            pseudo_a = pseudo_a[0]
        if pseudo_b is not None and pseudo_b.ndim == 4:
            if pseudo_b.shape[0] != 1:
                raise ValueError("单样本快照要求pseudo_b batch_size=1")
            pseudo_b = pseudo_b[0]

        if teacher_embedding.ndim != 4:
            raise ValueError(
                "teacher_embedding 必须是 [C,D,H,W]"
            )

        if foreground_mask.ndim != 3:
            raise ValueError(
                "foreground_mask 必须是 [D,H,W]"
            )

        if consensus_core_mask.ndim != 3:
            raise ValueError(
                "consensus_core_mask必须是[D,H,W]"
            )

        if consensus_core_mask.shape != foreground_mask.shape:
            raise ValueError("共识核心与前景掩膜形状不一致")
        if (pseudo_a is None) != (pseudo_b is None):
            raise ValueError("pseudo_a与pseudo_b必须同时提供")
        if pseudo_a is not None and (
            pseudo_a.ndim != 3
            or pseudo_b.ndim != 3
            or pseudo_a.shape != foreground_mask.shape
            or pseudo_b.shape != foreground_mask.shape
        ):
            raise ValueError("双源伪标签必须与前景掩膜同形状")

        transform = self._make_transform(
            permutation,
            flips,
        )

        embedding_cpu = (
            teacher_embedding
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

        core_cpu = (
            consensus_core_mask
            .detach()
            .bool()
            .cpu()
        )

        # 统一恢复到原始坐标保存，避免不同 epoch 的增强不一致。
        original_embedding = transform.invert(
            embedding_cpu
        )

        original_foreground = transform.invert(
            foreground_cpu
        ).bool()

        original_core = (
            transform.invert(core_cpu).bool()
            & original_foreground
        )
        original_pseudo_a = (
            None
            if pseudo_a is None
            else transform.invert(
                pseudo_a.detach().long().cpu()
            ).long()
        )
        original_pseudo_b = (
            None
            if pseudo_b is None
            else transform.invert(
                pseudo_b.detach().long().cpu()
            ).long()
        )

        spatial_shape = tuple(
            int(value)
            for value in original_foreground.shape
        )

        foreground_flat = (
            original_foreground.reshape(-1)
        )

        foreground_indices = torch.nonzero(
            foreground_flat,
            as_tuple=False,
        ).squeeze(1).long()

        embedding_flat = (
            original_embedding
            .permute(1, 2, 3, 0)
            .reshape(
                -1,
                original_embedding.shape[0],
            )
        )

        foreground_embeddings = (
            embedding_flat[
                foreground_indices
            ]
            .contiguous()
        )

        core_point_mask = original_core.reshape(-1)[
            foreground_indices
        ].bool()
        number_of_core_points = int(
            core_point_mask.sum().item()
        )

        if number_of_core_points < CFG.training_core_min_points:
            raise RuntimeError(
                f"样本{sample_id}的严格共识核心只有"
                f"{number_of_core_points}个点，少于训练期核心MeanShift"
                f"下限{CFG.training_core_min_points}"
            )

        if CFG.teacher_partition_backend == "sparse_relation_graph":
            graph_result = self._graph_clusterer.cluster(
                embeddings=foreground_embeddings,
                foreground_indices=foreground_indices,
                spatial_shape=spatial_shape,
                core_point_mask=core_point_mask,
                pseudo_a_labels=(
                    None
                    if original_pseudo_a is None
                    else original_pseudo_a.reshape(-1)[foreground_indices]
                ),
                pseudo_b_labels=(
                    None
                    if original_pseudo_b is None
                    else original_pseudo_b.reshape(-1)[foreground_indices]
                ),
            )
            partition_labels = graph_result.point_labels
            point_confidence = graph_result.point_confidence
            core_point_mask = graph_result.core_point_mask
            membership_labels = graph_result.membership_labels
            membership_probabilities = (
                graph_result.membership_probabilities
            )
            cluster_centers = graph_result.cluster_centers
            core_count = graph_result.number_of_core_points
            propagated_count = graph_result.number_of_propagated_points
            unresolved_count = graph_result.number_of_unresolved_points
            was_subsampled = False
            number_of_fit_points = int(foreground_indices.numel())
            clustering_mode = "sparse_relation_graph_soft_propagation"
            graph_number_of_edges = graph_result.number_of_edges
            graph_constraint_violation_ratio = (
                graph_result.constraint_violation_ratio
            )
            graph_mean_membership_entropy = (
                graph_result.mean_membership_entropy
            )
        else:
            core_indices = foreground_indices[core_point_mask]
            core_embeddings = foreground_embeddings[core_point_mask]
            clustering_result = self._cluster_teacher_embeddings(
                embeddings=core_embeddings,
                foreground_indices=core_indices,
                spatial_shape=spatial_shape,
                sample_id=sample_id,
                epoch=epoch,
            )
            (
                partition_labels,
                point_confidence,
                core_count,
                propagated_count,
                unresolved_count,
            ) = self._propagate_from_consensus_core(
                foreground_embeddings=foreground_embeddings,
                foreground_indices=foreground_indices,
                core_point_mask=core_point_mask,
                core_labels=clustering_result.point_labels,
                cluster_centers=clustering_result.cluster_centers,
                spatial_shape=spatial_shape,
            )
            membership_labels = torch.zeros(
                len(partition_labels), 2, dtype=torch.long
            )
            membership_probabilities = torch.zeros(
                len(partition_labels), 2, dtype=torch.float32
            )
            assigned = partition_labels > 0
            membership_labels[assigned, 0] = partition_labels[assigned]
            membership_probabilities[assigned, 0] = 1.0
            cluster_centers = clustering_result.cluster_centers
            was_subsampled = clustering_result.was_subsampled
            number_of_fit_points = clustering_result.number_of_fit_points
            clustering_mode = "core_mean_shift_local_propagation"
            graph_number_of_edges = 0
            graph_constraint_violation_ratio = 0.0
            graph_mean_membership_entropy = 0.0

        return TeacherSnapshot(
            epoch=epoch,
            spatial_shape=spatial_shape,
            foreground_indices=(
                foreground_indices.cpu()
            ),
            embeddings=(
                foreground_embeddings
                .to(self.snapshot_dtype)
                .cpu()
            ),
            partition_labels=(
                partition_labels
                .to(torch.int32)
                .cpu()
            ),
            core_point_mask=core_point_mask.cpu(),
            point_confidence=point_confidence.cpu(),
            membership_labels=membership_labels.to(torch.int32).cpu(),
            membership_probabilities=(
                membership_probabilities.to(torch.float16).cpu()
            ),
            cluster_centers=(
                cluster_centers.float().cpu()
            ),
            number_of_clusters=int(
                cluster_centers.shape[0]
            ),
            mean_shift_was_subsampled=was_subsampled,
            number_of_fit_points=number_of_fit_points,
            clustering_mode=clustering_mode,
            number_of_core_points=core_count,
            number_of_propagated_points=propagated_count,
            number_of_unresolved_points=unresolved_count,
            graph_number_of_edges=graph_number_of_edges,
            graph_constraint_violation_ratio=(
                graph_constraint_violation_ratio
            ),
            graph_mean_membership_entropy=(
                graph_mean_membership_entropy
            ),
        )

    @torch.no_grad()
    def refresh_sample_memory(
        self,
        sample_id: str,
        epoch: int,
        teacher_embedding: torch.Tensor,
        foreground_mask: torch.Tensor,
        consensus_core_mask: torch.Tensor,
        permutation: Sequence[int],
        flips: Sequence[bool],
        pseudo_a: Optional[torch.Tensor] = None,
        pseudo_b: Optional[torch.Tensor] = None,
    ) -> MeanShiftRefreshResult:
        """
        按日程运行核心MeanShift与局部传播，并在stable阶段门控候选。

        progressive 候选直接接受；stable 候选只有通过新旧分区
        稳定性检查才替换当前记忆。被拒绝候选不会污染快照集成。
        """
        if not self.initialized:
            raise RuntimeError(
                "EMA Teacher 尚未初始化"
            )

        if not self.should_refresh_memory(epoch):
            result = MeanShiftRefreshResult(
                scheduled=False,
                ran=False,
                accepted=False,
                reason="not_scheduled",
                memory_epoch=(
                    0
                    if sample_id not in self.memories
                    else self.get_memory_epoch(sample_id)
                ),
            )
            self.last_refresh_results[sample_id] = result
            return result

        existing_memory = self.memories.get(
            sample_id
        )

        if (
            existing_memory is not None
            and existing_memory.current.epoch
            == epoch
        ):
            result = MeanShiftRefreshResult(
                scheduled=True,
                ran=False,
                accepted=False,
                reason="already_refreshed",
                old_cluster_count=(
                    existing_memory.current.number_of_clusters
                ),
                new_cluster_count=(
                    existing_memory.current.number_of_clusters
                ),
                memory_epoch=existing_memory.current.epoch,
            )
            self.last_refresh_results[sample_id] = result
            return result

        new_snapshot = self._create_snapshot(
            sample_id=sample_id,
            epoch=epoch,
            teacher_embedding=teacher_embedding,
            foreground_mask=foreground_mask,
            consensus_core_mask=consensus_core_mask,
            pseudo_a=pseudo_a,
            pseudo_b=pseudo_b,
            permutation=permutation,
            flips=flips,
        )

        old_cluster_count = (
            0
            if existing_memory is None
            else existing_memory.current.number_of_clusters
        )
        new_cluster_count = new_snapshot.number_of_clusters
        partition_ari = float("nan")
        reassignment_ratio = float("nan")
        cluster_count_change_ratio = float("nan")
        accepted = True
        reason = "accepted:progressive_refresh"

        if epoch > CFG.progressive_end_epoch:
            if existing_memory is None:
                raise RuntimeError(
                    f"样本 {sample_id} 在 stable 候选刷新前没有"
                    "可比较的 progressive 关系记忆"
                )

            try:
                (
                    partition_ari,
                    reassignment_ratio,
                    cluster_count_change_ratio,
                ) = self._partition_change_statistics(
                    existing_memory.current,
                    new_snapshot,
                )
                accepted, reason = (
                    self._stable_candidate_is_acceptable(
                        partition_ari,
                        reassignment_ratio,
                        cluster_count_change_ratio,
                    )
                )
            except ValueError as error:
                accepted = False
                reason = f"rejected:{error}"

        if not accepted:
            result = MeanShiftRefreshResult(
                scheduled=True,
                ran=True,
                accepted=False,
                reason=reason,
                old_cluster_count=old_cluster_count,
                new_cluster_count=new_cluster_count,
                partition_ari=partition_ari,
                reassignment_ratio=reassignment_ratio,
                cluster_count_change_ratio=(
                    cluster_count_change_ratio
                ),
                memory_epoch=existing_memory.current.epoch,
                core_points=new_snapshot.number_of_core_points,
                propagated_points=(
                    new_snapshot.number_of_propagated_points
                ),
                unresolved_points=(
                    new_snapshot.number_of_unresolved_points
                ),
                graph_number_of_edges=(
                    new_snapshot.graph_number_of_edges
                ),
                graph_constraint_violation_ratio=(
                    new_snapshot.graph_constraint_violation_ratio
                ),
                graph_mean_membership_entropy=(
                    new_snapshot.graph_mean_membership_entropy
                ),
            )
            self.last_refresh_results[sample_id] = result
            return result

        previous_snapshot = (
            None
            if existing_memory is None
            else existing_memory.current
        )

        recent_snapshots = (
            []
            if existing_memory is None
            else list(
                existing_memory.recent_snapshots
            )
        )

        if not recent_snapshots and previous_snapshot is not None:
            recent_snapshots.append(
                previous_snapshot
            )

        recent_snapshots.append(new_snapshot)
        recent_snapshots = recent_snapshots[
            -CFG.frozen_relation_ensemble_size:
        ]

        self.memories[sample_id] = SampleRelationMemory(
            current=new_snapshot,
            previous=previous_snapshot,
            recent_snapshots=recent_snapshots,
        )

        result = MeanShiftRefreshResult(
            scheduled=True,
            ran=True,
            accepted=True,
            reason=reason,
            old_cluster_count=old_cluster_count,
            new_cluster_count=new_cluster_count,
            partition_ari=partition_ari,
            reassignment_ratio=reassignment_ratio,
            cluster_count_change_ratio=(
                cluster_count_change_ratio
            ),
            memory_epoch=epoch,
            core_points=new_snapshot.number_of_core_points,
            propagated_points=(
                new_snapshot.number_of_propagated_points
            ),
            unresolved_points=(
                new_snapshot.number_of_unresolved_points
            ),
            graph_number_of_edges=(
                new_snapshot.graph_number_of_edges
            ),
            graph_constraint_violation_ratio=(
                new_snapshot.graph_constraint_violation_ratio
            ),
            graph_mean_membership_entropy=(
                new_snapshot.graph_mean_membership_entropy
            ),
        )
        self.last_refresh_results[sample_id] = result
        return result

    def get_memory_epoch(
        self,
        sample_id: str,
    ) -> int:
        """返回指定样本当前关系记忆的来源 epoch。"""
        return int(
            self._require_memory(
                sample_id
            ).current.epoch
        )

    def _require_memory(
        self,
        sample_id: str,
    ) -> SampleRelationMemory:
        memory = self.memories.get(sample_id)

        if memory is None:
            raise KeyError(
                f"样本 {sample_id} 尚无教师关系记忆"
            )

        return memory

    def get_partition(
        self,
        sample_id: str,
        permutation: Sequence[int],
        flips: Sequence[bool],
        device: Optional[
            torch.device
        ] = None,
    ) -> torch.Tensor:
        """
        取出当前教师分区并变换到本轮增强坐标。

        返回：
            [D,H,W]
        """
        memory = self._require_memory(
            sample_id
        )

        snapshot = memory.current

        number_of_voxels = int(
            np.prod(snapshot.spatial_shape)
        )

        partition_flat = torch.zeros(
            number_of_voxels,
            dtype=torch.long,
        )

        partition_flat[
            snapshot.foreground_indices
        ] = snapshot.partition_labels.long()

        original_partition = (
            partition_flat.reshape(
                snapshot.spatial_shape
            )
        )

        transform = self._make_transform(
            permutation,
            flips,
        )

        augmented_partition = transform.apply(
            original_partition
        )

        if device is not None:
            augmented_partition = (
                augmented_partition.to(device)
            )

        return augmented_partition

    def get_partition_confidence(
        self,
        sample_id: str,
        permutation: Sequence[int],
        flips: Sequence[bool],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """返回核心=1、传播点=配置权重、未决点=0的稠密图。"""
        snapshot = self._require_memory(sample_id).current
        number_of_voxels = int(np.prod(snapshot.spatial_shape))
        confidence_flat = torch.zeros(
            number_of_voxels,
            dtype=torch.float32,
        )
        confidence_flat[snapshot.foreground_indices] = (
            snapshot.point_confidence.float()
        )
        original_confidence = confidence_flat.reshape(
            snapshot.spatial_shape
        )
        transform = self._make_transform(
            permutation,
            flips,
        )
        augmented_confidence = transform.apply(
            original_confidence
        )
        if device is not None:
            augmented_confidence = augmented_confidence.to(device)
        return augmented_confidence

    @staticmethod
    def _augmented_to_original_indices(
        augmented_indices: torch.Tensor,
        original_shape: Sequence[int],
        permutation: Sequence[int],
        flips: Sequence[bool],
    ) -> torch.Tensor:
        """
        将增强坐标中的线性体素位置映射回原始坐标。
        """
        permutation = tuple(
            int(value)
            for value in permutation
        )

        flips = tuple(
            bool(value)
            for value in flips
        )

        original_shape = tuple(
            int(value)
            for value in original_shape
        )

        augmented_shape = tuple(
            original_shape[axis]
            for axis in permutation
        )

        augmented_indices = (
            augmented_indices
            .detach()
            .cpu()
            .long()
        )

        augmented_d = (
            augmented_indices
            // (
                augmented_shape[1]
                * augmented_shape[2]
            )
        )

        remainder = (
            augmented_indices
            % (
                augmented_shape[1]
                * augmented_shape[2]
            )
        )

        augmented_h = (
            remainder
            // augmented_shape[2]
        )

        augmented_w = (
            remainder
            % augmented_shape[2]
        )

        augmented_coordinates = (
            augmented_d,
            augmented_h,
            augmented_w,
        )

        original_coordinates = [
            None,
            None,
            None,
        ]

        for output_axis, input_axis in enumerate(
            permutation
        ):
            coordinate = (
                augmented_coordinates[
                    output_axis
                ]
            )

            if flips[output_axis]:
                coordinate = (
                    augmented_shape[
                        output_axis
                    ]
                    - 1
                    - coordinate
                )

            original_coordinates[
                input_axis
            ] = coordinate

        original_d = original_coordinates[0]
        original_h = original_coordinates[1]
        original_w = original_coordinates[2]

        original_linear = (
            original_d
            * original_shape[1]
            * original_shape[2]
            + original_h
            * original_shape[2]
            + original_w
        )

        return original_linear.long()

    @staticmethod
    def _lookup_snapshot_embeddings(
        snapshot: TeacherSnapshot,
        original_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        根据原始线性位置从稀疏快照中查找嵌入。
        """
        positions = torch.searchsorted(
            snapshot.foreground_indices,
            original_indices,
        )

        positions_clamped = positions.clamp(
            max=max(
                len(
                    snapshot.foreground_indices
                )
                - 1,
                0,
            )
        )

        if (
            len(snapshot.foreground_indices)
            == 0
        ):
            raise RuntimeError(
                "教师快照中没有前景点"
            )

        matched_indices = (
            snapshot.foreground_indices[
                positions_clamped
            ]
        )

        if not torch.equal(
            matched_indices,
            original_indices,
        ):
            missing = original_indices[
                matched_indices
                != original_indices
            ][:10]

            raise KeyError(
                "点对位置在教师快照中不存在，示例："
                f"{missing.tolist()}"
            )

        return (
            snapshot.embeddings[
                positions_clamped
            ]
            .float()
        )

    @staticmethod
    def _lookup_snapshot_positions(
        snapshot: TeacherSnapshot,
        original_indices: torch.Tensor,
    ) -> torch.Tensor:
        """返回原始线性位置在稀疏快照中的行号。"""
        original_indices = original_indices.detach().cpu().long()
        positions = torch.searchsorted(
            snapshot.foreground_indices,
            original_indices,
        )
        if len(snapshot.foreground_indices) == 0:
            raise RuntimeError("教师快照中没有前景点")
        positions_clamped = positions.clamp(
            max=len(snapshot.foreground_indices) - 1
        )
        matched = snapshot.foreground_indices[positions_clamped]
        if not torch.equal(matched, original_indices):
            missing = original_indices[matched != original_indices][:10]
            raise KeyError(
                "点对位置在教师图快照中不存在，示例："
                f"{missing.tolist()}"
            )
        return positions_clamped

    def get_graph_relation_target(
        self,
        sample_id: str,
        pairs: SparsePairBatch,
        permutation: Sequence[int],
        flips: Sequence[bool],
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回图软归属诱导的置换不变点对概率和连续置信度。

        若 q_i(k) 是点 i 对实例 k 的前两名稀疏软归属，则
        r_ij=sum_k q_i(k)q_j(k)。标签编号只在同一快照内部比较，
        因此不要求 A/B 或不同数据体使用相同实例编号。
        """
        snapshot = self._require_memory(sample_id).current
        original_i = self._augmented_to_original_indices(
            pairs.index_i,
            snapshot.spatial_shape,
            permutation,
            flips,
        )
        original_j = self._augmented_to_original_indices(
            pairs.index_j,
            snapshot.spatial_shape,
            permutation,
            flips,
        )
        position_i = self._lookup_snapshot_positions(snapshot, original_i)
        position_j = self._lookup_snapshot_positions(snapshot, original_j)
        labels_i = snapshot.membership_labels[position_i].long()
        labels_j = snapshot.membership_labels[position_j].long()
        probability_i = snapshot.membership_probabilities[position_i].float()
        probability_j = snapshot.membership_probabilities[position_j].float()
        relation = torch.zeros(len(position_i), dtype=torch.float32)
        for rank_i in range(labels_i.shape[1]):
            for rank_j in range(labels_j.shape[1]):
                same = (
                    (labels_i[:, rank_i] > 0)
                    & (labels_i[:, rank_i] == labels_j[:, rank_j])
                )
                relation = relation + same.float() * (
                    probability_i[:, rank_i]
                    * probability_j[:, rank_j]
                )
        confidence_i = snapshot.point_confidence[position_i].float()
        confidence_j = snapshot.point_confidence[position_j].float()
        pair_confidence = torch.sqrt(
            confidence_i.clamp_min(0.0)
            * confidence_j.clamp_min(0.0)
        )
        valid = pair_confidence >= CFG.graph_relation_min_pair_confidence
        pair_confidence = torch.where(
            valid, pair_confidence, torch.zeros_like(pair_confidence)
        )
        if device is not None:
            relation = relation.to(device)
            pair_confidence = pair_confidence.to(device)
        return relation, pair_confidence

    def _relation_probability_from_snapshot(
        self,
        snapshot: TeacherSnapshot,
        pairs: SparsePairBatch,
        permutation: Sequence[int],
        flips: Sequence[bool],
        relation_sharpness: float,
        delta_d: float,
        batch_position: int = 0,
        device: Optional[
            torch.device
        ] = None,
    ) -> torch.Tensor:
        """
        使用某个历史快照计算当前采样点对的关系概率。

        当前实验 batch_size=1，因此要求点对来自 batch_position。
        """
        pair_mask = (
            pairs.batch_index
            == batch_position
        )

        if not torch.all(pair_mask):
            raise ValueError(
                "当前接口一次只处理一个 batch 样本"
            )

        original_index_i = (
            self._augmented_to_original_indices(
                augmented_indices=(
                    pairs.index_i
                ),
                original_shape=(
                    snapshot.spatial_shape
                ),
                permutation=permutation,
                flips=flips,
            )
        )

        original_index_j = (
            self._augmented_to_original_indices(
                augmented_indices=(
                    pairs.index_j
                ),
                original_shape=(
                    snapshot.spatial_shape
                ),
                permutation=permutation,
                flips=flips,
            )
        )

        embedding_i = (
            self._lookup_snapshot_embeddings(
                snapshot,
                original_index_i,
            )
        )

        embedding_j = (
            self._lookup_snapshot_embeddings(
                snapshot,
                original_index_j,
            )
        )

        distance = torch.linalg.vector_norm(
            embedding_i - embedding_j,
            ord=2,
            dim=1,
        )

        probability = torch.sigmoid(
            relation_sharpness
            * (1.0 - 2.0 * distance / delta_d)
        )

        if device is not None:
            probability = probability.to(
                device
            )

        return probability

    def get_current_relation_probability(
        self,
        sample_id: str,
        pairs: SparsePairBatch,
        permutation: Sequence[int],
        flips: Sequence[bool],
        relation_sharpness: float = CFG.relation_sharpness,
        delta_d: float = CFG.delta_d,
        device: Optional[
            torch.device
        ] = None,
    ) -> torch.Tensor:
        """
        使用当前关系记忆计算 a_ij^(T,t)。

        progressive阶段的current来自最近一次核心MeanShift与传播；
        stable阶段复用最近一次被接受的快照，只有180/200/220轮
        候选通过门控时才更新，不会被EMA参数间接改写。
        """
        memory = self._require_memory(
            sample_id
        )

        return self._relation_probability_from_snapshot(
            snapshot=memory.current,
            pairs=pairs,
            permutation=permutation,
            flips=flips,
            relation_sharpness=relation_sharpness,
            delta_d=delta_d,
            device=device,
        )

    def get_previous_relation_probability(
        self,
        sample_id: str,
        pairs: SparsePairBatch,
        permutation: Sequence[int],
        flips: Sequence[bool],
        relation_sharpness: float = CFG.relation_sharpness,
        delta_d: float = CFG.delta_d,
        device: Optional[
            torch.device
        ] = None,
    ) -> Optional[torch.Tensor]:
        """
        获取上一训练轮 a_ij^(T,t-1)。

        第一次快照没有 previous，返回 None，使教师稳定性为0。
        """
        memory = self._require_memory(
            sample_id
        )

        if memory.previous is None:
            return None

        return self._relation_probability_from_snapshot(
            snapshot=memory.previous,
            pairs=pairs,
            permutation=permutation,
            flips=flips,
            relation_sharpness=relation_sharpness,
            delta_d=delta_d,
            device=device,
        )

    def get_ensemble_relation_probability(
        self,
        sample_id: str,
        pairs: SparsePairBatch,
        permutation: Sequence[int],
        flips: Sequence[bool],
        relation_sharpness: float = CFG.relation_sharpness,
        delta_d: float = CFG.delta_d,
        device: Optional[torch.device] = None,
        exclude_latest: bool = False,
    ) -> Optional[torch.Tensor]:
        """
        对最近完整快照的关系概率取均值。

        关系概率与实例编号置换无关，因此无需对不同轮次的
        MeanShift标签进行对齐。exclude_latest=True 用作冻结
        集成的历史参照；若没有可用快照则返回 None。
        """
        memory = self._require_memory(sample_id)
        snapshots = list(memory.recent_snapshots)

        if not snapshots:
            snapshots = [
                snapshot
                for snapshot in (
                    memory.previous,
                    memory.current,
                )
                if snapshot is not None
            ]

        if exclude_latest and snapshots:
            snapshots = snapshots[:-1]

        snapshots = snapshots[
            -CFG.frozen_relation_ensemble_size:
        ]

        if not snapshots:
            return None

        probabilities = [
            self._relation_probability_from_snapshot(
                snapshot=snapshot,
                pairs=pairs,
                permutation=permutation,
                flips=flips,
                relation_sharpness=relation_sharpness,
                delta_d=delta_d,
                device=device,
            )
            for snapshot in snapshots
        ]

        return torch.stack(
            probabilities,
            dim=0,
        ).mean(dim=0)

    def get_relation_ensemble_epochs(
        self,
        sample_id: str,
    ) -> Tuple[int, ...]:
        """返回当前样本参与冻结关系集成的快照轮次。"""
        memory = self._require_memory(sample_id)
        return tuple(
            int(snapshot.epoch)
            for snapshot in memory.recent_snapshots
        )

    def export_state(self) -> Dict[str, Any]:
        """用于训练断点保存。"""
        return {
            "teacher_state_dict": (
                self.teacher.state_dict()
            ),
            "initialized": self.initialized,
            "ema_decay": self.ema_decay,
            "mean_shift_training_policy": (
                CFG.mean_shift_training_policy
            ),
            "teacher_partition_backend": CFG.teacher_partition_backend,
            "mean_shift_bandwidth": (
                self.mean_shift_bandwidth
            ),
            "max_mean_shift_points": (
                self.max_mean_shift_points
            ),
            "mean_shift_spatial_bin_size": (
                self.mean_shift_spatial_bin_size
            ),
            "memories": {
                sample_id: memory.to_dict()
                for sample_id, memory
                in self.memories.items()
            },
        }

    def load_state(
        self,
        state: Dict[str, Any],
    ) -> None:
        """恢复 EMA Teacher 与关系记忆。"""
        saved_policy = state.get(
            "mean_shift_training_policy"
        )
        saved_backend = state.get(
            "teacher_partition_backend",
            "mean_shift",
        )

        if saved_policy != CFG.mean_shift_training_policy:
            raise ValueError(
                "训练检查点的 MeanShift 策略不兼容："
                f"保存值={saved_policy!r}，"
                f"当前值={CFG.mean_shift_training_policy!r}。"
                "不同刷新/冻结策略的关系记忆不能混用。"
            )
        if saved_backend != CFG.teacher_partition_backend:
            raise ValueError(
                "训练检查点的Teacher分区后端不兼容："
                f"保存值={saved_backend!r}，"
                f"当前值={CFG.teacher_partition_backend!r}。"
            )

        self.teacher.load_state_dict(
            state["teacher_state_dict"],
            strict=True,
        )

        self.initialized = bool(
            state["initialized"]
        )

        self.memories = {
            sample_id: (
                SampleRelationMemory.from_dict(
                    memory_state
                )
            )
            for sample_id, memory_state
            in state.get(
                "memories",
                {},
            ).items()
        }

        self.last_refresh_results.clear()

        self._freeze_teacher_parameters()


class TinyEmbeddingNetwork(nn.Module):
    """仅供本文件自检使用。"""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv3d(
                1,
                8,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(
                4,
                8,
            ),
            nn.ReLU(),
            nn.Conv3d(
                8,
                CFG.embedding_dim,
                kernel_size=1,
            ),
        )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(inputs)


def run_self_test() -> None:
    torch.manual_seed(CFG.random_seed)

    student = TinyEmbeddingNetwork()

    manager = EMATeacherManager(
        student_model=student,
        ema_decay=0.9,
        mean_shift_bandwidth=0.6,
        max_mean_shift_points=1000,
        snapshot_dtype=torch.float16,
    )

    if manager.initialized:
        raise AssertionError(
            "Teacher 不应在预热前被标记为已初始化"
        )

    manager.initialize_from_student(
        student
    )

    if not manager.initialized:
        raise AssertionError(
            "Teacher 初始化失败"
        )

    # --------------------------------------------------
    # EMA 更新公式检查
    # --------------------------------------------------
    teacher_before = {
        name: parameter.detach().clone()
        for name, parameter
        in manager.teacher.named_parameters()
    }

    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(0.1)

    manager.update(student)

    for name, teacher_parameter in (
        manager.teacher.named_parameters()
    ):
        expected = (
            0.9 * teacher_before[name]
            + 0.1
            * dict(
                student.named_parameters()
            )[name].detach()
        )

        if not torch.allclose(
            teacher_parameter,
            expected,
            atol=1e-6,
        ):
            raise AssertionError(
                f"EMA 更新公式错误：{name}"
            )

    if not manager.should_refresh_memory(41):
        raise AssertionError(
            "第41 epoch 应更新关系记忆"
        )

    if manager.should_refresh_memory(42):
        raise AssertionError(
            "第42 epoch 不应更新关系记忆"
        )

    if not manager.should_refresh_memory(46):
        raise AssertionError(
            "第46 epoch 应更新关系记忆"
        )

    if not manager.should_refresh_memory(160):
        raise AssertionError(
            "第160 epoch 应更新关系记忆"
        )

    if manager.should_refresh_memory(161):
        raise AssertionError(
            "第161 epoch 应冻结关系记忆"
        )

    if not manager.should_refresh_memory(180):
        raise AssertionError(
            "第180 epoch 应运行 stable 候选 MeanShift"
        )

    if not manager.should_refresh_memory(200):
        raise AssertionError(
            "第200 epoch 应运行 stable 候选 MeanShift"
        )

    if not manager.should_refresh_memory(220):
        raise AssertionError(
            "第220 epoch 应运行 stable 候选 MeanShift"
        )

    if manager.should_refresh_memory(40):
        raise AssertionError(
            "预热阶段不应更新关系记忆"
        )

    if manager.should_refresh_memory(201):
        raise AssertionError(
            "第201 epoch 不在 stable 刷新日程"
        )

    # --------------------------------------------------
    # 非平凡空间变换
    # --------------------------------------------------
    transform = SpatialTransform3D(
        permutation=(1, 2, 0),
        flips=(True, False, True),
    )

    shape = (8, 8, 8)

    original_binary = torch.zeros(
        1,
        *shape,
        dtype=torch.float32,
    )
    original_binary[:, 1:7, 1:7, 1:7] = 1.0

    augmented_binary = (
        transform.apply(
            original_binary
        ).unsqueeze(0)
    )

    augmented_foreground = (
        augmented_binary[:, 0] > 0.5
    )
    augmented_core = augmented_foreground.clone()

    teacher_embedding_41 = manager.predict(
        augmented_binary
    )

    refreshed_41 = (
        manager.refresh_sample_memory(
            sample_id="syn_teacher_test",
            epoch=41,
            teacher_embedding=(
                teacher_embedding_41
            ),
            foreground_mask=(
                augmented_foreground
            ),
            consensus_core_mask=augmented_core,
            permutation=transform.permutation,
            flips=transform.flips,
        )
    )

    if not refreshed_41:
        raise AssertionError(
            "第41 epoch 快照更新失败"
        )

    snapshot_41 = manager.memories[
        "syn_teacher_test"
    ].current

    expected_mode = (
        "sparse_relation_graph_soft_propagation"
        if CFG.teacher_partition_backend == "sparse_relation_graph"
        else "core_mean_shift_local_propagation"
    )
    if snapshot_41.clustering_mode != expected_mode:
        raise AssertionError(
            "第41 epoch 保存的Teacher分区后端不正确"
        )

    if snapshot_41.cluster_centers.ndim != 2:
        raise AssertionError(
            "完整 MeanShift 快照没有保存聚类中心"
        )

    partition_41 = manager.get_partition(
        sample_id="syn_teacher_test",
        permutation=transform.permutation,
        flips=transform.flips,
    )

    if not torch.equal(
        partition_41 > 0,
        augmented_foreground[0],
    ):
        raise AssertionError(
            "教师分区前景与输入前景不一致"
        )

    # --------------------------------------------------
    # 创建双源关系点对
    # --------------------------------------------------
    original_a = torch.zeros(
        shape,
        dtype=torch.long,
    )
    original_a[1:4, 1:7, 1:7] = 1
    original_a[4:7, 1:7, 1:7] = 2

    original_b = torch.zeros(
        shape,
        dtype=torch.long,
    )
    original_b[1:7, 1:4, 1:7] = 11
    original_b[1:7, 4:7, 1:7] = 27

    augmented_a = transform.apply(
        original_a
    ).unsqueeze(0)

    augmented_b = transform.apply(
        original_b
    ).unsqueeze(0)

    pair_sampler = DualSourcePairSampler(
        local_pair_count=16,
        long_same_pair_count=8,
        long_different_pair_count=8,
        conflict_pair_count=8,
        local_radius=1,
        random_seed=CFG.random_seed,
    )

    pair_batch = {
        "sample_id": ["syn_teacher_test"],
        "pseudo_a": augmented_a,
        "pseudo_b": augmented_b,
        "foreground_mask": (
            augmented_foreground
        ),
    }

    pairs = pair_sampler(
        pair_batch,
        epoch=41,
    )

    previous_at_41 = (
        manager
        .get_previous_relation_probability(
            sample_id="syn_teacher_test",
            pairs=pairs,
            permutation=transform.permutation,
            flips=transform.flips,
        )
    )

    if previous_at_41 is not None:
        raise AssertionError(
            "第一次快照不应存在 previous 关系"
        )

    # --------------------------------------------------
    # 创建第二次快照，第一次快照转为 previous
    # --------------------------------------------------
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(0.02)

    manager.update(student)

    teacher_embedding_46 = manager.predict(
        augmented_binary
    )

    refreshed_46 = (
        manager.refresh_sample_memory(
            sample_id="syn_teacher_test",
            epoch=46,
            teacher_embedding=(
                teacher_embedding_46
            ),
            foreground_mask=(
                augmented_foreground
            ),
            consensus_core_mask=augmented_core,
            permutation=transform.permutation,
            flips=transform.flips,
        )
    )

    if not refreshed_46:
        raise AssertionError(
            "第46 epoch 快照更新失败"
        )

    snapshot_46 = manager.memories[
        "syn_teacher_test"
    ].current

    if snapshot_46.clustering_mode != expected_mode:
        raise AssertionError(
            "第46 epoch 必须按配置后端重新生成Teacher分区"
        )

    previous_probability = (
        manager
        .get_previous_relation_probability(
            sample_id="syn_teacher_test",
            pairs=pairs,
            permutation=transform.permutation,
            flips=transform.flips,
        )
    )

    if previous_probability is None:
        raise AssertionError(
            "第二次快照后应存在 previous 关系"
        )

    if previous_probability.shape != (
        len(pairs),
    ):
        raise AssertionError(
            "历史关系概率形状错误"
        )

    if not torch.isfinite(
        previous_probability
    ).all():
        raise AssertionError(
            "历史关系概率包含 NaN 或 Inf"
        )

    # --------------------------------------------------
    # 最近5次低频快照组成关系集成；非刷新轮次复用分区
    # --------------------------------------------------
    for snapshot_epoch in (141, 146, 151, 156):
        with torch.no_grad():
            for parameter in student.parameters():
                parameter.add_(0.001)

        manager.update(student)
        snapshot_embedding = manager.predict(
            augmented_binary
        )

        refreshed = manager.refresh_sample_memory(
            sample_id="syn_teacher_test",
            epoch=snapshot_epoch,
            teacher_embedding=snapshot_embedding,
            foreground_mask=augmented_foreground,
            consensus_core_mask=augmented_core,
            permutation=transform.permutation,
            flips=transform.flips,
            pseudo_a=augmented_foreground.long(),
            pseudo_b=augmented_foreground.long() * 11,
        )

        if not refreshed:
            raise AssertionError(
                f"第{snapshot_epoch} epoch 快照更新失败"
            )

    teacher_embedding_160 = manager.predict(
        augmented_binary
    )

    refreshed_160 = (
        manager.refresh_sample_memory(
            sample_id="syn_teacher_test",
            epoch=160,
            teacher_embedding=(
                teacher_embedding_160
            ),
            foreground_mask=(
                augmented_foreground
            ),
            consensus_core_mask=augmented_core,
            permutation=transform.permutation,
            flips=transform.flips,
        )
    )

    if not refreshed_160:
        raise AssertionError(
            "第160 epoch 最终关系快照更新失败"
        )

    snapshot_160 = manager.memories[
        "syn_teacher_test"
    ].current

    partition_160 = manager.get_partition(
        sample_id="syn_teacher_test",
        permutation=transform.permutation,
        flips=transform.flips,
    ).clone()

    refreshed_161 = (
        manager.refresh_sample_memory(
            sample_id="syn_teacher_test",
            epoch=161,
            teacher_embedding=(
                teacher_embedding_160
            ),
            foreground_mask=(
                augmented_foreground
            ),
            consensus_core_mask=augmented_core,
            permutation=transform.permutation,
            flips=transform.flips,
        )
    )

    if refreshed_161:
        raise AssertionError(
            "第161 epoch 不应改写冻结关系记忆"
        )

    frozen_memory = manager.memories[
        "syn_teacher_test"
    ]

    if frozen_memory.current.epoch != 160:
        raise AssertionError(
            "stable 阶段关系记忆没有冻结在第160轮"
        )

    if (
        frozen_memory.previous is None
        or frozen_memory.previous.epoch != 156
    ):
        raise AssertionError(
            "冻结关系记忆没有保留第160轮之前的快照"
        )

    ensemble_epochs = manager.get_relation_ensemble_epochs(
        "syn_teacher_test"
    )

    if ensemble_epochs != (141, 146, 151, 156, 160):
        raise AssertionError(
            f"冻结关系集成轮次错误：{ensemble_epochs}"
        )

    ensemble_probability = (
        manager.get_ensemble_relation_probability(
            sample_id="syn_teacher_test",
            pairs=pairs,
            permutation=transform.permutation,
            flips=transform.flips,
        )
    )

    if (
        ensemble_probability is None
        or ensemble_probability.shape != (len(pairs),)
        or not torch.isfinite(ensemble_probability).all()
    ):
        raise AssertionError("冻结关系集成概率无效")

    if not torch.equal(
        manager.get_partition(
            sample_id="syn_teacher_test",
            permutation=transform.permutation,
            flips=transform.flips,
        ),
        partition_160,
    ):
        raise AssertionError(
            "stable 阶段冻结分区发生改变"
        )

    # --------------------------------------------------
    # 第180轮稳定候选通过门控；第200轮异常候选被拒绝
    # --------------------------------------------------
    refreshed_180 = manager.refresh_sample_memory(
        sample_id="syn_teacher_test",
        epoch=180,
        teacher_embedding=teacher_embedding_160,
        foreground_mask=augmented_foreground,
        consensus_core_mask=augmented_core,
        permutation=transform.permutation,
        flips=transform.flips,
    )

    if not (
        refreshed_180.ran
        and refreshed_180.accepted
        and refreshed_180.partition_ari >= 0.999
    ):
        raise AssertionError(
            f"第180 epoch 稳定候选未通过门控：{refreshed_180}"
        )

    snapshot_180 = manager.memories[
        "syn_teacher_test"
    ].current
    ensemble_epochs = manager.get_relation_ensemble_epochs(
        "syn_teacher_test"
    )

    if ensemble_epochs != (146, 151, 156, 160, 180):
        raise AssertionError(
            f"stable 接受后的关系集成轮次错误：{ensemble_epochs}"
        )

    abnormal_snapshot = copy.deepcopy(snapshot_180)
    abnormal_snapshot.epoch = 200
    number_of_points = len(abnormal_snapshot.partition_labels)
    abnormal_snapshot.partition_labels = torch.arange(
        1,
        number_of_points + 1,
        dtype=torch.int32,
    )
    abnormal_snapshot.cluster_centers = (
        abnormal_snapshot.embeddings.float().clone()
    )
    abnormal_snapshot.number_of_clusters = number_of_points

    original_create_snapshot = manager._create_snapshot
    manager._create_snapshot = lambda **_: abnormal_snapshot
    try:
        rejected_200 = manager.refresh_sample_memory(
            sample_id="syn_teacher_test",
            epoch=200,
            teacher_embedding=teacher_embedding_160,
            foreground_mask=augmented_foreground,
            consensus_core_mask=augmented_core,
            permutation=transform.permutation,
            flips=transform.flips,
        )
    finally:
        manager._create_snapshot = original_create_snapshot

    if not rejected_200.ran or rejected_200.accepted:
        raise AssertionError("第200 epoch 异常候选应被门控拒绝")

    if manager.get_memory_epoch("syn_teacher_test") != 180:
        raise AssertionError("被拒绝的候选污染了当前关系记忆")

    if manager.get_relation_ensemble_epochs(
        "syn_teacher_test"
    ) != ensemble_epochs:
        raise AssertionError("被拒绝的候选污染了关系快照集成")

    # --------------------------------------------------
    # 保存和恢复状态
    # --------------------------------------------------
    exported_state = manager.export_state()

    restored_manager = EMATeacherManager(
        student_model=student,
        ema_decay=0.9,
        mean_shift_bandwidth=0.6,
        max_mean_shift_points=1000,
    )

    restored_manager.load_state(
        exported_state
    )

    restored_memory = (
        restored_manager.memories[
            "syn_teacher_test"
        ]
    )

    if restored_memory.current.epoch != 180:
        raise AssertionError(
            "恢复后的 current epoch 错误"
        )

    if restored_memory.previous is None:
        raise AssertionError(
            "恢复后 previous 快照丢失"
        )

    if restored_memory.previous.epoch != 160:
        raise AssertionError(
            "恢复后的 previous epoch 错误"
        )

    if restored_manager.get_relation_ensemble_epochs(
        "syn_teacher_test"
    ) != ensemble_epochs:
        raise AssertionError("恢复后冻结关系集成轮次丢失")

    if restored_memory.current.clustering_mode != expected_mode:
        raise AssertionError(
            "恢复后丢失了聚类更新模式"
        )

    if not torch.allclose(
        restored_memory.current.cluster_centers,
        snapshot_180.cluster_centers,
    ):
        raise AssertionError(
            "恢复后丢失了本轮完整 MeanShift 聚类中心"
        )

    # --------------------------------------------------
    # 兼容升级前没有中心/更新模式字段的快照
    # --------------------------------------------------
    legacy_snapshot_state = snapshot_41.to_dict()
    legacy_snapshot_state.pop("cluster_centers")
    legacy_snapshot_state.pop("number_of_fit_points")
    legacy_snapshot_state.pop("clustering_mode")

    restored_legacy_snapshot = (
        TeacherSnapshot.from_dict(
            legacy_snapshot_state
        )
    )

    if restored_legacy_snapshot.cluster_centers.numel() == 0:
        raise AssertionError(
            "旧检查点没有从嵌入和分区恢复聚类中心"
        )

    if restored_legacy_snapshot.clustering_mode != (
        "full_mean_shift"
    ):
        raise AssertionError(
            "旧检查点的聚类模式兼容默认值错误"
        )

    print("EMATeacherManager self-test passed.")
    print(
        "EMA decay             :",
        manager.ema_decay,
    )
    print(
        "memory schedule       :",
        "progressive/5; stable/20 with acceptance gate",
    )
    print(
        "partition strategy    :",
        CFG.mean_shift_training_policy,
    )
    print(
        "current snapshot epoch:",
        manager.memories[
            "syn_teacher_test"
        ].current.epoch,
    )
    print(
        "previous snapshot epoch:",
        manager.memories[
            "syn_teacher_test"
        ].previous.epoch,
    )
    print(
        "relation ensemble     :",
        ensemble_epochs,
    )
    print(
        "partition clusters    :",
        manager.memories[
            "syn_teacher_test"
        ].current.number_of_clusters,
    )
    print(
        "current cluster mode  :",
        manager.memories[
            "syn_teacher_test"
        ].current.clustering_mode,
    )
    print(
        "foreground points     :",
        len(
            manager.memories[
                "syn_teacher_test"
            ].current.foreground_indices
        ),
    )
    print(
        "relation probabilities:",
        tuple(previous_probability.shape),
    )
    print(
        "state restore         :",
        True,
    )
    print(
        "legacy state restore  :",
        True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EMA Teacher 与关系记忆自检"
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

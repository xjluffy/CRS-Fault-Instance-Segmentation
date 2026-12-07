import argparse
import hashlib
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from dsr_config import CFG


PAIR_LOCAL_SAME = 0
PAIR_LOCAL_DIFFERENT = 1
PAIR_LONG_SAME = 2
PAIR_LONG_DIFFERENT = 3
PAIR_CONFLICT = 4
PAIR_CONSENSUS_BOUNDARY = 5
PAIR_INTERSECTION_HARD = 6


PAIR_TYPE_NAMES = {
    PAIR_LOCAL_SAME: "local_same",
    PAIR_LOCAL_DIFFERENT: "local_different",
    PAIR_LONG_SAME: "long_same",
    PAIR_LONG_DIFFERENT: "long_different",
    PAIR_CONFLICT: "source_conflict",
    PAIR_CONSENSUS_BOUNDARY: "consensus_boundary",
    PAIR_INTERSECTION_HARD: "intersection_hard",
}


def build_strict_consensus_core_mask(
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
    foreground_mask: torch.Tensor,
    minimum_iou: float = CFG.strict_consensus_min_iou,
) -> torch.Tensor:
    """
    构造实例编号置换不变的A/B严格共识核心。

    先按三维区域IoU对A、B实例执行Hungarian一对一匹配，
    只保留IoU达到阈值的匹配，再取匹配实例的体素交集。
    返回bool Tensor [D,H,W]。该过程不会修改A/B实例编号。
    """
    if (
        pseudo_a.ndim != 3
        or pseudo_b.ndim != 3
        or foreground_mask.ndim != 3
    ):
        raise ValueError("严格共识核心要求三个输入均为[D,H,W]")

    if not (
        pseudo_a.shape
        == pseudo_b.shape
        == foreground_mask.shape
    ):
        raise ValueError("严格共识核心输入形状不一致")

    if not 0.0 < float(minimum_iou) <= 1.0:
        raise ValueError("minimum_iou必须位于(0,1]")

    if (
        pseudo_a.device.type != "cpu"
        or pseudo_b.device.type != "cpu"
        or foreground_mask.device.type != "cpu"
    ):
        raise ValueError("严格共识核心应在CPU增强阶段构造")

    label_a = pseudo_a.detach().contiguous().numpy().astype(
        np.int64,
        copy=False,
    )
    label_b = pseudo_b.detach().contiguous().numpy().astype(
        np.int64,
        copy=False,
    )
    foreground = (
        foreground_mask.detach().contiguous().numpy().astype(
            bool,
            copy=False,
        )
    )
    valid_a_mask = foreground & (label_a > 0)
    valid_b_mask = foreground & (label_b > 0)
    joint_valid = valid_a_mask & valid_b_mask

    output = np.zeros(foreground.shape, dtype=bool)
    if not np.any(joint_valid):
        return torch.from_numpy(output)

    # 实例大小必须分别在A/B各自的有效区域计算。若只在两者
    # 同时为正的交集上统计，会忽略某个来源漏标的区域并虚高IoU。
    labels_a, sizes_a = np.unique(
        label_a[valid_a_mask],
        return_counts=True,
    )
    labels_b, sizes_b = np.unique(
        label_b[valid_b_mask],
        return_counts=True,
    )
    number_a = int(labels_a.size)
    number_b = int(labels_b.size)
    joint_a = label_a[joint_valid]
    joint_b = label_b[joint_valid]
    inverse_a = np.searchsorted(labels_a, joint_a)
    inverse_b = np.searchsorted(labels_b, joint_b)
    joint_index = inverse_a * number_b + inverse_b
    intersections = np.bincount(
        joint_index,
        minlength=number_a * number_b,
    ).reshape(number_a, number_b).astype(np.float64)
    sizes_a = sizes_a.astype(np.float64, copy=False)
    sizes_b = sizes_b.astype(np.float64, copy=False)
    unions = (
        sizes_a[:, None]
        + sizes_b[None, :]
        - intersections
    )
    iou = np.divide(
        intersections,
        unions,
        out=np.zeros_like(intersections),
        where=unions > 0,
    )

    matched_a, matched_b = linear_sum_assignment(-iou)
    for index_a, index_b in zip(matched_a, matched_b):
        if iou[index_a, index_b] < float(minimum_iou):
            continue
        output |= (
            joint_valid
            & (label_a == labels_a[index_a])
            & (label_b == labels_b[index_b])
        )

    return torch.from_numpy(output)


def build_dual_source_hard_masks(
    pseudo_a: torch.Tensor,
    pseudo_b: torch.Tensor,
    foreground_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    根据六邻域关系构建标签编号无关的困难区域掩膜。

    共识边界：相邻两个有效前景点在 A、B 中都属于不同实例。
    交叉困难：A、B 对相邻点是否同实例的判断互相冲突。

    返回的两个 bool Tensor 与输入空间形状一致，并同时标记困难
    邻接边的两个端点。这里比较的是实例关系而不是实例编号，因而
    不要求 pseudo_a 与 pseudo_b 预先对齐编号。
    """
    if (
        pseudo_a.ndim != 3
        or pseudo_b.ndim != 3
        or foreground_mask.ndim != 3
    ):
        raise ValueError("困难区域掩膜要求三个输入均为[D,H,W]")

    if not (
        pseudo_a.shape
        == pseudo_b.shape
        == foreground_mask.shape
    ):
        raise ValueError("困难区域掩膜输入形状不一致")

    valid = (
        foreground_mask.bool()
        & (pseudo_a > 0)
        & (pseudo_b > 0)
    )

    consensus_boundary = torch.zeros_like(
        valid,
        dtype=torch.bool,
    )
    intersection_hard = torch.zeros_like(
        valid,
        dtype=torch.bool,
    )

    for axis in range(3):
        left_slices = [slice(None)] * 3
        right_slices = [slice(None)] * 3
        left_slices[axis] = slice(0, -1)
        right_slices[axis] = slice(1, None)
        left = tuple(left_slices)
        right = tuple(right_slices)

        edge_valid = valid[left] & valid[right]
        same_a = pseudo_a[left] == pseudo_a[right]
        same_b = pseudo_b[left] == pseudo_b[right]

        consensus_edge = (
            edge_valid
            & (~same_a)
            & (~same_b)
        )
        intersection_edge = (
            edge_valid
            & torch.logical_xor(same_a, same_b)
        )

        consensus_boundary[left] |= consensus_edge
        consensus_boundary[right] |= consensus_edge
        intersection_hard[left] |= intersection_edge
        intersection_hard[right] |= intersection_edge

    return consensus_boundary, intersection_hard


@dataclass
class SparsePairBatch:
    """
    一个 batch 中采样出的全部稀疏点对。

    index_i/index_j 是展平后的体素位置，展平顺序与
    tensor.reshape(-1) 一致。
    """

    batch_index: torch.Tensor
    index_i: torch.Tensor
    index_j: torch.Tensor

    relation_a: torch.Tensor
    relation_b: torch.Tensor

    source_target: torch.Tensor
    source_confidence: torch.Tensor
    core_pair_mask: torch.Tensor
    visibility_weight: torch.Tensor
    visible_endpoint_count: torch.Tensor

    pair_type: torch.Tensor
    spatial_shape: Tuple[int, int, int]

    statistics: List[Dict[str, Any]]

    def __len__(self) -> int:
        return int(self.index_i.numel())

    def validate(self) -> None:
        number_of_pairs = len(self)

        tensor_fields = (
            self.batch_index,
            self.index_i,
            self.index_j,
            self.relation_a,
            self.relation_b,
            self.source_target,
            self.source_confidence,
            self.core_pair_mask,
            self.visibility_weight,
            self.visible_endpoint_count,
            self.pair_type,
        )

        for tensor in tensor_fields:
            if tensor.numel() != number_of_pairs:
                raise ValueError(
                    "SparsePairBatch 中的 Tensor 长度不一致"
                )

        if number_of_pairs == 0:
            return

        if not torch.all(self.index_i < self.index_j):
            raise ValueError(
                "点对必须使用 index_i < index_j 的规范顺序"
            )

        number_of_voxels = int(
            np.prod(self.spatial_shape)
        )

        if torch.any(self.index_i < 0):
            raise ValueError("index_i 中存在负数")

        if torch.any(self.index_j >= number_of_voxels):
            raise ValueError("index_j 超出三维体范围")

        expected_target = (
            self.relation_a + self.relation_b
        ) / 2.0

        if not torch.allclose(
            self.source_target,
            expected_target,
        ):
            raise ValueError(
                "source_target 不等于 (rA+rB)/2"
            )

        expected_confidence = (
            self.relation_a == self.relation_b
        ).float()

        if not torch.equal(
            self.source_confidence,
            expected_confidence,
        ):
            raise ValueError(
                "source_confidence 计算错误"
            )

        if torch.any(
            self.core_pair_mask
            * (1.0 - self.source_confidence)
            > 0
        ):
            raise ValueError(
                "共识核心点对不应包含A/B关系冲突"
            )

        if torch.any(
            (self.visibility_weight < 0.0)
            | (self.visibility_weight > 1.0)
        ):
            raise ValueError("点对可见性权重必须位于[0,1]")

        if torch.any(
            (self.visible_endpoint_count < 0)
            | (self.visible_endpoint_count > 2)
        ):
            raise ValueError("可见端点数量必须是0、1或2")

    def to(
        self,
        device: torch.device,
    ) -> "SparsePairBatch":
        """将点对 Tensor 移动到指定设备。"""
        return SparsePairBatch(
            batch_index=self.batch_index.to(device),
            index_i=self.index_i.to(device),
            index_j=self.index_j.to(device),
            relation_a=self.relation_a.to(device),
            relation_b=self.relation_b.to(device),
            source_target=self.source_target.to(device),
            source_confidence=self.source_confidence.to(device),
            core_pair_mask=self.core_pair_mask.to(device),
            visibility_weight=self.visibility_weight.to(device),
            visible_endpoint_count=(
                self.visible_endpoint_count.to(device)
            ),
            pair_type=self.pair_type.to(device),
            spatial_shape=self.spatial_shape,
            statistics=self.statistics,
        )

    def gather_embeddings(
        self,
        embedding: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从网络输出中取出每个点对两端的嵌入。

        embedding:
            [B,C,D,H,W]

        返回：
            embedding_i: [P,C]
            embedding_j: [P,C]
        """
        if embedding.ndim != 5:
            raise ValueError(
                "embedding 必须是 [B,C,D,H,W]"
            )

        if tuple(embedding.shape[-3:]) != self.spatial_shape:
            raise ValueError(
                "embedding 空间尺寸与点对空间尺寸不一致："
                f"{tuple(embedding.shape[-3:])} != "
                f"{self.spatial_shape}"
            )

        if self.index_i.device != embedding.device:
            raise ValueError(
                "请先调用 pairs.to(embedding.device)"
            )

        # [B,C,D,H,W] -> [B,D*H*W,C]
        flattened = embedding.permute(
            0,
            2,
            3,
            4,
            1,
        ).reshape(
            embedding.shape[0],
            -1,
            embedding.shape[1],
        )

        embedding_i = flattened[
            self.batch_index,
            self.index_i,
        ]

        embedding_j = flattened[
            self.batch_index,
            self.index_j,
        ]

        return embedding_i, embedding_j


class DualSourcePairSampler:
    """
    双源稀疏关系点对采样器。

    点对类型：

        1. 局部同实例共识点对
        2. 局部异实例共识点对
        3. 长程同实例共识点对
        4. 长程异实例共识点对
        5. 双来源冲突点对
        6. 共识边界困难点对
        7. 交叉歧义困难点对

    只从 A、B 均给出有效实例编号的位置采样。
    """

    def __init__(
        self,
        local_pair_count: int = CFG.local_pair_count,
        consensus_boundary_pair_count: Optional[int] = None,
        intersection_hard_pair_count: Optional[int] = None,
        long_same_pair_count: int = (
            CFG.long_same_pair_count
        ),
        long_different_pair_count: int = (
            CFG.long_different_pair_count
        ),
        conflict_pair_count: int = (
            CFG.conflict_pair_count
        ),
        local_radius: int = CFG.local_radius,
        spatial_bin_size: int = CFG.pair_spatial_bin_size,
        uniform_anchor_fraction: float = (
            CFG.pair_uniform_anchor_fraction
        ),
        instance_anchor_fraction: float = (
            CFG.pair_instance_anchor_fraction
        ),
        spatial_anchor_fraction: float = (
            CFG.pair_spatial_anchor_fraction
        ),
        small_group_voxel_threshold: int = (
            CFG.small_joint_group_voxel_threshold
        ),
        small_group_min_local_same_pairs: int = (
            CFG.small_group_min_local_same_pairs
        ),
        small_group_seed_budget_fraction: float = (
            CFG.small_group_seed_budget_fraction
        ),
        random_seed: int = CFG.random_seed,
        max_attempt_multiplier: int = 30,
    ):
        if consensus_boundary_pair_count is None:
            consensus_boundary_pair_count = int(round(
                local_pair_count
                * CFG.consensus_boundary_pair_count
                / max(CFG.local_pair_count, 1)
            ))

        if intersection_hard_pair_count is None:
            intersection_hard_pair_count = int(round(
                local_pair_count
                * CFG.intersection_hard_pair_count
                / max(CFG.local_pair_count, 1)
            ))

        counts = (
            local_pair_count,
            consensus_boundary_pair_count,
            intersection_hard_pair_count,
            long_same_pair_count,
            long_different_pair_count,
            conflict_pair_count,
        )

        if any(count < 0 for count in counts):
            raise ValueError(
                "所有点对数量必须大于或等于 0"
            )

        if local_radius <= 0:
            raise ValueError(
                "local_radius 必须大于 0"
            )

        if spatial_bin_size <= 0:
            raise ValueError("spatial_bin_size 必须大于0")

        anchor_fractions = (
            uniform_anchor_fraction,
            instance_anchor_fraction,
            spatial_anchor_fraction,
        )
        if (
            any(value < 0.0 for value in anchor_fractions)
            or abs(sum(anchor_fractions) - 1.0) > 1e-6
        ):
            raise ValueError("三种局部锚点采样比例必须非负且和为1")

        if small_group_voxel_threshold <= 0:
            raise ValueError("small_group_voxel_threshold 必须大于0")
        if small_group_min_local_same_pairs < 0:
            raise ValueError("小实例最低局部同类点对数不能小于0")
        if not 0.0 <= small_group_seed_budget_fraction <= 1.0:
            raise ValueError("小实例保障预算比例必须位于[0,1]")

        if (
            consensus_boundary_pair_count
            + intersection_hard_pair_count
            > local_pair_count
        ):
            raise ValueError(
                "共识边界和交叉困难点对预算之和"
                "不能超过 local_pair_count"
            )

        self.local_pair_count = int(
            local_pair_count
        )
        self.consensus_boundary_pair_count = int(
            consensus_boundary_pair_count
        )
        self.intersection_hard_pair_count = int(
            intersection_hard_pair_count
        )
        self.long_same_pair_count = int(
            long_same_pair_count
        )
        self.long_different_pair_count = int(
            long_different_pair_count
        )
        self.conflict_pair_count = int(
            conflict_pair_count
        )
        self.local_radius = int(local_radius)
        self.spatial_bin_size = int(spatial_bin_size)
        self.uniform_anchor_fraction = float(
            uniform_anchor_fraction
        )
        self.instance_anchor_fraction = float(
            instance_anchor_fraction
        )
        self.spatial_anchor_fraction = float(
            spatial_anchor_fraction
        )
        self.small_group_voxel_threshold = int(
            small_group_voxel_threshold
        )
        self.small_group_min_local_same_pairs = int(
            small_group_min_local_same_pairs
        )
        self.small_group_seed_budget_fraction = float(
            small_group_seed_budget_fraction
        )
        self.random_seed = int(random_seed)

        self.max_attempt_multiplier = int(
            max_attempt_multiplier
        )

    def _seed_for_sample(
        self,
        sample_id: str,
        epoch: int,
    ) -> int:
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
            + epoch * 1_000_033
            + sample_offset
        )

        return seed % (2**63 - 1)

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
                "sample_id 数量与 batch_size 不一致"
            )

        return result

    @staticmethod
    def _linear_to_coordinate(
        linear_index: int,
        spatial_shape: Sequence[int],
    ) -> Tuple[int, int, int]:
        depth, height, width = spatial_shape

        coordinate_d = linear_index // (
            height * width
        )

        remainder = linear_index % (
            height * width
        )

        coordinate_h = remainder // width
        coordinate_w = remainder % width

        return (
            coordinate_d,
            coordinate_h,
            coordinate_w,
        )

    @staticmethod
    def _coordinate_to_linear(
        coordinate_d: int,
        coordinate_h: int,
        coordinate_w: int,
        spatial_shape: Sequence[int],
    ) -> int:
        _, height, width = spatial_shape

        return (
            coordinate_d * height * width
            + coordinate_h * width
            + coordinate_w
        )

    def _is_long_range(
        self,
        index_i: int,
        index_j: int,
        spatial_shape: Sequence[int],
    ) -> bool:
        coordinate_i = self._linear_to_coordinate(
            index_i,
            spatial_shape,
        )

        coordinate_j = self._linear_to_coordinate(
            index_j,
            spatial_shape,
        )

        chebyshev_distance = max(
            abs(value_i - value_j)
            for value_i, value_j in zip(
                coordinate_i,
                coordinate_j,
            )
        )

        return chebyshev_distance > self.local_radius

    def _spatial_bin_key(
        self,
        linear_index: int,
        spatial_shape: Sequence[int],
    ) -> Tuple[int, int, int]:
        coordinate = self._linear_to_coordinate(
            linear_index,
            spatial_shape,
        )
        return tuple(
            int(value) // self.spatial_bin_size
            for value in coordinate
        )

    def _build_spatial_index_groups(
        self,
        indices: np.ndarray,
        spatial_shape: Sequence[int],
    ) -> List[np.ndarray]:
        bins: Dict[Tuple[int, int, int], List[int]] = {}
        for linear_index in indices.tolist():
            key = self._spatial_bin_key(
                int(linear_index),
                spatial_shape,
            )
            bins.setdefault(key, []).append(int(linear_index))
        return [
            np.asarray(values, dtype=np.int64)
            for values in bins.values()
            if values
        ]

    def _stratified_hard_candidate_order(
        self,
        candidates: np.ndarray,
        spatial_shape: Sequence[int],
        rng: random.Random,
    ) -> List[int]:
        """按边中点空间网格轮询，避免困难点集中在单一区域。"""
        bins: Dict[Tuple[int, int, int], List[int]] = {}
        for candidate_index, pair in enumerate(candidates):
            coordinate_i = self._linear_to_coordinate(
                int(pair[0]),
                spatial_shape,
            )
            coordinate_j = self._linear_to_coordinate(
                int(pair[1]),
                spatial_shape,
            )
            midpoint = tuple(
                (left + right) // 2
                for left, right in zip(
                    coordinate_i,
                    coordinate_j,
                )
            )
            key = tuple(
                value // self.spatial_bin_size
                for value in midpoint
            )
            bins.setdefault(key, []).append(candidate_index)

        bin_values = list(bins.values())
        for values in bin_values:
            rng.shuffle(values)
        rng.shuffle(bin_values)

        order: List[int] = []
        depth = 0
        while True:
            added = False
            for values in bin_values:
                if depth < len(values):
                    order.append(values[depth])
                    added = True
            if not added:
                break
            depth += 1
        return order

    @staticmethod
    def _source_relations(
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
        index_i: int,
        index_j: int,
    ) -> Tuple[int, int]:
        relation_a = int(
            label_a_flat[index_i]
            == label_a_flat[index_j]
        )

        relation_b = int(
            label_b_flat[index_i]
            == label_b_flat[index_j]
        )

        return relation_a, relation_b

    @staticmethod
    def _canonical_pair(
        index_i: int,
        index_j: int,
    ) -> Optional[Tuple[int, int]]:
        if index_i == index_j:
            return None

        if index_i < index_j:
            return index_i, index_j

        return index_j, index_i

    @staticmethod
    def _build_joint_groups(
        valid_flat: np.ndarray,
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        按 (label_A, label_B) 联合编号对体素分组。

        联合编号只用于提高采样效率，不要求 A/B 编号一致。
        """
        valid_indices = np.flatnonzero(
            valid_flat
        ).astype(np.int64)

        if valid_indices.size == 0:
            return []

        joint_labels = np.stack(
            (
                label_a_flat[valid_indices],
                label_b_flat[valid_indices],
            ),
            axis=1,
        )

        unique_joint_labels, inverse = np.unique(
            joint_labels,
            axis=0,
            return_inverse=True,
        )

        order = np.argsort(
            inverse,
            kind="stable",
        )

        counts = np.bincount(
            inverse,
            minlength=len(unique_joint_labels),
        )

        groups = []
        start = 0

        for group_index, count in enumerate(counts):
            end = start + int(count)

            indices = valid_indices[
                order[start:end]
            ]

            groups.append(
                {
                    "label_a": int(
                        unique_joint_labels[
                            group_index,
                            0,
                        ]
                    ),
                    "label_b": int(
                        unique_joint_labels[
                            group_index,
                            1,
                        ]
                    ),
                    "indices": indices,
                }
            )

            start = end

        return groups

    @staticmethod
    def _build_group_pair_categories(
        groups: List[Dict[str, Any]],
    ) -> Tuple[
        List[Tuple[int, int]],
        List[Tuple[int, int]],
    ]:
        """
        返回：
            consensus_different_groups
            conflict_groups
        """
        if len(groups) > 512:
            raise RuntimeError(
                "联合标签分组超过 512 个。"
                "请先检查伪标签是否包含异常的大量实例编号。"
            )

        different_group_pairs = []
        conflict_group_pairs = []

        for left_index in range(len(groups)):
            left = groups[left_index]

            for right_index in range(
                left_index + 1,
                len(groups),
            ):
                right = groups[right_index]

                same_a = (
                    left["label_a"]
                    == right["label_a"]
                )

                same_b = (
                    left["label_b"]
                    == right["label_b"]
                )

                if not same_a and not same_b:
                    different_group_pairs.append(
                        (left_index, right_index)
                    )
                elif same_a != same_b:
                    conflict_group_pairs.append(
                        (left_index, right_index)
                    )

        return (
            different_group_pairs,
            conflict_group_pairs,
        )

    def _append_pair(
        self,
        records: List[Tuple[int, int, int, int, int, int]],
        used_pairs: set,
        batch_index: int,
        index_i: int,
        index_j: int,
        pair_type: int,
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
    ) -> bool:
        canonical = self._canonical_pair(
            index_i,
            index_j,
        )

        if canonical is None:
            return False

        if canonical in used_pairs:
            return False

        index_i, index_j = canonical

        relation_a, relation_b = (
            self._source_relations(
                label_a_flat,
                label_b_flat,
                index_i,
                index_j,
            )
        )

        if pair_type in (
            PAIR_LOCAL_SAME,
            PAIR_LONG_SAME,
        ):
            if relation_a != 1 or relation_b != 1:
                return False

        if pair_type in (
            PAIR_LOCAL_DIFFERENT,
            PAIR_LONG_DIFFERENT,
        ):
            if relation_a != 0 or relation_b != 0:
                return False

        if pair_type == PAIR_CONFLICT:
            if relation_a == relation_b:
                return False

        if pair_type == PAIR_CONSENSUS_BOUNDARY:
            if relation_a != 0 or relation_b != 0:
                return False

        if pair_type == PAIR_INTERSECTION_HARD:
            if relation_a == relation_b:
                return False

        used_pairs.add(canonical)

        records.append(
            (
                batch_index,
                index_i,
                index_j,
                pair_type,
                relation_a,
                relation_b,
            )
        )

        return True

    @staticmethod
    def _build_hard_edge_candidates(
        valid: np.ndarray,
        label_a: np.ndarray,
        label_b: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        枚举六邻域中的共识边界边和来源冲突边。

        每条无向边只沿正方向枚举一次，因此不会产生重复点对。
        返回数组形状均为[N,2]，保存展平后的两个端点索引。
        """
        spatial_shape = tuple(int(value) for value in valid.shape)
        _, height, width = spatial_shape
        strides = (height * width, width, 1)

        consensus_parts = []
        intersection_parts = []

        for axis in range(3):
            left_slices = [slice(None)] * 3
            right_slices = [slice(None)] * 3
            left_slices[axis] = slice(0, -1)
            right_slices[axis] = slice(1, None)
            left = tuple(left_slices)
            right = tuple(right_slices)

            edge_valid = valid[left] & valid[right]
            same_a = label_a[left] == label_a[right]
            same_b = label_b[left] == label_b[right]

            masks_and_targets = (
                (
                    edge_valid & (~same_a) & (~same_b),
                    consensus_parts,
                ),
                (
                    edge_valid & np.logical_xor(same_a, same_b),
                    intersection_parts,
                ),
            )

            for edge_mask, destination in masks_and_targets:
                coordinates = np.nonzero(edge_mask)

                if coordinates[0].size == 0:
                    continue

                left_indices = (
                    coordinates[0].astype(np.int64) * height * width
                    + coordinates[1].astype(np.int64) * width
                    + coordinates[2].astype(np.int64)
                )
                right_indices = left_indices + strides[axis]

                destination.append(
                    np.stack(
                        (left_indices, right_indices),
                        axis=1,
                    )
                )

        def concatenate(parts: List[np.ndarray]) -> np.ndarray:
            if not parts:
                return np.empty((0, 2), dtype=np.int64)

            return np.concatenate(parts, axis=0).astype(
                np.int64,
                copy=False,
            )

        return concatenate(consensus_parts), concatenate(intersection_parts)

    def _sample_hard_edge_pairs(
        self,
        records: List[Tuple[int, int, int, int, int, int]],
        used_pairs: set,
        batch_index: int,
        candidates: np.ndarray,
        requested_count: int,
        pair_type: int,
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
        spatial_shape: Sequence[int],
        rng: random.Random,
    ) -> int:
        """从已枚举的困难邻接边中无放回采样。"""
        if requested_count <= 0 or len(candidates) == 0:
            return 0

        candidate_order = self._stratified_hard_candidate_order(
            candidates=candidates,
            spatial_shape=spatial_shape,
            rng=rng,
        )
        added = 0

        for candidate_index in candidate_order:
            index_i, index_j = candidates[candidate_index]
            success = self._append_pair(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                index_i=int(index_i),
                index_j=int(index_j),
                pair_type=pair_type,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
            )

            if success:
                added += 1

            if added >= requested_count:
                break

        return added

    def _sample_local_pairs(
        self,
        records: List[Tuple[int, int, int, int, int, int]],
        used_pairs: set,
        batch_index: int,
        valid_flat: np.ndarray,
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
        spatial_shape: Sequence[int],
        groups: List[Dict[str, Any]],
        rng: random.Random,
        requested_count: int,
    ) -> None:
        """
        采样局部来源共识点对，并尽量平衡同实例和异实例。
        """
        if requested_count <= 0:
            return

        valid_indices = np.flatnonzero(
            valid_flat
        )

        if valid_indices.size < 2:
            return

        eligible_groups = [
            group["indices"]
            for group in groups
            if len(group["indices"]) > 0
        ]
        spatial_groups = self._build_spatial_index_groups(
            indices=valid_indices,
            spatial_shape=spatial_shape,
        )

        def sample_anchor() -> int:
            draw = rng.random()
            uniform_end = self.uniform_anchor_fraction
            instance_end = (
                uniform_end + self.instance_anchor_fraction
            )

            if draw < uniform_end:
                source = valid_indices
            elif draw < instance_end and eligible_groups:
                source = eligible_groups[
                    rng.randrange(len(eligible_groups))
                ]
            elif spatial_groups:
                source = spatial_groups[
                    rng.randrange(len(spatial_groups))
                ]
            else:
                source = valid_indices

            return int(source[rng.randrange(len(source))])

        same_candidates = []
        different_candidates = []
        candidate_seen = set()

        maximum_attempts = max(
            100,
            requested_count
            * self.max_attempt_multiplier,
        )

        attempts = 0

        while (
            attempts < maximum_attempts
            and (
                len(same_candidates)
                < requested_count
                or len(different_candidates)
                < requested_count
            )
        ):
            attempts += 1

            anchor = sample_anchor()

            coordinate_d, coordinate_h, coordinate_w = (
                self._linear_to_coordinate(
                    anchor,
                    spatial_shape,
                )
            )

            offset_d = rng.randint(
                -self.local_radius,
                self.local_radius,
            )
            offset_h = rng.randint(
                -self.local_radius,
                self.local_radius,
            )
            offset_w = rng.randint(
                -self.local_radius,
                self.local_radius,
            )

            if (
                offset_d == 0
                and offset_h == 0
                and offset_w == 0
            ):
                continue

            target_d = coordinate_d + offset_d
            target_h = coordinate_h + offset_h
            target_w = coordinate_w + offset_w

            depth, height, width = spatial_shape

            if not (
                0 <= target_d < depth
                and 0 <= target_h < height
                and 0 <= target_w < width
            ):
                continue

            target = self._coordinate_to_linear(
                target_d,
                target_h,
                target_w,
                spatial_shape,
            )

            if not valid_flat[target]:
                continue

            canonical = self._canonical_pair(
                anchor,
                target,
            )

            if canonical is None:
                continue

            if (
                canonical in candidate_seen
                or canonical in used_pairs
            ):
                continue

            relation_a, relation_b = (
                self._source_relations(
                    label_a_flat,
                    label_b_flat,
                    canonical[0],
                    canonical[1],
                )
            )

            # 局部冲突点对留给专门的 conflict 采样。
            if relation_a != relation_b:
                continue

            candidate_seen.add(canonical)

            if relation_a == 1:
                if (
                    len(same_candidates)
                    < requested_count
                ):
                    same_candidates.append(canonical)
            else:
                if (
                    len(different_candidates)
                    < requested_count
                ):
                    different_candidates.append(
                        canonical
                    )

        rng.shuffle(same_candidates)
        rng.shuffle(different_candidates)

        target_same = requested_count // 2
        target_different = (
            requested_count - target_same
        )

        selected_same = same_candidates[
            :target_same
        ]

        selected_different = different_candidates[
            :target_different
        ]

        remaining_count = (
            requested_count
            - len(selected_same)
            - len(selected_different)
        )

        # 如果某一类不足，用另一类的剩余候选补齐。
        leftovers = (
            same_candidates[len(selected_same):]
            + different_candidates[
                len(selected_different):
            ]
        )

        rng.shuffle(leftovers)

        extra_pairs = leftovers[:remaining_count]

        selected_same_set = set(selected_same)

        for index_i, index_j in (
            selected_same
            + selected_different
            + extra_pairs
        ):
            relation_a, relation_b = (
                self._source_relations(
                    label_a_flat,
                    label_b_flat,
                    index_i,
                    index_j,
                )
            )

            if relation_a == 1:
                pair_type = PAIR_LOCAL_SAME
            else:
                pair_type = PAIR_LOCAL_DIFFERENT

            self._append_pair(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                index_i=index_i,
                index_j=index_j,
                pair_type=pair_type,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
            )

    def _sample_small_group_local_same_pairs(
        self,
        records: List[Tuple[int, int, int, int, int, int]],
        used_pairs: set,
        batch_index: int,
        groups: List[Dict[str, Any]],
        requested_count: int,
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
        spatial_shape: Sequence[int],
        rng: random.Random,
    ) -> int:
        """在局部总预算内为小联合实例保留最低同类点对。"""
        if (
            requested_count <= 0
            or self.small_group_min_local_same_pairs <= 0
        ):
            return 0

        eligible = [
            group
            for group in groups
            if (
                2 <= len(group["indices"])
                <= self.small_group_voxel_threshold
            )
        ]
        rng.shuffle(eligible)
        added_total = 0
        depth, height, width = spatial_shape

        for group in eligible:
            if added_total >= requested_count:
                break
            indices = group["indices"]
            index_set = {
                int(index)
                for index in indices.tolist()
            }
            target_for_group = min(
                self.small_group_min_local_same_pairs,
                requested_count - added_total,
            )
            added_group = 0
            attempts = 0
            maximum_attempts = max(
                50,
                target_for_group * self.max_attempt_multiplier,
            )
            while (
                added_group < target_for_group
                and attempts < maximum_attempts
            ):
                attempts += 1
                anchor = int(indices[rng.randrange(len(indices))])
                coordinate_d, coordinate_h, coordinate_w = (
                    self._linear_to_coordinate(anchor, spatial_shape)
                )
                offset = (
                    rng.randint(-self.local_radius, self.local_radius),
                    rng.randint(-self.local_radius, self.local_radius),
                    rng.randint(-self.local_radius, self.local_radius),
                )
                if offset == (0, 0, 0):
                    continue
                target_coordinate = (
                    coordinate_d + offset[0],
                    coordinate_h + offset[1],
                    coordinate_w + offset[2],
                )
                if not (
                    0 <= target_coordinate[0] < depth
                    and 0 <= target_coordinate[1] < height
                    and 0 <= target_coordinate[2] < width
                ):
                    continue
                target = self._coordinate_to_linear(
                    *target_coordinate,
                    spatial_shape,
                )
                if target not in index_set:
                    continue
                if self._append_pair(
                    records=records,
                    used_pairs=used_pairs,
                    batch_index=batch_index,
                    index_i=anchor,
                    index_j=target,
                    pair_type=PAIR_LOCAL_SAME,
                    label_a_flat=label_a_flat,
                    label_b_flat=label_b_flat,
                ):
                    added_group += 1
                    added_total += 1

        return added_total

    def _sample_long_same_pairs(
        self,
        records: List[Tuple[int, int, int, int, int, int]],
        used_pairs: set,
        batch_index: int,
        groups: List[Dict[str, Any]],
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
        spatial_shape: Sequence[int],
        rng: random.Random,
    ) -> None:
        eligible_groups = [
            group
            for group in groups
            if len(group["indices"]) >= 2
        ]

        if (
            self.long_same_pair_count == 0
            or not eligible_groups
        ):
            return

        added = 0
        attempts = 0

        maximum_attempts = max(
            100,
            self.long_same_pair_count
            * self.max_attempt_multiplier,
        )

        while (
            added < self.long_same_pair_count
            and attempts < maximum_attempts
        ):
            attempts += 1

            group = eligible_groups[
                rng.randrange(len(eligible_groups))
            ]

            indices = group["indices"]

            index_i = int(
                indices[rng.randrange(len(indices))]
            )
            index_j = int(
                indices[rng.randrange(len(indices))]
            )

            if not self._is_long_range(
                index_i,
                index_j,
                spatial_shape,
            ):
                continue

            success = self._append_pair(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                index_i=index_i,
                index_j=index_j,
                pair_type=PAIR_LONG_SAME,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
            )

            if success:
                added += 1

    def _sample_between_groups(
        self,
        records: List[Tuple[int, int, int, int, int, int]],
        used_pairs: set,
        batch_index: int,
        groups: List[Dict[str, Any]],
        group_pairs: List[Tuple[int, int]],
        requested_count: int,
        pair_type: int,
        require_long_range: bool,
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
        spatial_shape: Sequence[int],
        rng: random.Random,
    ) -> None:
        if requested_count == 0 or not group_pairs:
            return

        added = 0
        attempts = 0

        maximum_attempts = max(
            100,
            requested_count
            * self.max_attempt_multiplier,
        )

        while (
            added < requested_count
            and attempts < maximum_attempts
        ):
            attempts += 1

            left_group_index, right_group_index = (
                group_pairs[
                    rng.randrange(len(group_pairs))
                ]
            )

            left_indices = groups[
                left_group_index
            ]["indices"]

            right_indices = groups[
                right_group_index
            ]["indices"]

            index_i = int(
                left_indices[
                    rng.randrange(len(left_indices))
                ]
            )

            index_j = int(
                right_indices[
                    rng.randrange(len(right_indices))
                ]
            )

            if (
                require_long_range
                and not self._is_long_range(
                    index_i,
                    index_j,
                    spatial_shape,
                )
            ):
                continue

            success = self._append_pair(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                index_i=index_i,
                index_j=index_j,
                pair_type=pair_type,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
            )

            if success:
                added += 1

    @staticmethod
    def _to_batched(
        tensor: torch.Tensor,
        expected_unbatched_ndim: int,
    ) -> torch.Tensor:
        if tensor.ndim == expected_unbatched_ndim:
            return tensor.unsqueeze(0)

        return tensor

    def __call__(
        self,
        batch: Dict[str, Any],
        epoch: int,
    ) -> SparsePairBatch:
        required_keys = (
            "sample_id",
            "pseudo_a",
            "pseudo_b",
            "foreground_mask",
        )

        missing_keys = [
            key
            for key in required_keys
            if key not in batch
        ]

        if missing_keys:
            raise KeyError(
                f"点对采样输入缺少字段：{missing_keys}"
            )

        pseudo_a = self._to_batched(
            batch["pseudo_a"],
            expected_unbatched_ndim=3,
        )

        pseudo_b = self._to_batched(
            batch["pseudo_b"],
            expected_unbatched_ndim=3,
        )

        foreground_mask = self._to_batched(
            batch["foreground_mask"],
            expected_unbatched_ndim=3,
        )

        student_foreground_mask = batch.get(
            "student_foreground_mask"
        )
        if (
            student_foreground_mask is None
            or epoch <= CFG.warmup_epochs
        ):
            # warmup实际输入是完整Teacher视图，因此所有端点可见。
            student_foreground_mask = foreground_mask
        else:
            student_foreground_mask = self._to_batched(
                student_foreground_mask,
                expected_unbatched_ndim=3,
            ).bool()

        consensus_core_mask = batch.get(
            "consensus_core_mask"
        )

        if consensus_core_mask is None:
            consensus_core_mask = torch.stack(
                [
                    build_strict_consensus_core_mask(
                        pseudo_a=pseudo_a[batch_index],
                        pseudo_b=pseudo_b[batch_index],
                        foreground_mask=(
                            foreground_mask[batch_index]
                        ),
                    )
                    for batch_index in range(
                        pseudo_a.shape[0]
                    )
                ],
                dim=0,
            )
        else:
            consensus_core_mask = self._to_batched(
                consensus_core_mask,
                expected_unbatched_ndim=3,
            ).bool()

        if (
            pseudo_a.ndim != 4
            or pseudo_b.ndim != 4
            or foreground_mask.ndim != 4
            or student_foreground_mask.ndim != 4
            or consensus_core_mask.ndim != 4
        ):
            raise ValueError(
                "pseudo_a、pseudo_b、foreground_mask "
                "必须是 [B,D,H,W]"
            )

        if (
            pseudo_a.shape
            != pseudo_b.shape
            or pseudo_a.shape
            != foreground_mask.shape
            or pseudo_a.shape
            != student_foreground_mask.shape
            or pseudo_a.shape
            != consensus_core_mask.shape
        ):
            raise ValueError(
                "A、B 标签和前景掩膜形状不一致"
            )

        if (
            pseudo_a.device.type != "cpu"
            or pseudo_b.device.type != "cpu"
            or foreground_mask.device.type != "cpu"
            or student_foreground_mask.device.type != "cpu"
            or consensus_core_mask.device.type != "cpu"
        ):
            raise ValueError(
                "稀疏点对采样应在 CPU 上、送入 GPU 前完成"
            )

        batch_size = pseudo_a.shape[0]
        spatial_shape = tuple(
            int(value)
            for value in pseudo_a.shape[-3:]
        )

        sample_ids = self._normalise_sample_ids(
            batch["sample_id"],
            batch_size,
        )

        records: List[
            Tuple[int, int, int, int, int, int]
        ] = []

        statistics: List[Dict[str, Any]] = []

        for batch_index in range(batch_size):
            label_a = (
                pseudo_a[batch_index]
                .contiguous()
                .numpy()
                .astype(np.int64, copy=False)
            )

            label_b = (
                pseudo_b[batch_index]
                .contiguous()
                .numpy()
                .astype(np.int64, copy=False)
            )

            foreground = (
                foreground_mask[batch_index]
                .contiguous()
                .numpy()
                .astype(bool, copy=False)
            )

            student_visible = (
                student_foreground_mask[batch_index]
                .contiguous()
                .numpy()
                .astype(bool, copy=False)
            )

            core_mask = (
                consensus_core_mask[batch_index]
                .contiguous()
                .numpy()
                .astype(bool, copy=False)
            )

            # 只有二值前景中 A、B 都给出正实例编号的位置有效。
            dual_valid = (
                foreground
                & (label_a > 0)
                & (label_b > 0)
            )

            valid_flat = dual_valid.reshape(-1)
            label_a_flat = label_a.reshape(-1)
            label_b_flat = label_b.reshape(-1)
            core_flat = core_mask.reshape(-1)

            (
                consensus_boundary_candidates,
                intersection_hard_candidates,
            ) = self._build_hard_edge_candidates(
                valid=dual_valid,
                label_a=label_a,
                label_b=label_b,
            )

            groups = self._build_joint_groups(
                valid_flat=valid_flat,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
            )

            (
                different_group_pairs,
                conflict_group_pairs,
            ) = self._build_group_pair_categories(
                groups
            )

            rng = random.Random(
                self._seed_for_sample(
                    sample_id=sample_ids[batch_index],
                    epoch=epoch,
                )
            )

            used_pairs = set()
            record_start = len(records)

            consensus_boundary_added = (
                self._sample_hard_edge_pairs(
                    records=records,
                    used_pairs=used_pairs,
                    batch_index=batch_index,
                    candidates=(
                        consensus_boundary_candidates
                    ),
                    requested_count=(
                        self.consensus_boundary_pair_count
                    ),
                    pair_type=PAIR_CONSENSUS_BOUNDARY,
                    label_a_flat=label_a_flat,
                    label_b_flat=label_b_flat,
                    spatial_shape=spatial_shape,
                    rng=rng,
                )
            )

            intersection_hard_added = (
                self._sample_hard_edge_pairs(
                    records=records,
                    used_pairs=used_pairs,
                    batch_index=batch_index,
                    candidates=(
                        intersection_hard_candidates
                    ),
                    requested_count=(
                        self.intersection_hard_pair_count
                    ),
                    pair_type=PAIR_INTERSECTION_HARD,
                    label_a_flat=label_a_flat,
                    label_b_flat=label_b_flat,
                    spatial_shape=spatial_shape,
                    rng=rng,
                )
            )

            # 两类困难点对和小实例最低保障都属于local总预算；
            # 候选不足时，普通局部采样自动回填未使用预算。
            local_budget_after_hard = max(
                0,
                self.local_pair_count
                - consensus_boundary_added
                - intersection_hard_added,
            )
            small_group_seed_budget = int(round(
                local_budget_after_hard
                * self.small_group_seed_budget_fraction
            ))
            small_group_seed_added = (
                self._sample_small_group_local_same_pairs(
                    records=records,
                    used_pairs=used_pairs,
                    batch_index=batch_index,
                    groups=groups,
                    requested_count=small_group_seed_budget,
                    label_a_flat=label_a_flat,
                    label_b_flat=label_b_flat,
                    spatial_shape=spatial_shape,
                    rng=rng,
                )
            )
            remaining_local_budget = max(
                0,
                local_budget_after_hard
                - small_group_seed_added,
            )

            self._sample_local_pairs(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                valid_flat=valid_flat,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
                spatial_shape=spatial_shape,
                groups=groups,
                rng=rng,
                requested_count=remaining_local_budget,
            )

            self._sample_long_same_pairs(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                groups=groups,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
                spatial_shape=spatial_shape,
                rng=rng,
            )

            self._sample_between_groups(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                groups=groups,
                group_pairs=different_group_pairs,
                requested_count=(
                    self.long_different_pair_count
                ),
                pair_type=PAIR_LONG_DIFFERENT,
                require_long_range=True,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
                spatial_shape=spatial_shape,
                rng=rng,
            )

            self._sample_between_groups(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                groups=groups,
                group_pairs=conflict_group_pairs,
                requested_count=self.conflict_pair_count,
                pair_type=PAIR_CONFLICT,
                require_long_range=False,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
                spatial_shape=spatial_shape,
                rng=rng,
            )

            sample_records = records[
                record_start:
            ]

            type_counts = {
                name: 0
                for name in PAIR_TYPE_NAMES.values()
            }

            for record in sample_records:
                type_counts[
                    PAIR_TYPE_NAMES[record[3]]
                ] += 1

            unique_endpoints = set()
            visible_pair_counts = {
                0: 0,
                1: 0,
                2: 0,
            }
            student_visible_flat = student_visible.reshape(-1)
            for record in sample_records:
                index_i = int(record[1])
                index_j = int(record[2])
                unique_endpoints.add(index_i)
                unique_endpoints.add(index_j)
                visible_count = int(student_visible_flat[index_i]) + int(
                    student_visible_flat[index_j]
                )
                visible_pair_counts[visible_count] += 1

            group_coverage_values = []
            small_group_count = 0
            small_group_covered = 0
            for group in groups:
                indices = group["indices"]
                covered = sum(
                    int(index) in unique_endpoints
                    for index in indices
                )
                group_coverage_values.append(
                    covered / max(len(indices), 1)
                )
                if len(indices) <= self.small_group_voxel_threshold:
                    small_group_count += 1
                    if covered > 0:
                        small_group_covered += 1

            available_spatial_groups = self._build_spatial_index_groups(
                indices=np.flatnonzero(valid_flat).astype(np.int64),
                spatial_shape=spatial_shape,
            )
            covered_spatial_keys = {
                self._spatial_bin_key(index, spatial_shape)
                for index in unique_endpoints
            }
            pair_denominator = max(len(sample_records), 1)

            statistics.append(
                {
                    "sample_id": sample_ids[batch_index],
                    "valid_voxels": int(
                        valid_flat.sum()
                    ),
                    "consensus_core_voxels": int(
                        core_flat.sum()
                    ),
                    "consensus_boundary_candidates": int(
                        len(consensus_boundary_candidates)
                    ),
                    "intersection_hard_candidates": int(
                        len(intersection_hard_candidates)
                    ),
                    "joint_groups": len(groups),
                    "total_pairs": len(sample_records),
                    "small_group_seed_pairs": small_group_seed_added,
                    "small_group_seed_budget": small_group_seed_budget,
                    "unique_endpoints": len(unique_endpoints),
                    "endpoint_coverage_fraction": (
                        len(unique_endpoints)
                        / max(int(valid_flat.sum()), 1)
                    ),
                    "covered_spatial_bins": len(covered_spatial_keys),
                    "available_spatial_bins": len(available_spatial_groups),
                    "spatial_bin_coverage_fraction": (
                        len(covered_spatial_keys)
                        / max(len(available_spatial_groups), 1)
                    ),
                    "small_joint_groups": small_group_count,
                    "covered_small_joint_groups": small_group_covered,
                    "small_group_coverage_fraction": (
                        small_group_covered
                        / max(small_group_count, 1)
                    ),
                    "minimum_group_endpoint_coverage": (
                        float(min(group_coverage_values))
                        if group_coverage_values
                        else 0.0
                    ),
                    "median_group_endpoint_coverage": (
                        float(np.median(group_coverage_values))
                        if group_coverage_values
                        else 0.0
                    ),
                    "both_visible_pairs": visible_pair_counts[2],
                    "one_visible_pairs": visible_pair_counts[1],
                    "none_visible_pairs": visible_pair_counts[0],
                    "both_visible_pair_fraction": (
                        visible_pair_counts[2] / pair_denominator
                    ),
                    "one_visible_pair_fraction": (
                        visible_pair_counts[1] / pair_denominator
                    ),
                    "none_visible_pair_fraction": (
                        visible_pair_counts[0] / pair_denominator
                    ),
                    "consensus_core_pairs": int(
                        sum(
                            bool(core_flat[record[1]])
                            and bool(core_flat[record[2]])
                            and record[4] == record[5]
                            for record in sample_records
                        )
                    ),
                    **type_counts,
                }
            )

        if records:
            batch_indices = torch.tensor(
                [record[0] for record in records],
                dtype=torch.long,
            )

            index_i = torch.tensor(
                [record[1] for record in records],
                dtype=torch.long,
            )

            index_j = torch.tensor(
                [record[2] for record in records],
                dtype=torch.long,
            )

            pair_types = torch.tensor(
                [record[3] for record in records],
                dtype=torch.long,
            )

            relation_a = torch.tensor(
                [record[4] for record in records],
                dtype=torch.float32,
            )

            relation_b = torch.tensor(
                [record[5] for record in records],
                dtype=torch.float32,
            )
        else:
            batch_indices = torch.empty(
                0,
                dtype=torch.long,
            )
            index_i = torch.empty(
                0,
                dtype=torch.long,
            )
            index_j = torch.empty(
                0,
                dtype=torch.long,
            )
            pair_types = torch.empty(
                0,
                dtype=torch.long,
            )
            relation_a = torch.empty(
                0,
                dtype=torch.float32,
            )
            relation_b = torch.empty(
                0,
                dtype=torch.float32,
            )

        source_target = (
            relation_a + relation_b
        ) / 2.0

        source_confidence = (
            relation_a == relation_b
        ).float()

        if records:
            flattened_core = consensus_core_mask.reshape(
                consensus_core_mask.shape[0],
                -1,
            )
            core_pair_mask = (
                flattened_core[batch_indices, index_i]
                & flattened_core[batch_indices, index_j]
                & (source_confidence > 0.5)
            ).float()
        else:
            core_pair_mask = torch.empty(
                0,
                dtype=torch.float32,
            )

        if records:
            flattened_student_visible = (
                student_foreground_mask.reshape(
                    student_foreground_mask.shape[0],
                    -1,
                ).bool()
            )
            visible_endpoint_count = (
                flattened_student_visible[batch_indices, index_i].long()
                + flattened_student_visible[batch_indices, index_j].long()
            )
            visibility_weight = torch.where(
                visible_endpoint_count == 2,
                torch.ones_like(
                    visible_endpoint_count,
                    dtype=torch.float32,
                ),
                torch.where(
                    visible_endpoint_count == 1,
                    torch.full_like(
                        visible_endpoint_count,
                        CFG.pair_one_visible_weight,
                        dtype=torch.float32,
                    ),
                    torch.full_like(
                        visible_endpoint_count,
                        CFG.pair_none_visible_weight,
                        dtype=torch.float32,
                    ),
                ),
            )
        else:
            visible_endpoint_count = torch.empty(
                0,
                dtype=torch.long,
            )
            visibility_weight = torch.empty(
                0,
                dtype=torch.float32,
            )

        result = SparsePairBatch(
            batch_index=batch_indices,
            index_i=index_i,
            index_j=index_j,
            relation_a=relation_a,
            relation_b=relation_b,
            source_target=source_target,
            source_confidence=source_confidence,
            core_pair_mask=core_pair_mask,
            visibility_weight=visibility_weight,
            visible_endpoint_count=visible_endpoint_count,
            pair_type=pair_types,
            spatial_shape=spatial_shape,
            statistics=statistics,
        )

        result.validate()

        return result


def run_self_test() -> None:
    shape = (12, 12, 12)

    binary = torch.zeros(
        (1,) + shape,
        dtype=torch.bool,
    )

    binary[:, 2:10, 2:10, 2:10] = True

    pseudo_a = torch.zeros(
        (1,) + shape,
        dtype=torch.long,
    )

    pseudo_b = torch.zeros(
        (1,) + shape,
        dtype=torch.long,
    )

    # A 按 D 方向分成两个实例。
    pseudo_a[:, 2:6, 2:10, 2:10] = 1
    pseudo_a[:, 6:10, 2:10, 2:10] = 2

    # B 大体沿 D 方向与 A 保持一致，因此 D=5/6 处形成
    # 共识边界；再在 A 的第一个实例内部切出一条 B 子区域，
    # 形成 A/B 局部关系冲突，模拟交叉歧义位置。
    pseudo_b[:, 2:6, 2:10, 2:10] = 11
    pseudo_b[:, 6:10, 2:10, 2:10] = 27
    pseudo_b[:, 2:6, 2:4, 2:10] = 35

    batch = {
        "sample_id": ["syn_test"],
        "pseudo_a": pseudo_a,
        "pseudo_b": pseudo_b,
        "foreground_mask": binary,
        "student_foreground_mask": binary.clone(),
    }

    sampler = DualSourcePairSampler(
        local_pair_count=64,
        consensus_boundary_pair_count=16,
        intersection_hard_pair_count=16,
        long_same_pair_count=32,
        long_different_pair_count=32,
        conflict_pair_count=32,
        local_radius=2,
        random_seed=2025,
    )

    pairs_1 = sampler(
        batch=batch,
        epoch=5,
    )

    pairs_2 = sampler(
        batch=batch,
        epoch=5,
    )

    # 相同样本、相同 epoch 必须可复现。
    reproducibility_fields = (
        "batch_index",
        "index_i",
        "index_j",
        "relation_a",
        "relation_b",
        "source_target",
        "source_confidence",
        "core_pair_mask",
        "visibility_weight",
        "visible_endpoint_count",
        "pair_type",
    )

    for field_name in reproducibility_fields:
        if not torch.equal(
            getattr(pairs_1, field_name),
            getattr(pairs_2, field_name),
        ):
            raise AssertionError(
                f"点对采样不可复现：{field_name}"
            )

    present_types = set(
        pairs_1.pair_type.tolist()
    )

    required_types = {
        PAIR_LOCAL_SAME,
        PAIR_LOCAL_DIFFERENT,
        PAIR_LONG_SAME,
        PAIR_LONG_DIFFERENT,
        PAIR_CONFLICT,
        PAIR_CONSENSUS_BOUNDARY,
        PAIR_INTERSECTION_HARD,
    }

    missing_types = required_types - present_types

    if missing_types:
        raise AssertionError(
            f"自检缺少点对类型：{missing_types}"
        )

    if int(pairs_1.core_pair_mask.sum().item()) <= 0:
        raise AssertionError("自检没有生成严格共识核心点对")

    if torch.any(
        pairs_1.core_pair_mask
        * (1.0 - pairs_1.source_confidence)
        > 0
    ):
        raise AssertionError("严格共识核心中出现来源冲突点对")

    expected_statistic_keys = {
        "endpoint_coverage_fraction",
        "spatial_bin_coverage_fraction",
        "small_group_coverage_fraction",
        "small_group_seed_pairs",
        "small_group_seed_budget",
        "both_visible_pair_fraction",
        "one_visible_pair_fraction",
        "none_visible_pair_fraction",
    }
    if not expected_statistic_keys.issubset(
        pairs_1.statistics[0]
    ):
        raise AssertionError("点对覆盖率诊断字段不完整")

    # progressive阶段按Student真实可见性生成0/1/2端点权重。
    partially_visible = binary.clone()
    partially_visible[:, 2:6, 2:10, 2:6] = False
    visibility_batch = {
        **batch,
        "student_foreground_mask": partially_visible,
    }
    visibility_pairs = sampler(
        batch=visibility_batch,
        epoch=CFG.online_hard_mining_start_epoch,
    )
    if not torch.any(visibility_pairs.visible_endpoint_count < 2):
        raise AssertionError("未生成Student端点不可见点对")
    if not torch.any(visibility_pairs.visibility_weight < 1.0):
        raise AssertionError("Student不可见点对没有被降低权重")

    # 再次直接从标签验证关系。
    flat_a = pseudo_a.reshape(1, -1)
    flat_b = pseudo_b.reshape(1, -1)

    direct_relation_a = (
        flat_a[
            pairs_1.batch_index,
            pairs_1.index_i,
        ]
        == flat_a[
            pairs_1.batch_index,
            pairs_1.index_j,
        ]
    ).float()

    direct_relation_b = (
        flat_b[
            pairs_1.batch_index,
            pairs_1.index_i,
        ]
        == flat_b[
            pairs_1.batch_index,
            pairs_1.index_j,
        ]
    ).float()

    if not torch.equal(
        direct_relation_a,
        pairs_1.relation_a,
    ):
        raise AssertionError(
            "relation_a 与标签直接比较结果不一致"
        )

    if not torch.equal(
        direct_relation_b,
        pairs_1.relation_b,
    ):
        raise AssertionError(
            "relation_b 与标签直接比较结果不一致"
        )

    # 对 A/B 分别重新编号，关系必须保持不变。
    relabelled_a = torch.zeros_like(pseudo_a)
    relabelled_a[pseudo_a == 1] = 101
    relabelled_a[pseudo_a == 2] = 7

    relabelled_b = torch.zeros_like(pseudo_b)
    relabelled_b[pseudo_b == 11] = 999
    relabelled_b[pseudo_b == 27] = 3

    flat_relabelled_a = relabelled_a.reshape(
        1,
        -1,
    )
    flat_relabelled_b = relabelled_b.reshape(
        1,
        -1,
    )

    relabelled_relation_a = (
        flat_relabelled_a[
            pairs_1.batch_index,
            pairs_1.index_i,
        ]
        == flat_relabelled_a[
            pairs_1.batch_index,
            pairs_1.index_j,
        ]
    ).float()

    relabelled_relation_b = (
        flat_relabelled_b[
            pairs_1.batch_index,
            pairs_1.index_i,
        ]
        == flat_relabelled_b[
            pairs_1.batch_index,
            pairs_1.index_j,
        ]
    ).float()

    if not torch.equal(
        relabelled_relation_a,
        pairs_1.relation_a,
    ):
        raise AssertionError(
            "A 重新编号后关系发生改变"
        )

    if not torch.equal(
        relabelled_relation_b,
        pairs_1.relation_b,
    ):
        raise AssertionError(
            "B 重新编号后关系发生改变"
        )

    # 检查能否正确从网络嵌入中提取点对。
    embedding = torch.randn(
        1,
        CFG.embedding_dim,
        *shape,
    )

    embedding_i, embedding_j = (
        pairs_1.gather_embeddings(embedding)
    )

    if embedding_i.shape != (
        len(pairs_1),
        CFG.embedding_dim,
    ):
        raise AssertionError(
            "embedding_i 形状错误"
        )

    if embedding_j.shape != (
        len(pairs_1),
        CFG.embedding_dim,
    ):
        raise AssertionError(
            "embedding_j 形状错误"
        )

    conflict_mask = (
        pairs_1.pair_type
        == PAIR_CONFLICT
    )

    if not torch.all(
        pairs_1.source_target[
            conflict_mask
        ] == 0.5
    ):
        raise AssertionError(
            "冲突点对的 source_target 应为 0.5"
        )

    if not torch.all(
        pairs_1.source_confidence[
            conflict_mask
        ] == 0.0
    ):
        raise AssertionError(
            "冲突点对的 source_confidence 应为 0"
        )

    boundary_mask = (
        pairs_1.pair_type
        == PAIR_CONSENSUS_BOUNDARY
    )
    intersection_mask = (
        pairs_1.pair_type
        == PAIR_INTERSECTION_HARD
    )

    if not torch.all(
        pairs_1.source_target[boundary_mask] == 0.0
    ):
        raise AssertionError("共识边界点对应为双源异实例")

    if not torch.all(
        pairs_1.source_target[intersection_mask] == 0.5
    ):
        raise AssertionError("交叉困难点对应为双源关系冲突")

    consensus_voxels, intersection_voxels = (
        build_dual_source_hard_masks(
            pseudo_a=pseudo_a[0],
            pseudo_b=pseudo_b[0],
            foreground_mask=binary[0],
        )
    )

    if not torch.any(consensus_voxels):
        raise AssertionError("没有检测到共识边界体素")

    if not torch.any(intersection_voxels):
        raise AssertionError("没有检测到交叉困难体素")

    # A覆盖16点而B只覆盖其中8点，真实IoU为0.5。阈值0.75时
    # 必须拒绝，防止只在A/B共同非零区域统计而把IoU虚高为1。
    missing_a = torch.ones((2, 2, 4), dtype=torch.long)
    missing_b = torch.zeros_like(missing_a)
    missing_b[:, :, :2] = 9
    missing_foreground = torch.ones_like(
        missing_a,
        dtype=torch.bool,
    )
    missing_core = build_strict_consensus_core_mask(
        pseudo_a=missing_a,
        pseudo_b=missing_b,
        foreground_mask=missing_foreground,
        minimum_iou=0.75,
    )
    if torch.any(missing_core):
        raise AssertionError("单源漏标区域导致核心IoU被虚高")

    print("DualSourcePairSampler self-test passed.")
    print("total pairs:", len(pairs_1))
    print("statistics :", pairs_1.statistics[0])
    print(
        "consensus pairs:",
        int(pairs_1.source_confidence.sum()),
    )
    print(
        "conflict pairs :",
        int(conflict_mask.sum()),
    )
    print(
        "boundary/intersection pairs:",
        int(boundary_mask.sum()),
        "/",
        int(intersection_mask.sum()),
    )
    print(
        "unique targets :",
        sorted(
            set(pairs_1.source_target.tolist())
        ),
    )
    print(
        "embedding pair shape:",
        tuple(embedding_i.shape),
    )
    print(
        "permutation-invariant:",
        True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="双源关系点对采样器自检"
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

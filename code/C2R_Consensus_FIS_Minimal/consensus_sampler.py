from __future__ import annotations

import random
import sys
from collections import OrderedDict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from consensus_base import BASE_C2R_DIR
from consensus_config import CFG, ConsensusConfig
from consensus_pair_batch import (
    LOCAL_DIFFERENT_CROSSING,
    LOCAL_DIFFERENT_ORDINARY,
    ConsensusPairBatch,
)
from c2r_graph_cache import GraphTopologyStore
from c2r_pair_sampler import C2RFastPairSampler
from c2r_reuse import DualSourcePairSampler
from dsr_pair_sampler import PAIR_LOCAL_DIFFERENT, PAIR_LOCAL_SAME


class ConsensusPairSampler(C2RFastPairSampler):
    """Strict-consensus sampler with a late continuity/crossing curriculum.

    Every epoch uses the same mixed relation budget. The epoch only changes
    the deterministic random draw, not the relation-category proportions.
    Endpoint reuse for ordinary pairs is capped; crossing negatives are exempt
    so their scarce, high-value strict-consensus candidates are not discarded.
    The crossing-priority ablation keeps the same candidate labels and loss
    paths, but samples both cannot-link pools through one random candidate pool.

    相对上一版的四处改动（见 C2R_Consensus_FIS_优化说明.md）：
    * 交叉 cannot-link 与普通局部 cannot-link 分开标记，供五类软目标使用；
    * 新增狭窄连接（连通瓶颈）同实例点对池；
    * 困难局部负点对恢复端点复用上限，提高空间覆盖；
    * 输出 ConsensusPairBatch 以携带上述子类型标记。
    """

    def __init__(
        self,
        config: ConsensusConfig = CFG,
        topology_store: GraphTopologyStore | None = None,
    ) -> None:
        super().__init__(config=config, topology_store=topology_store)
        self.config = config
        self._local_different_kinds: List[int] = []
        self._active_local_different_kind: int = LOCAL_DIFFERENT_ORDINARY
        self._negative_cap_rejections: Dict[int, int] = {}
        self._bottleneck_cache: OrderedDict[str, np.ndarray] = OrderedDict()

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
        canonical = self._canonical_pair(index_i, index_j)
        if canonical is None:
            return False
        index_i, index_j = canonical
        # 无论是否筛选核心，都禁止缺失标签或A/B冲突关系进入监督。
        if (
            min(label_a_flat[index_i], label_a_flat[index_j],
                label_b_flat[index_i], label_b_flat[index_j]) <= 0
            or (label_a_flat[index_i] == label_a_flat[index_j])
            != (label_b_flat[index_i] == label_b_flat[index_j])
        ):
            return False
        if self.config.seed_core_only and batch_index < len(self._active_core_masks):
            core = self._active_core_masks[batch_index]
            if not bool(core[index_i] and core[index_j]):
                self._active_rejections[batch_index]["noncore"] += 1
                return False

        is_local_different = pair_type == PAIR_LOCAL_DIFFERENT
        cap = self.config.local_different_endpoint_reuse_cap
        if (
            is_local_different
            and self._active_local_different_kind == LOCAL_DIFFERENT_ORDINARY
            and cap is not None
            and batch_index < len(self._active_endpoint_counts)
        ):
            counts = self._active_endpoint_counts[batch_index]
            if counts.get(index_i, 0) >= cap or counts.get(index_j, 0) >= cap:
                self._negative_cap_rejections[batch_index] = (
                    self._negative_cap_rejections.get(batch_index, 0) + 1
                )
                return False

        # Deliberately bypass C2RFastPairSampler._append_pair: that method
        # enforces maximum_pairs_per_endpoint=8. We retain counts only for logs.
        appended = DualSourcePairSampler._append_pair(
            self,
            records,
            used_pairs,
            batch_index,
            index_i,
            index_j,
            pair_type,
            label_a_flat,
            label_b_flat,
        )
        if appended:
            if batch_index < len(self._active_endpoint_counts):
                counts = self._active_endpoint_counts[batch_index]
                counts[index_i] = counts.get(index_i, 0) + 1
                counts[index_j] = counts.get(index_j, 0) + 1
            self._local_different_kinds.append(
                self._active_local_different_kind if is_local_different
                else LOCAL_DIFFERENT_ORDINARY
            )
        return appended

    @staticmethod
    def _crossing_cannot_masks(topology: Any) -> Tuple[np.ndarray, np.ndarray]:
        """严格交叉节点及其六邻接一圈内的A/B共同cannot-link边。"""
        cannot = np.asarray(topology.cannot_link, dtype=bool)
        if not np.any(cannot):
            return cannot.copy(), cannot.copy()
        depth, height, width = topology.spatial_shape
        strides = np.asarray((height * width, width, 1), dtype=np.int64)
        edge_linear_i = topology.linear_indices[topology.edge_i]
        edge_linear_j = topology.linear_indices[topology.edge_j]
        differences = np.abs(edge_linear_j - edge_linear_i)
        axes = np.full(differences.size, -1, dtype=np.int8)
        for axis, stride in enumerate(strides):
            axes[differences == stride] = axis
        direction_bits = np.zeros(topology.linear_indices.size, dtype=np.uint8)
        for axis in range(3):
            mask = cannot & (axes == axis)
            if np.any(mask):
                bit = np.uint8(1 << axis)
                np.bitwise_or.at(direction_bits, topology.edge_i[mask], bit)
                np.bitwise_or.at(direction_bits, topology.edge_j[mask], bit)
        bit_counts = np.asarray((0, 1, 1, 2, 1, 2, 2, 3), dtype=np.uint8)
        crossing_nodes = bit_counts[direction_bits] >= 2
        # 交叉线本身很薄；向完整前景图扩一圈只扩大候选覆盖，最终边仍必须
        # 满足cannot，因此不会把纯几何邻近误写成负监督。
        six_adjacent = axes >= 0
        halo_edges = six_adjacent & (
            crossing_nodes[topology.edge_i] | crossing_nodes[topology.edge_j]
        )
        crossing_halo_nodes = crossing_nodes.copy()
        crossing_halo_nodes[topology.edge_i[halo_edges]] = True
        crossing_halo_nodes[topology.edge_j[halo_edges]] = True
        crossing = cannot & (
            crossing_halo_nodes[topology.edge_i]
            | crossing_halo_nodes[topology.edge_j]
        )
        return crossing, cannot & (~crossing)

    @classmethod
    def _six_adjacent_must_mask(cls, topology: Any) -> np.ndarray:
        """静态图使用半径2邻域，must-link边包含大量斜向边。

        瓶颈判定只认真正的六邻接边：两端曼哈顿距离为1。用线性索引差判断
        会在行末/行首之间产生跨行误判，因此这里直接用坐标。
        """
        coordinates = np.column_stack(
            np.unravel_index(topology.linear_indices, topology.spatial_shape)
        ).astype(np.int32, copy=False)
        distance = np.abs(
            coordinates[topology.edge_i] - coordinates[topology.edge_j]
        ).sum(axis=1)
        return (distance == 1) & topology.must_link

    def _bottleneck_same_mask(self, topology: Any, sample_id: str) -> np.ndarray:
        """六邻接同实例局部度不超过阈值的must-link边，即单个体素宽的颈部。

        一个断层只要在狭窄连接位置断掉几条关键边就会被切成两段，而这类
        边在整体平均BCE里权重极低。面内部的体素通常有4个同实例六邻接
        邻居，只有1或2个邻居的位置才是真正的瓶颈。实测20个训练体：
        度<=1的边中位数仅652条，度<=2的边最少也有1704条，因此默认阈值取2。
        """
        cached = self._bottleneck_cache.get(sample_id)
        if cached is not None:
            self._bottleneck_cache.move_to_end(sample_id)
            return cached
        mask6 = self._six_adjacent_must_mask(topology)
        degree = np.zeros(topology.linear_indices.size, dtype=np.int32)
        np.add.at(degree, topology.edge_i[mask6], 1)
        np.add.at(degree, topology.edge_j[mask6], 1)
        endpoints_minimum = np.minimum(
            degree[topology.edge_i], degree[topology.edge_j]
        )
        mask = mask6 & (
            endpoints_minimum <= int(self.config.bottleneck_max_instance_degree)
        )
        self._bottleneck_cache[sample_id] = mask
        limit = max(int(self.config.long_same_candidate_cache_size), 1)
        while len(self._bottleneck_cache) > limit:
            self._bottleneck_cache.popitem(last=False)
        return mask

    @classmethod
    def _transformed_negative_pool(
        cls,
        topology: Any,
        crossing_mask: np.ndarray,
        ordinary_mask: np.ndarray,
        transform: Any,
        requested_count: int,
        used_count: int,
        rng: random.Random,
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """从两类cannot-link的合并池随机抽样，并保留每条边的子类型。"""
        crossing_mask = np.asarray(crossing_mask, dtype=bool)
        ordinary_mask = np.asarray(ordinary_mask, dtype=bool)
        combined_mask = crossing_mask | ordinary_mask
        selected = np.flatnonzero(combined_mask)
        crossing_size = int(np.count_nonzero(crossing_mask))
        ordinary_size = int(np.count_nonzero(ordinary_mask))
        if selected.size == 0 or requested_count <= 0:
            return (
                np.empty((0, 2), dtype=np.int64),
                np.empty(0, dtype=np.int64),
                crossing_size,
                ordinary_size,
            )
        order = cls._candidate_order(
            int(selected.size), requested_count, used_count, rng
        )
        selected = selected[order]
        endpoint_nodes = np.concatenate(
            (topology.edge_i[selected], topology.edge_j[selected])
        )
        endpoint_linear = topology.linear_indices[endpoint_nodes]
        transformed, _ = cls._transform_linear_indices(
            endpoint_linear, topology.spatial_shape, transform
        )
        number = selected.size
        pairs = np.column_stack((transformed[:number], transformed[number:]))
        pairs.sort(axis=1)
        kinds = np.where(
            crossing_mask[selected],
            LOCAL_DIFFERENT_CROSSING,
            LOCAL_DIFFERENT_ORDINARY,
        ).astype(np.int64, copy=False)
        return pairs.astype(np.int64, copy=False), kinds, crossing_size, ordinary_size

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
        if requested_count <= 0:
            return
        topology = self.topology_store.load_cached(
            self._active_sample_ids[batch_index]
        )
        if topology is None:
            if self.config.topology_cache_strict:
                raise RuntimeError(
                    f"拓扑缓存缺失：{self._active_sample_ids[batch_index]!r}；"
                    "请先在原C2R项目运行 c2r_graph_cache.py build"
                )
            self._active_local_different_kind = LOCAL_DIFFERENT_ORDINARY
            super()._sample_local_pairs(
                records, used_pairs, batch_index, valid_flat,
                label_a_flat, label_b_flat, spatial_shape, groups,
                rng, requested_count,
            )
            return

        transform = self._active_transforms[batch_index]
        crossing_mask, ordinary_cannot_mask = self._crossing_cannot_masks(topology)

        target_negative = min(
            requested_count,
            self.config.fixed_local_different_pair_count,
        )
        crossing_target = target_negative // 2
        ordinary_target = target_negative - crossing_target
        if self.config.prioritize_crossing_negative_pairs:
            crossing_pool, crossing_pool_size = self._transformed_pool(
                topology, crossing_mask, transform,
                crossing_target, len(used_pairs), rng,
            )
            ordinary_negative_pool, ordinary_negative_pool_size = self._transformed_pool(
                topology, ordinary_cannot_mask, transform,
                target_negative, len(used_pairs), rng,
            )
            mixed_negative_pool = None
            mixed_negative_kinds = None
        else:
            (
                mixed_negative_pool,
                mixed_negative_kinds,
                crossing_pool_size,
                ordinary_negative_pool_size,
            ) = self._transformed_negative_pool(
                topology, crossing_mask, ordinary_cannot_mask, transform,
                target_negative, len(used_pairs), rng,
            )
            crossing_pool = np.empty((0, 2), dtype=np.int64)
            ordinary_negative_pool = np.empty((0, 2), dtype=np.int64)
        bottleneck_mask = self._bottleneck_same_mask(
            topology, self._active_sample_ids[batch_index]
        )
        bottleneck_pool, bottleneck_pool_size = self._transformed_pool(
            topology, bottleneck_mask, transform,
            self.config.fixed_bottleneck_same_pair_count, len(used_pairs), rng,
        )
        same_pool, same_pool_size = self._transformed_pool(
            topology, topology.must_link, transform,
            requested_count, len(used_pairs), rng,
        )

        source_boundary_nodes = np.zeros(topology.linear_indices.size, dtype=bool)
        cannot_edges = np.flatnonzero(topology.cannot_link)
        source_boundary_nodes[topology.edge_i[cannot_edges]] = True
        source_boundary_nodes[topology.edge_j[cannot_edges]] = True
        boundary_same_mask = topology.must_link & (
            source_boundary_nodes[topology.edge_i]
            | source_boundary_nodes[topology.edge_j]
        )
        boundary_same_pool, boundary_same_pool_size = self._transformed_pool(
            topology, boundary_same_mask, transform,
            self._active_boundary_adjacent_same_pair_count,
            len(used_pairs), rng,
        )

        if self.config.prioritize_crossing_negative_pairs:
            # 原始基准：交叉负对先占一半局部负对配额，缺口回填普通负对。
            self._active_local_different_kind = LOCAL_DIFFERENT_CROSSING
            crossing_added = self._append_from_pool(
                crossing_pool, crossing_target, PAIR_LOCAL_DIFFERENT,
                records, used_pairs, batch_index, label_a_flat, label_b_flat,
            )
            ordinary_target += crossing_target - crossing_added
            self._active_local_different_kind = LOCAL_DIFFERENT_ORDINARY
            ordinary_negative_added = self._append_from_pool(
                ordinary_negative_pool, ordinary_target, PAIR_LOCAL_DIFFERENT,
                records, used_pairs, batch_index, label_a_flat, label_b_flat,
            )
        else:
            # 消融：两类严格cannot-link合并后随机抽取，不给crossing专门配额。
            crossing_added = 0
            ordinary_negative_added = 0
            for (index_i, index_j), kind in zip(
                mixed_negative_pool, mixed_negative_kinds
            ):
                self._active_local_different_kind = int(kind)
                if self._append_pair(
                    records, used_pairs, batch_index,
                    int(index_i), int(index_j), PAIR_LOCAL_DIFFERENT,
                    label_a_flat, label_b_flat,
                ):
                    if int(kind) == LOCAL_DIFFERENT_CROSSING:
                        crossing_added += 1
                    else:
                        ordinary_negative_added += 1
                    if crossing_added + ordinary_negative_added >= target_negative:
                        break

        remaining = requested_count - crossing_added - ordinary_negative_added
        # 3) 连通瓶颈同实例点对：实测局部严格核心同实例正确率99.74%，
        #    这类点对最能保护"同一断层是否还存在一条连续正边路径"。
        bottleneck_target = min(
            self.config.fixed_bottleneck_same_pair_count,
            max(remaining, 0),
        )
        bottleneck_added = self._append_from_pool(
            bottleneck_pool, bottleneck_target, PAIR_LOCAL_SAME,
            records, used_pairs, batch_index, label_a_flat, label_b_flat,
        )
        remaining -= bottleneck_added
        # 4) 共识边界邻域同实例点对。
        boundary_same_target = min(
            self._active_boundary_adjacent_same_pair_count,
            max(remaining, 0),
        )
        boundary_same_added = self._append_from_pool(
            boundary_same_pool, boundary_same_target, PAIR_LOCAL_SAME,
            records, used_pairs, batch_index, label_a_flat, label_b_flat,
        )
        remaining -= boundary_same_added
        # 5) 剩余预算全部回填普通同实例点对。
        same_added = 0
        if remaining > 0:
            same_added = self._append_from_pool(
                same_pool, remaining, PAIR_LOCAL_SAME,
                records, used_pairs, batch_index, label_a_flat, label_b_flat,
            )
        self.pool_hits += 1
        self._last_local_statistics[batch_index] = {
            "static_local_pool_same": int(same_pool_size),
            "bottleneck_same_pool": int(bottleneck_pool_size),
            "bottleneck_same_pairs_added": int(bottleneck_added),
            "boundary_adjacent_same_pool": int(boundary_same_pool_size),
            "boundary_adjacent_same_pairs_added": int(boundary_same_added),
            "local_same_pairs_added": int(
                bottleneck_added + boundary_same_added + same_added
            ),
            "local_different_pairs_added": int(
                crossing_added + ordinary_negative_added
            ),
            "crossing_negative_candidates": int(crossing_pool_size),
            "crossing_negative_pairs_added": int(crossing_added),
            "ordinary_negative_candidates": int(ordinary_negative_pool_size),
            "ordinary_negative_pairs_added": int(ordinary_negative_added),
        }

    def __call__(self, batch: Dict[str, Any], epoch: int) -> ConsensusPairBatch:
        # records保持追加顺序，且每个成功追加的点对都会经过_append_pair，
        # 因此这里逐个记录的子类型标记与最终张量严格一一对应。
        self._local_different_kinds = []
        self._active_local_different_kind = LOCAL_DIFFERENT_ORDINARY
        self._negative_cap_rejections = {}
        result = super().__call__(batch, epoch)
        if not bool((result.relation_a == result.relation_b).all()):
            raise RuntimeError("点对监督禁止A/B冲突关系")
        if self.config.seed_core_only and not bool(result.core_pair_mask.all()):
            raise RuntimeError("最简基线禁止非共识核心点对进入Seed监督")
        kinds = self._local_different_kinds
        if len(kinds) != len(result):
            raise RuntimeError(
                f"局部负对子类型标记数量({len(kinds)})与点对数({len(result)})不一致"
            )
        kind_tensor = (
            torch.tensor(kinds, dtype=torch.long)
            if kinds else torch.empty(0, dtype=torch.long)
        )
        consensus_batch = ConsensusPairBatch(
            batch_index=result.batch_index,
            index_i=result.index_i,
            index_j=result.index_j,
            relation_a=result.relation_a,
            relation_b=result.relation_b,
            source_target=result.source_target,
            source_confidence=result.source_confidence,
            core_pair_mask=result.core_pair_mask,
            visibility_weight=result.visibility_weight,
            visible_endpoint_count=result.visible_endpoint_count,
            pair_type=result.pair_type,
            spatial_shape=result.spatial_shape,
            statistics=result.statistics,
            local_different_kind=kind_tensor,
        )
        for index, statistics in enumerate(consensus_batch.statistics):
            statistics["noncore_sampling_probability"] = (
                0.0 if self.config.seed_core_only else 1.0
            )
            statistics["negative_endpoint_cap_rejections"] = int(
                self._negative_cap_rejections.get(index, 0)
            )
            statistics["local_crossing_different_pairs"] = int(
                kind_tensor[consensus_batch.pair_type == PAIR_LOCAL_DIFFERENT]
                .eq(LOCAL_DIFFERENT_CROSSING).sum()
            ) if kind_tensor.numel() else 0
        return consensus_batch


def run_self_test() -> None:
    config = CFG.with_updates(
        volume_shape=(12, 12, 12),
        maximum_graph_nodes=12 ** 3,
        use_graph_topology_cache=False,
        topology_cache_strict=False,
    )
    sampler = ConsensusPairSampler(config)
    assert sampler.config.maximum_pairs_per_endpoint is None
    assert sampler.config.local_different_endpoint_reuse_cap == 6
    assert sampler.config.seed_pair_components(30) == (5120, 6144, 1024)
    assert sampler.config.seed_pair_components(40) == (5120, 6144, 1024)

    # 已满复用计数下，交叉负对仍应被保留，而普通负对仍应被上限拒绝。
    probe = ConsensusPairSampler(config)
    probe._active_core_masks = [np.ones(4, dtype=bool)]
    cap = config.local_different_endpoint_reuse_cap
    probe._active_endpoint_counts = [{index: cap for index in range(4)}]
    probe._active_rejections = [{"noncore": 0}]
    probe._negative_cap_rejections = {}
    label_a = np.asarray([1, 2, 3, 4], dtype=np.int64)
    label_b = np.asarray([11, 12, 13, 14], dtype=np.int64)
    records: List[Tuple[int, int, int, int, int, int]] = []
    used_pairs: set = set()
    probe._active_local_different_kind = LOCAL_DIFFERENT_CROSSING
    assert probe._append_pair(
        records, used_pairs, 0, 0, 1, PAIR_LOCAL_DIFFERENT,
        label_a, label_b,
    )
    probe._active_local_different_kind = LOCAL_DIFFERENT_ORDINARY
    assert not probe._append_pair(
        records, used_pairs, 0, 2, 3, PAIR_LOCAL_DIFFERENT,
        label_a, label_b,
    )

    from c2r_graph import build_sparse_graph_topology
    import torch as torch_module

    # 采样验证用的形状：块1与块2直接相邻形成真实界面（提供cannot-link），
    # 块1侧面还挂着一条单个体素宽的颈部（提供连通瓶颈must-link）。
    shape = (12, 12, 12)
    foreground = torch_module.zeros(shape, dtype=torch.bool)
    foreground[1:6, 2:10, 2:10] = True
    foreground[6:12, 2:10, 2:10] = True
    foreground[3, 6, 10:12] = True
    pseudo_a = torch_module.zeros(shape, dtype=torch.long)
    pseudo_b = torch_module.zeros(shape, dtype=torch.long)
    pseudo_a[1:6, 2:10, 2:10] = 1
    pseudo_a[3, 6, 10:12] = 1
    pseudo_a[6:12, 2:10, 2:10] = 2
    pseudo_b[1:6, 2:10, 2:10] = 11
    pseudo_b[3, 6, 10:12] = 11
    pseudo_b[6:12, 2:10, 2:10] = 12
    core = foreground.clone()
    topology = build_sparse_graph_topology(
        foreground, pseudo_a, pseudo_b, core, config
    )
    bottleneck = sampler._bottleneck_same_mask(topology, "syn_test")
    assert bottleneck.shape == topology.must_link.shape
    assert bool(np.all(bottleneck[~topology.must_link] == False))
    # 颈部体素(3,6,10)-(3,6,11)及颈部与块体的衔接边必须被识别为瓶颈；
    # 该几何恰好产生2条六邻接瓶颈边：min度分别为1和2。
    assert int(bottleneck.sum()) >= 2, int(bottleneck.sum())
    # 瓶颈边必须是真六邻接边，不能把半径2的斜向边算进来。
    assert bool(np.all(
        bottleneck[~sampler._six_adjacent_must_mask(topology)] == False
    ))
    crossing, ordinary = ConsensusPairSampler._crossing_cannot_masks(topology)
    assert bool(np.all((crossing | ordinary) == topology.cannot_link))
    assert bool(np.all((crossing & ordinary) == False))
    assert int(topology.cannot_link.sum()) > 0

    # 交叉节点的一圈扩展只能重新分类cannot-link，不能制造新负关系。
    from types import SimpleNamespace
    halo_shape = (5, 5, 5)
    halo_linear = np.asarray([62, 63, 67, 64], dtype=np.uint32)
    halo_topology = SimpleNamespace(
        spatial_shape=halo_shape,
        linear_indices=halo_linear,
        edge_i=np.asarray([0, 0, 1], dtype=np.int32),
        edge_j=np.asarray([1, 2, 3], dtype=np.int32),
        cannot_link=np.ones(3, dtype=bool),
    )
    halo_crossing, halo_ordinary = sampler._crossing_cannot_masks(halo_topology)
    assert halo_crossing.tolist() == [True, True, True]
    assert not bool(halo_ordinary.any())

    store = GraphTopologyStore(config)
    store._last_sample_id = "syn_test"
    store._last_topology = topology
    cached = ConsensusPairSampler(config, store)
    batch = {
        "sample_id": ["syn_test"],
        "pseudo_a": pseudo_a.unsqueeze(0),
        "pseudo_b": pseudo_b.unsqueeze(0),
        "foreground_mask": foreground.unsqueeze(0),
        "consensus_core_mask": core.unsqueeze(0),
    }
    late = cached(batch, epoch=40)
    late.validate()
    assert isinstance(late, ConsensusPairBatch)
    assert late.local_different_kind.numel() == len(late)
    assert cached.pool_hits == 1 and cached.pool_misses == 0
    # 子类型标记必须随to()一起搬运。
    moved = late.to(torch_module.device("cpu"))
    assert isinstance(moved, ConsensusPairBatch)
    moved.validate()
    statistics = late.statistics[0]
    assert "bottleneck_same_pairs_added" in statistics
    assert "negative_endpoint_cap_rejections" in statistics
    assert statistics["local_different_pairs_added"] == (
        statistics["crossing_negative_pairs_added"]
        + statistics["ordinary_negative_pairs_added"]
    )
    # 普通困难负对端点复用受限；交叉负对为补足覆盖而明确豁免。
    cap = config.local_different_endpoint_reuse_cap
    negative_positions = torch_module.nonzero(
        (late.pair_type == PAIR_LOCAL_DIFFERENT)
        & (late.local_different_kind == LOCAL_DIFFERENT_ORDINARY),
        as_tuple=False,
    ).flatten().tolist()
    reuse: Dict[int, int] = {}
    for position in negative_positions:
        for endpoint in (
            int(late.index_i[position]), int(late.index_j[position])
        ):
            reuse[endpoint] = reuse.get(endpoint, 0) + 1
    assert max(reuse.values(), default=0) <= cap
    # 核心为空但仍有一致关系：验证缓存路径允许核心外监督、排除真实冲突，
    # 并确保loss不再偷偷以core_pair_mask过滤这些点对。
    conflict_b = pseudo_b.clone()
    conflict_b[1:6, 2:6, 2:10] = 13
    empty_core = torch.zeros_like(core)
    expanded_config = config.with_updates(seed_core_only=False)
    expanded_store = GraphTopologyStore(expanded_config)
    expanded_store._last_sample_id = "syn_outside_core"
    expanded_store._last_topology = build_sparse_graph_topology(
        foreground, pseudo_a, conflict_b, empty_core, expanded_config
    )
    assert expanded_store._last_topology.conflict.any()
    outside_batch = dict(batch, sample_id=["syn_outside_core"],
                         pseudo_b=conflict_b.unsqueeze(0),
                         consensus_core_mask=empty_core.unsqueeze(0))
    restricted = ConsensusPairSampler(config, expanded_store)(outside_batch, epoch=1)
    assert len(restricted) == 0
    expanded = ConsensusPairSampler(expanded_config, expanded_store)(outside_batch, epoch=1)
    expanded.validate()
    assert len(expanded) > 0 and not expanded.core_pair_mask.any()
    assert torch.equal(expanded.relation_a, expanded.relation_b)
    assert expanded.statistics[0]["sampled_noncore_pairs"] == len(expanded)
    assert (expanded.source_target == 0).any() and (expanded.source_target == 1).any()
    from consensus_losses import ConsensusLossComputer
    expanded_loss = ConsensusLossComputer(expanded_config)
    # 继承的额外共识边界类型(5)不属于Minimal五类损失；保持基准处理不变。
    from dsr_pair_sampler import PAIR_LONG_SAME, PAIR_LONG_DIFFERENT
    five_class = (
        (expanded.pair_type == PAIR_LOCAL_SAME)
        | (expanded.pair_type == PAIR_LOCAL_DIFFERENT)
        | (expanded.pair_type == PAIR_LONG_SAME)
        | (expanded.pair_type == PAIR_LONG_DIFFERENT)
    )
    assert sum(int(mask.sum()) for mask in expanded_loss._seed_class_masks(expanded).values()) == int(five_class.sum())
    logits = torch.zeros(len(expanded), requires_grad=True)
    cosine = torch.zeros(len(expanded), requires_grad=True)
    seed_loss, _, _, _ = expanded_loss._consensus_seed_loss(1, logits, cosine, expanded)
    seed_loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert expanded_config.boundary_core_only == config.boundary_core_only
    assert expanded_config.as_serializable_dict()["training_mode"] == "ab_agreement_pairs"
    print("Core-filter ablation: noncore pairs =", len(expanded), "; conflict excluded; Seed gradient verified.")
    print("Consensus sampler self-test passed.")
    print("endpoint reuse cap for hard negatives:", cap)
    print("local pairs:", statistics["local_same_pairs_added"], "same /",
          statistics["local_different_pairs_added"], "different")
    print("bottleneck same pairs:", statistics["bottleneck_same_pairs_added"])
    print("crossing / ordinary negatives:",
          statistics["crossing_negative_pairs_added"], "/",
          statistics["ordinary_negative_pairs_added"])


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        raise SystemExit("用法：python consensus_sampler.py self-test")

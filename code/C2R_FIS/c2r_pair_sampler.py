from __future__ import annotations

import hashlib
import random
import sys
from collections import OrderedDict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from c2r_config import CFG, C2RConfig
from c2r_graph import SparseGraphTopology
from c2r_graph_cache import GraphTopologyStore
from c2r_reuse import (
    DualSourcePairSampler,
    SpatialTransform3D,
    build_strict_consensus_core_mask,
)
from dsr_pair_sampler import (
    PAIR_CONSENSUS_BOUNDARY,
    PAIR_LOCAL_DIFFERENT,
    PAIR_LOCAL_SAME,
    PAIR_LONG_SAME,
)


class C2RFastPairSampler(DualSourcePairSampler):
    """
    C2R专用点对采样器。

    普通局部共识点对直接从静态稀疏图拓扑的must/cannot-link候选池中
    无放回抽取，避免旧采样器逐点随机试探。困难、长程和小实例点对仍
    复用已经验证过的DSR逻辑。
    """

    def __init__(
        self,
        config: C2RConfig = CFG,
        topology_store: GraphTopologyStore | None = None,
    ):
        super().__init__(
            local_pair_count=config.local_pair_count,
            consensus_boundary_pair_count=config.consensus_boundary_pair_count,
            intersection_hard_pair_count=0,
            long_same_pair_count=config.long_same_pair_count,
            long_different_pair_count=config.long_different_pair_count,
            conflict_pair_count=0,
            local_radius=config.local_radius,
            spatial_bin_size=config.pair_spatial_bin_size,
            uniform_anchor_fraction=config.pair_uniform_anchor_fraction,
            instance_anchor_fraction=config.pair_instance_anchor_fraction,
            spatial_anchor_fraction=config.pair_spatial_anchor_fraction,
            small_group_voxel_threshold=config.small_joint_group_voxel_threshold,
            small_group_min_local_same_pairs=config.small_group_min_local_same_pairs,
            small_group_seed_budget_fraction=config.small_group_seed_budget_fraction,
            random_seed=config.random_seed,
        )
        self.config = config
        self.topology_store = topology_store or GraphTopologyStore(config)
        self.pool_hits = 0
        self.pool_misses = 0
        self._active_sample_ids: List[str] = []
        self._active_transforms: List[SpatialTransform3D] = []
        self._active_core_masks: List[np.ndarray] = []
        self._active_endpoint_counts: List[Dict[int, int]] = []
        self._active_rejections: List[Dict[str, int]] = []
        self._active_epoch = 0
        self._active_boundary_adjacent_same_pair_count = (
            config.boundary_adjacent_same_pair_count
        )
        self._last_local_statistics: Dict[int, Dict[str, int]] = {}
        self._last_boundary_statistics: Dict[int, Dict[str, int]] = {}
        self._long_same_candidate_cache: OrderedDict[
            Tuple[Any, ...], Dict[str, np.ndarray]
        ] = OrderedDict()

    @staticmethod
    def _normalise_transform(batch: Dict[str, Any], batch_index: int) -> SpatialTransform3D:
        permutation = batch.get("spatial_permutation")
        flips = batch.get("spatial_flips")
        if permutation is None or flips is None:
            return SpatialTransform3D((0, 1, 2), (False, False, False))
        return SpatialTransform3D(
            permutation=tuple(int(value) for value in permutation[batch_index].tolist()),
            flips=tuple(bool(value) for value in flips[batch_index].tolist()),
        )

    @staticmethod
    def _transform_linear_indices(
        linear_indices: np.ndarray,
        input_shape: Sequence[int],
        transform: SpatialTransform3D,
    ) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        input_shape = tuple(int(value) for value in input_shape)
        output_shape = tuple(input_shape[axis] for axis in transform.permutation)
        if linear_indices.size == 0:
            return np.empty(0, dtype=np.int64), output_shape
        coordinates = np.column_stack(
            np.unravel_index(np.asarray(linear_indices, dtype=np.int64), input_shape)
        ).astype(np.int64, copy=False)
        output_coordinates = coordinates[:, transform.permutation].copy()
        for axis, should_flip in enumerate(transform.flips):
            if should_flip:
                output_coordinates[:, axis] = (
                    output_shape[axis] - 1 - output_coordinates[:, axis]
                )
        transformed = np.ravel_multi_index(
            tuple(output_coordinates[:, axis] for axis in range(3)), output_shape
        )
        return transformed.astype(np.int64, copy=False), output_shape

    @classmethod
    def _transformed_pool(
        cls,
        topology: SparseGraphTopology,
        edge_mask: np.ndarray,
        transform: SpatialTransform3D,
        requested_count: int,
        used_count: int,
        rng: random.Random,
    ) -> Tuple[np.ndarray, int]:
        selected = np.flatnonzero(edge_mask)
        if selected.size == 0:
            return np.empty((0, 2), dtype=np.int64), 0
        total_available = int(selected.size)
        order = cls._candidate_order(
            total_available, requested_count, used_count, rng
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
        return pairs.astype(np.int64, copy=False), total_available

    @staticmethod
    def _candidate_order(
        number_of_candidates: int,
        requested_count: int,
        used_count: int,
        rng: random.Random,
    ) -> np.ndarray:
        if number_of_candidates <= 0 or requested_count <= 0:
            return np.empty(0, dtype=np.int64)
        # 多抽取少量候选以吸收困难点和小实例点对已经占用造成的重复。
        draw_count = min(
            number_of_candidates,
            max(requested_count * 3, requested_count + used_count + 64),
        )
        generator = np.random.default_rng(rng.getrandbits(64))
        return generator.choice(
            number_of_candidates, size=draw_count, replace=False, shuffle=True
        ).astype(np.int64, copy=False)

    @staticmethod
    def _stable_pair_draw(
        epoch: int,
        batch_index: int,
        index_i: int,
        index_j: int,
    ) -> float:
        value = (
            index_i * 0x9E3779B1
            + index_j * 0x85EBCA77
            + epoch * 0xC2B2AE3D
            + batch_index * 0x27D4EB2F
        ) & 0xFFFFFFFF
        return value / float(2**32)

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
        if batch_index < len(self._active_core_masks):
            core = self._active_core_masks[batch_index]
            core_pair = bool(core[index_i] and core[index_j])
            if not core_pair:
                # 非核心关系只在采样端执行一次0.35*rho渐进门控；损失端
                # 仅使用更软的目标，避免期望梯度被同一因子平方削弱。
                probability = (
                    self.config.noncore_consensus_weight
                    * self.config.progressive_fraction(self._active_epoch)
                )
                if self._stable_pair_draw(
                    self._active_epoch, batch_index, index_i, index_j
                ) >= probability:
                    self._active_rejections[batch_index]["noncore"] += 1
                    return False
        if batch_index < len(self._active_endpoint_counts):
            counts = self._active_endpoint_counts[batch_index]
            maximum = self.config.maximum_pairs_per_endpoint
            if counts.get(index_i, 0) >= maximum or counts.get(index_j, 0) >= maximum:
                self._active_rejections[batch_index]["endpoint_cap"] += 1
                return False
        appended = super()._append_pair(
            records, used_pairs, batch_index, index_i, index_j, pair_type,
            label_a_flat, label_b_flat,
        )
        if appended and batch_index < len(self._active_endpoint_counts):
            counts = self._active_endpoint_counts[batch_index]
            counts[index_i] = counts.get(index_i, 0) + 1
            counts[index_j] = counts.get(index_j, 0) + 1
        return appended

    def _append_from_pool(
        self,
        pool: np.ndarray,
        requested_count: int,
        pair_type: int,
        records: List[Tuple[int, int, int, int, int, int]],
        used_pairs: set,
        batch_index: int,
        label_a_flat: np.ndarray,
        label_b_flat: np.ndarray,
    ) -> int:
        added = 0
        for index_i, index_j in pool:
            if self._append_pair(
                records=records,
                used_pairs=used_pairs,
                batch_index=batch_index,
                index_i=int(index_i),
                index_j=int(index_j),
                pair_type=pair_type,
                label_a_flat=label_a_flat,
                label_b_flat=label_b_flat,
            ):
                added += 1
                if added >= requested_count:
                    break
        return added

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
        """共识边界优先覆盖多方向交叉，其余困难边沿用父类逻辑。"""
        if pair_type != PAIR_CONSENSUS_BOUNDARY:
            return super()._sample_hard_edge_pairs(
                records, used_pairs, batch_index, candidates, requested_count,
                pair_type, label_a_flat, label_b_flat, spatial_shape, rng,
            )
        if requested_count <= 0 or candidates.size == 0:
            return 0

        depth, height, width = (int(value) for value in spatial_shape)
        strides = np.asarray((height * width, width, 1), dtype=np.int64)
        differences = np.abs(candidates[:, 1] - candidates[:, 0])
        axes = np.full(differences.size, -1, dtype=np.int8)
        for axis, stride in enumerate(strides):
            axes[differences == stride] = axis
        valid_axis = axes >= 0
        direction_bits = np.zeros(depth * height * width, dtype=np.uint8)
        for axis in range(3):
            mask = valid_axis & (axes == axis)
            if np.any(mask):
                bit = np.uint8(1 << axis)
                np.bitwise_or.at(direction_bits, candidates[mask, 0], bit)
                np.bitwise_or.at(direction_bits, candidates[mask, 1], bit)
        bit_counts = np.asarray((0, 1, 1, 2, 1, 2, 2, 3), dtype=np.uint8)
        crossing_nodes = bit_counts[direction_bits] >= 2
        crossing_mask = crossing_nodes[candidates[:, 0]] | crossing_nodes[
            candidates[:, 1]
        ]

        def ordered_pool(mask: np.ndarray) -> np.ndarray:
            pool = candidates[mask]
            if pool.size == 0:
                return np.empty((0, 2), dtype=np.int64)
            order = self._stratified_hard_candidate_order(
                pool, spatial_shape, rng
            )
            return pool[order]

        crossing_pool = ordered_pool(crossing_mask)
        ordinary_pool = ordered_pool(~crossing_mask)
        crossing_target = min(
            requested_count,
            self.config.crossing_consensus_boundary_pair_count,
        )
        ordinary_target = requested_count - crossing_target
        crossing_added = self._append_from_pool(
            crossing_pool, crossing_target, pair_type, records, used_pairs,
            batch_index, label_a_flat, label_b_flat,
        )
        ordinary_added = self._append_from_pool(
            ordinary_pool, ordinary_target, pair_type, records, used_pairs,
            batch_index, label_a_flat, label_b_flat,
        )
        remaining = requested_count - crossing_added - ordinary_added
        if remaining > 0:
            combined = np.concatenate((crossing_pool, ordinary_pool), axis=0)
            extra = self._append_from_pool(
                combined, remaining, pair_type, records, used_pairs,
                batch_index, label_a_flat, label_b_flat,
            )
        else:
            extra = 0
        self._last_boundary_statistics[batch_index] = {
            "crossing_boundary_candidate_pairs": int(crossing_mask.sum()),
            "ordinary_boundary_candidate_pairs": int((~crossing_mask).sum()),
            "crossing_boundary_pairs_added": int(crossing_added),
            "ordinary_boundary_pairs_added": int(ordinary_added),
            "boundary_fallback_pairs_added": int(extra),
        }
        return crossing_added + ordinary_added + extra

    @staticmethod
    def _empty_pair_pool() -> np.ndarray:
        return np.empty((0, 2), dtype=np.int64)

    def _long_same_cache_key(
        self,
        batch_index: int,
        spatial_shape: Sequence[int],
    ) -> Tuple[Any, ...]:
        return (
            self._active_sample_ids[batch_index],
            tuple(int(value) for value in spatial_shape),
        )

    def _build_long_same_candidate_pools(
        self,
        groups: List[Dict[str, Any]],
        spatial_shape: Sequence[int],
        cache_key: Tuple[Any, ...],
    ) -> Dict[str, np.ndarray]:
        """构造端点、空间、小实例和随机四个可复用的长程正候选池。"""
        eligible = [group for group in groups if len(group["indices"]) >= 2]
        if not eligible:
            return {
                name: self._empty_pair_pool()
                for name in ("endpoint", "spatial", "small", "random")
            }
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).digest()
        generator = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        pool_target = max(self.long_same_pair_count * 3, 256)
        per_group = max(8, int(np.ceil(pool_target / len(eligible))))
        output: Dict[str, List[Tuple[int, int]]] = {
            "endpoint": [], "spatial": [], "small": [], "random": [],
        }

        def append_if_long(name: str, left: int, right: int) -> None:
            if left == right or not self._is_long_range(
                left, right, spatial_shape
            ):
                return
            output[name].append((min(left, right), max(left, right)))

        for group in eligible:
            indices = np.asarray(group["indices"], dtype=np.int64)
            coordinates = np.column_stack(
                np.unravel_index(indices, tuple(int(v) for v in spatial_shape))
            ).astype(np.float32, copy=False)
            sample = coordinates
            if sample.shape[0] > 4096:
                positions = np.linspace(0, sample.shape[0] - 1, 4096).astype(np.int64)
                sample = sample[positions]
            centered = sample - sample.mean(axis=0, keepdims=True)
            covariance = centered.T @ centered / max(sample.shape[0] - 1, 1)
            _, eigenvectors = np.linalg.eigh(covariance)
            principal = eigenvectors[:, -1]
            projection = coordinates @ principal
            order = np.argsort(projection, kind="stable")
            endpoint_count = min(per_group, max(indices.size // 2, 1))
            for position in range(endpoint_count):
                left = int(indices[order[position % indices.size]])
                right = int(indices[order[-1 - (position % indices.size)]])
                append_if_long("endpoint", left, right)

            bin_coordinates = (
                coordinates // max(self.config.pair_spatial_bin_size, 1)
            ).astype(np.int32)
            _, first_positions = np.unique(
                bin_coordinates, axis=0, return_index=True
            )
            representatives = indices[np.sort(first_positions)]
            if representatives.size >= 2:
                for position in range(per_group):
                    left = int(representatives[position % representatives.size])
                    right = int(representatives[-1 - (position % representatives.size)])
                    append_if_long("spatial", left, right)

            attempts = per_group * 4
            for _ in range(attempts):
                chosen = generator.choice(indices.size, size=2, replace=False)
                name = (
                    "small"
                    if indices.size <= self.config.small_joint_group_voxel_threshold
                    else "random"
                )
                append_if_long(
                    name, int(indices[chosen[0]]), int(indices[chosen[1]])
                )

        pools = {}
        for name, values in output.items():
            if not values:
                pools[name] = self._empty_pair_pool()
                continue
            pools[name] = np.unique(
                np.asarray(values, dtype=np.int64), axis=0
            )
            generator.shuffle(pools[name])
            if pools[name].shape[0] > pool_target:
                pools[name] = pools[name][:pool_target]
        return pools

    @staticmethod
    def _groups_from_topology(
        topology: SparseGraphTopology,
    ) -> List[Dict[str, Any]]:
        valid = (topology.label_a > 0) & (topology.label_b > 0)
        joint = np.stack((topology.label_a[valid], topology.label_b[valid]), axis=1)
        valid_linear = topology.linear_indices[valid]
        if joint.size == 0:
            return []
        unique, inverse = np.unique(joint, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        counts = np.bincount(inverse, minlength=unique.shape[0])
        groups: List[Dict[str, Any]] = []
        start = 0
        for group_index, count in enumerate(counts.tolist()):
            end = start + int(count)
            groups.append({
                "label_a": int(unique[group_index, 0]),
                "label_b": int(unique[group_index, 1]),
                "indices": valid_linear[order[start:end]].astype(
                    np.int64, copy=False
                ),
            })
            start = end
        return groups

    def _transform_cached_pair_pools(
        self,
        pools: Dict[str, np.ndarray],
        source_shape: Sequence[int],
        transform: SpatialTransform3D,
    ) -> Dict[str, np.ndarray]:
        transformed_pools: Dict[str, np.ndarray] = {}
        for name, pool in pools.items():
            if pool.size == 0:
                transformed_pools[name] = pool
                continue
            endpoints = np.concatenate((pool[:, 0], pool[:, 1]))
            transformed, _ = self._transform_linear_indices(
                endpoints, source_shape, transform
            )
            number = pool.shape[0]
            pairs = np.column_stack((transformed[:number], transformed[number:]))
            pairs.sort(axis=1)
            transformed_pools[name] = pairs.astype(np.int64, copy=False)
        return transformed_pools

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
        if self.long_same_pair_count <= 0:
            return
        topology = self.topology_store.load_cached(
            self._active_sample_ids[batch_index]
        )
        source_shape = (
            topology.spatial_shape if topology is not None
            else tuple(int(value) for value in spatial_shape)
        )
        key = self._long_same_cache_key(batch_index, source_shape)
        pools = self._long_same_candidate_cache.get(key)
        cache_hit = pools is not None
        if pools is None:
            source_groups = (
                self._groups_from_topology(topology)
                if topology is not None else groups
            )
            pools = self._build_long_same_candidate_pools(
                source_groups, source_shape, key
            )
            self._long_same_candidate_cache[key] = pools
            while len(self._long_same_candidate_cache) > self.config.long_same_candidate_cache_size:
                self._long_same_candidate_cache.popitem(last=False)
        else:
            self._long_same_candidate_cache.move_to_end(key)
        active_pools = (
            self._transform_cached_pair_pools(
                pools, source_shape, self._active_transforms[batch_index]
            )
            if topology is not None else pools
        )

        fractions = {
            "endpoint": self.config.long_same_endpoint_fraction,
            "spatial": self.config.long_same_spatial_fraction,
            "small": self.config.long_same_small_group_fraction,
            "random": self.config.long_same_random_fraction,
        }
        added_by_pool: Dict[str, int] = {}
        for name in ("endpoint", "spatial", "small", "random"):
            target = int(round(self.long_same_pair_count * fractions[name]))
            added_by_pool[name] = self._append_from_pool(
                active_pools[name], target, PAIR_LONG_SAME, records, used_pairs,
                batch_index, label_a_flat, label_b_flat,
            )
        added = sum(added_by_pool.values())
        remaining = self.long_same_pair_count - added
        if remaining > 0:
            combined = np.concatenate(tuple(active_pools.values()), axis=0)
            added += self._append_from_pool(
                combined, remaining, PAIR_LONG_SAME, records, used_pairs,
                batch_index, label_a_flat, label_b_flat,
            )
        statistics = self._last_local_statistics.setdefault(batch_index, {})
        statistics.update({
            "long_same_candidate_cache_hit": int(cache_hit),
            "long_same_endpoint_pairs_added": int(added_by_pool["endpoint"]),
            "long_same_spatial_pairs_added": int(added_by_pool["spatial"]),
            "long_same_small_pairs_added": int(added_by_pool["small"]),
            "long_same_random_pairs_added": int(added_by_pool["random"]),
            "long_same_pairs_added": int(added),
        })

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
        topology = None
        if batch_index < len(self._active_sample_ids):
            topology = self.topology_store.load_cached(
                self._active_sample_ids[batch_index]
            )
        if topology is None:
            self.pool_misses += 1
            if self.config.topology_cache_strict:
                # 静默回退会换用另一套采样分布，使实验结论不可比。
                # 缓存缺失时必须显式失败，而不是换一种分布继续训练。
                raise RuntimeError(
                    f"拓扑缓存缺失：样本 "
                    f"{self._active_sample_ids[batch_index]!r}；"
                    "请先运行 python c2r_graph_cache.py build，"
                    "或将 topology_cache_strict 置回 False"
                )
            return super()._sample_local_pairs(
                records, used_pairs, batch_index, valid_flat,
                label_a_flat, label_b_flat, spatial_shape, groups,
                rng, requested_count,
            )
        transform = self._active_transforms[batch_index]
        # 先在边编号上抽样，再只转换少量被抽中的端点；不能把百万条
        # must-link边全部转换后才取几千条。
        same_pool, same_pool_size = self._transformed_pool(
            topology, topology.must_link, transform,
            requested_count, len(used_pairs), rng,
        )
        different_pool, different_pool_size = self._transformed_pool(
            topology, topology.cannot_link, transform,
            int(round(
                requested_count
                * 0.5
                * self.config.local_different_budget_fraction
            )),
            len(used_pairs), rng,
        )
        source_boundary_nodes = np.zeros(
            topology.linear_indices.size, dtype=bool
        )
        source_boundary_edges = np.flatnonzero(topology.cannot_link)
        source_boundary_nodes[topology.edge_i[source_boundary_edges]] = True
        source_boundary_nodes[topology.edge_j[source_boundary_edges]] = True
        boundary_adjacent_same = topology.must_link & (
            source_boundary_nodes[topology.edge_i]
            | source_boundary_nodes[topology.edge_j]
        )
        boundary_same_pool, boundary_same_pool_size = self._transformed_pool(
            topology,
            boundary_adjacent_same,
            transform,
            min(self._active_boundary_adjacent_same_pair_count, requested_count),
            len(used_pairs),
            rng,
        )
        expected_shape = tuple(int(value) for value in spatial_shape)
        _, transformed_shape = self._transform_linear_indices(
            np.empty(0, dtype=np.int64), topology.spatial_shape, transform
        )
        if transformed_shape != expected_shape:
            raise RuntimeError(
                f"静态点对池空间形状不一致：{transformed_shape} != {expected_shape}"
            )

        target_boundary_same = min(
            self._active_boundary_adjacent_same_pair_count,
            requested_count // 2,
        )
        added_boundary_same = self._append_from_pool(
            boundary_same_pool,
            target_boundary_same,
            PAIR_LOCAL_SAME,
            records,
            used_pairs,
            batch_index,
            label_a_flat,
            label_b_flat,
        )
        ordinary_budget = requested_count - added_boundary_same
        uncapped_different = ordinary_budget - ordinary_budget // 2
        target_different = min(
            uncapped_different,
            int(round(
                uncapped_different
                * self.config.local_different_budget_fraction
            )),
        )
        target_same = ordinary_budget - target_different
        added_same = self._append_from_pool(
            same_pool, target_same, PAIR_LOCAL_SAME,
            records, used_pairs, batch_index, label_a_flat, label_b_flat,
        )
        added_different = self._append_from_pool(
            different_pool, target_different, PAIR_LOCAL_DIFFERENT,
            records, used_pairs, batch_index,
            label_a_flat, label_b_flat,
        )
        remaining = ordinary_budget - added_same - added_different
        if remaining > 0:
            added_same += self._append_from_pool(
                same_pool, remaining, PAIR_LOCAL_SAME, records, used_pairs,
                batch_index, label_a_flat, label_b_flat,
            )
        self.pool_hits += 1
        self._last_local_statistics[batch_index] = {
            "static_local_pool_same": same_pool_size,
            "static_local_pool_different": different_pool_size,
            "boundary_adjacent_same_pool": boundary_same_pool_size,
            "boundary_adjacent_same_pairs_added": int(added_boundary_same),
            "local_same_pairs_added": int(added_boundary_same + added_same),
            "local_different_pairs_added": int(added_different),
            "static_local_pairs_added": int(
                added_boundary_same + added_same + added_different
            ),
        }

    def _build_spatial_index_groups(
        self,
        indices: np.ndarray,
        spatial_shape: Sequence[int],
    ) -> List[np.ndarray]:
        """向量化建立空间分层，替代逐体素Python字典循环。"""
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            return []
        depth, height, width = (int(value) for value in spatial_shape)
        plane = height * width
        coordinate_d = indices // plane
        remainder = indices % plane
        coordinate_h = remainder // width
        coordinate_w = remainder % width
        number_h = (height + self.spatial_bin_size - 1) // self.spatial_bin_size
        number_w = (width + self.spatial_bin_size - 1) // self.spatial_bin_size
        keys = (
            (coordinate_d // self.spatial_bin_size) * number_h * number_w
            + (coordinate_h // self.spatial_bin_size) * number_w
            + coordinate_w // self.spatial_bin_size
        )
        order = np.argsort(keys, kind="stable")
        ordered_keys = keys[order]
        boundaries = np.flatnonzero(ordered_keys[1:] != ordered_keys[:-1]) + 1
        return [
            group.astype(np.int64, copy=False)
            for group in np.split(indices[order], boundaries)
            if group.size
        ]

    def __call__(self, batch: Dict[str, Any], epoch: int):
        # 父类采样器的预算是实例属性。每次调用前按课程临时改写，结束后
        # 恢复；默认三个阶段均保持12,288个Seed点对。
        original_budgets = (
            self.local_pair_count,
            self.consensus_boundary_pair_count,
            self.long_same_pair_count,
            self.long_different_pair_count,
            self._active_boundary_adjacent_same_pair_count,
        )
        local_count, long_same_count, long_different_count = (
            self.config.seed_pair_components(epoch)
        )
        scale = self.config.seed_pair_count(epoch) / max(
            self.config.warmup_seed_pair_count(), 1
        )
        self.local_pair_count = local_count
        self.long_same_pair_count = long_same_count
        self.long_different_pair_count = long_different_count
        self.consensus_boundary_pair_count = min(
            local_count,
            int(round(self.config.consensus_boundary_pair_count * scale)),
        )
        self._active_boundary_adjacent_same_pair_count = min(
            local_count,
            int(round(
                self.config.boundary_adjacent_same_pair_count * scale
            )),
        )
        pseudo_a = self._to_batched(batch["pseudo_a"], expected_unbatched_ndim=3)
        pseudo_b = self._to_batched(batch["pseudo_b"], expected_unbatched_ndim=3)
        foreground = self._to_batched(
            batch["foreground_mask"], expected_unbatched_ndim=3
        )
        student_visible = batch.get("student_foreground_mask")
        if student_visible is None or epoch <= self.config.warmup_epochs:
            c2r_visible = foreground
        else:
            c2r_visible = self._to_batched(
                student_visible, expected_unbatched_ndim=3
            )
        batch_size = int(pseudo_a.shape[0])
        core = batch.get("consensus_core_mask")
        if core is None:
            core = np.stack([
                build_strict_consensus_core_mask(
                    pseudo_a[index], pseudo_b[index], foreground[index],
                    minimum_iou=self.config.strict_consensus_min_iou,
                ).numpy()
                for index in range(batch_size)
            ])
        elif hasattr(core, "detach"):
            core = self._to_batched(core, expected_unbatched_ndim=3).detach().cpu().numpy()
        else:
            core = np.asarray(core)
        self._active_sample_ids = self._normalise_sample_ids(
            batch["sample_id"], batch_size
        )
        self._active_transforms = [
            self._normalise_transform(batch, index) for index in range(batch_size)
        ]
        self._active_core_masks = [
            np.asarray(core[index], dtype=bool).reshape(-1)
            for index in range(batch_size)
        ]
        self._active_endpoint_counts = [{} for _ in range(batch_size)]
        self._active_rejections = [
            {"noncore": 0, "endpoint_cap": 0} for _ in range(batch_size)
        ]
        self._active_epoch = int(epoch)
        self._last_local_statistics = {}
        self._last_boundary_statistics = {}
        try:
            result = super().__call__(batch, epoch)
            for index, statistics in enumerate(result.statistics):
                if index in self._last_local_statistics:
                    statistics.update(self._last_local_statistics[index])
                if index in self._last_boundary_statistics:
                    statistics.update(self._last_boundary_statistics[index])
                sample_mask = result.batch_index == index
                consensus = sample_mask & (result.source_confidence > 0.5)
                core_pairs = consensus & (result.core_pair_mask > 0.5)
                same = consensus & (result.source_target > 0.5)
                different = consensus & (result.source_target < 0.5)
                endpoint_counts = self._active_endpoint_counts[index]
                sample_positions = torch.nonzero(
                    sample_mask, as_tuple=False
                ).flatten()
                visible_flat = c2r_visible[index].reshape(-1).bool()
                if sample_positions.numel() > 0:
                    visible_count = (
                        visible_flat[result.index_i[sample_positions]].long()
                        + visible_flat[result.index_j[sample_positions]].long()
                    )
                    pair_denominator = float(sample_positions.numel())
                    both_visible_fraction = float(
                        (visible_count == 2).sum().item() / pair_denominator
                    )
                    one_visible_fraction = float(
                        (visible_count == 1).sum().item() / pair_denominator
                    )
                    none_visible_fraction = float(
                        (visible_count == 0).sum().item() / pair_denominator
                    )
                else:
                    both_visible_fraction = 0.0
                    one_visible_fraction = 0.0
                    none_visible_fraction = 0.0
                statistics.update({
                    "configured_seed_pair_budget": self.config.seed_pair_count(epoch),
                    "sampled_core_pairs": int(core_pairs.sum()),
                    "sampled_noncore_pairs": int((consensus & ~core_pairs).sum()),
                    "sampled_same_pairs": int(same.sum()),
                    "sampled_different_pairs": int(different.sum()),
                    "noncore_schedule_rejections": self._active_rejections[index]["noncore"],
                    "endpoint_cap_rejections": self._active_rejections[index]["endpoint_cap"],
                    "maximum_endpoint_reuse": max(endpoint_counts.values(), default=0),
                    "noncore_sampling_probability": (
                        self.config.noncore_consensus_weight
                        * self.config.progressive_fraction(epoch)
                    ),
                    "both_visible_pair_fraction": both_visible_fraction,
                    "one_visible_pair_fraction": one_visible_fraction,
                    "none_visible_pair_fraction": none_visible_fraction,
                })
            return result
        finally:
            self._active_sample_ids = []
            self._active_transforms = []
            self._active_core_masks = []
            self._active_endpoint_counts = []
            self._active_rejections = []
            self._active_epoch = 0
            self._last_boundary_statistics = {}
            (
                self.local_pair_count,
                self.consensus_boundary_pair_count,
                self.long_same_pair_count,
                self.long_different_pair_count,
                self._active_boundary_adjacent_same_pair_count,
            ) = original_budgets


def run_self_test() -> None:
    shape = (12, 12, 12)
    config = CFG.with_updates(
        volume_shape=shape,
        maximum_graph_nodes=int(np.prod(shape)),
        local_pair_count=128,
        consensus_boundary_pair_count=16,
        crossing_consensus_boundary_pair_count=8,
        boundary_adjacent_same_pair_count=16,
        long_same_pair_count=64,
        long_different_pair_count=64,
        progressive_seed_pair_count=256,
        stable_seed_pair_count=256,
        progressive_region_pair_count=96,
        stable_region_pair_count=96,
        use_graph_topology_cache=False,
        topology_cache_strict=False,
    )
    # 无缓存时必须无条件回退到旧采样逻辑。
    import torch

    foreground = torch.zeros(1, *shape, dtype=torch.bool)
    foreground[:, 2:10, 2:10, 2:10] = True
    pseudo_a = torch.zeros(1, *shape, dtype=torch.long)
    pseudo_b = torch.zeros(1, *shape, dtype=torch.long)
    pseudo_a[:, 2:6, 2:10, 2:10] = 1
    pseudo_a[:, 6:10, 2:10, 2:10] = 2
    pseudo_b[:, 2:6, 2:10, 2:10] = 11
    pseudo_b[:, 6:10, 2:10, 2:10] = 12
    core = torch.zeros_like(foreground)
    core[:, 2:6, 2:10, 2:10] = True
    batch = {
        "sample_id": ["syn_test"],
        "pseudo_a": pseudo_a,
        "pseudo_b": pseudo_b,
        "foreground_mask": foreground,
        "consensus_core_mask": core,
    }
    sampler = C2RFastPairSampler(config)
    result = sampler(batch, epoch=1)
    result.validate()
    assert len(result) > 0 and sampler.pool_misses == 1

    # 严格模式下缓存缺失必须显式失败，不允许静默换用另一套采样分布。
    strict_sampler = C2RFastPairSampler(
        config.with_updates(topology_cache_strict=True)
    )
    try:
        strict_sampler(batch, epoch=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("严格模式下拓扑缓存缺失应显式失败")
    assert strict_sampler.pool_misses == 1

    from c2r_graph import build_sparse_graph_topology

    topology = build_sparse_graph_topology(
        foreground[0], pseudo_a[0], pseudo_b[0], core[0], config
    )
    cached_store = GraphTopologyStore(config)
    cached_store._last_sample_id = "syn_test"
    cached_store._last_topology = topology
    cached_sampler = C2RFastPairSampler(config, cached_store)
    cached_result = cached_sampler(batch, epoch=config.loss_ramp_end_epoch)
    cached_result.validate()
    assert cached_sampler.pool_hits == 1 and cached_sampler.pool_misses == 0
    assert cached_result.statistics[0]["static_local_pairs_added"] > 0
    assert cached_result.statistics[0]["boundary_adjacent_same_pairs_added"] > 0
    assert "crossing_boundary_pairs_added" in cached_result.statistics[0]
    assert cached_result.statistics[0]["configured_seed_pair_budget"] == 256
    assert (
        cached_result.statistics[0]["local_different_pairs_added"]
        <= round(
            (
                config.seed_pair_components(config.loss_ramp_end_epoch)[0]
                - round(
                    config.boundary_adjacent_same_pair_count
                    * config.progressive_seed_pair_count
                    / config.warmup_seed_pair_count()
                )
            )
            / 2
            * config.local_different_budget_fraction
        )
    )
    assert (
        cached_result.statistics[0]["maximum_endpoint_reuse"]
        <= config.maximum_pairs_per_endpoint
    )
    assert result.statistics[0]["sampled_noncore_pairs"] == 0
    assert cached_result.statistics[0]["long_same_candidate_cache_hit"] == 0
    cached_result_second = cached_sampler(batch, epoch=config.loss_ramp_end_epoch)
    assert cached_result_second.statistics[0]["long_same_candidate_cache_hit"] == 1

    transform = SpatialTransform3D((2, 0, 1), (True, False, True))
    original_indices = np.arange(int(np.prod(shape)), dtype=np.int64)
    mapped, output_shape = C2RFastPairSampler._transform_linear_indices(
        original_indices, shape, transform
    )
    original_values = torch.arange(int(np.prod(shape))).reshape(shape)
    transformed_values = transform.apply(original_values).reshape(-1)
    assert tuple(transformed_values.shape) == (int(np.prod(output_shape)),)
    assert torch.equal(
        transformed_values[torch.from_numpy(mapped)],
        torch.from_numpy(original_indices),
    )
    print("C2R fast pair sampler self-test passed.")
    print("fallback pairs:", len(result))
    print("cached pairs  :", len(cached_result))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        raise SystemExit("用法：python c2r_pair_sampler.py self-test")

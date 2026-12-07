from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from c2r_config import CFG, C2RConfig
from c2r_graph import (
    SparseGraphTopology,
    build_consensus_core_mask,
    build_sparse_graph_topology,
)
from c2r_packed_data import (
    load_packed_sample,
    packed_directory,
    training_sample_ids,
    validate_packed_training_data,
)


def graph_cache_directory(config: C2RConfig = CFG) -> Path:
    return config.data_root / config.graph_cache_dir_name


def _source_manifest_signature(config: C2RConfig) -> Dict[str, object]:
    path = packed_directory(config, "train") / "manifest.json"
    stat = path.stat()
    digest = hashlib.sha256(path.read_bytes())
    # manifest 不一定会在用户手工替换单个 packed 样本后更新；把每个训练
    # 文件的名称、大小和mtime一并纳入摘要，避免静默复用旧A/B拓扑。
    root = packed_directory(config, "train")
    for sample_id in training_sample_ids(config):
        sample_path = root / f"{sample_id}.npy"
        sample_stat = sample_path.stat()
        signature = (
            f"{sample_path.name}:{sample_stat.st_size}:"
            f"{sample_stat.st_mtime_ns}"
        )
        digest.update(signature.encode("utf-8"))
    return {
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "content_and_samples_sha256": digest.hexdigest(),
    }


def _write_topology_atomic(path: Path, topology: SparseGraphTopology) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                spatial_shape=np.asarray(topology.spatial_shape, dtype=np.uint16),
                linear_indices=topology.linear_indices.astype(np.uint32, copy=False),
                label_a=topology.label_a.astype(np.uint16, copy=False),
                label_b=topology.label_b.astype(np.uint16, copy=False),
                edge_i=topology.edge_i.astype(np.int32, copy=False),
                edge_j=topology.edge_j.astype(np.int32, copy=False),
                must_link=topology.must_link.astype(bool, copy=False),
                cannot_link=topology.cannot_link.astype(bool, copy=False),
                conflict=topology.conflict.astype(bool, copy=False),
                core_node_mask=topology.core_node_mask.astype(bool, copy=False),
            )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_graph_topology(path: Path, validate: bool = False) -> SparseGraphTopology:
    with np.load(path, allow_pickle=False) as data:
        topology = SparseGraphTopology(
            spatial_shape=tuple(int(value) for value in data["spatial_shape"].tolist()),
            linear_indices=data["linear_indices"].astype(np.uint32, copy=True),
            label_a=data["label_a"].astype(np.uint16, copy=True),
            label_b=data["label_b"].astype(np.uint16, copy=True),
            edge_i=data["edge_i"].astype(np.int32, copy=True),
            edge_j=data["edge_j"].astype(np.int32, copy=True),
            must_link=data["must_link"].astype(bool, copy=True),
            cannot_link=data["cannot_link"].astype(bool, copy=True),
            conflict=data["conflict"].astype(bool, copy=True),
            core_node_mask=data["core_node_mask"].astype(bool, copy=True),
        )
    if validate:
        node_count = topology.number_of_nodes
        edge_count = topology.number_of_edges
        if any(array.size != node_count for array in (
            topology.label_a, topology.label_b, topology.core_node_mask,
        )):
            raise ValueError(f"{path}节点属性长度不一致")
        if any(array.size != edge_count for array in (
            topology.edge_j, topology.must_link,
            topology.cannot_link, topology.conflict,
        )):
            raise ValueError(f"{path}边属性长度不一致")
        if edge_count and (
            int(topology.edge_i.min()) < 0
            or int(topology.edge_j.min()) < 0
            or int(topology.edge_i.max()) >= node_count
            or int(topology.edge_j.max()) >= node_count
        ):
            raise ValueError(f"{path}含越界边端点")
        if topology.linear_indices.size > 1 and np.any(
            topology.linear_indices[1:] <= topology.linear_indices[:-1]
        ):
            raise ValueError(f"{path}前景索引不是严格升序")
    return topology


def build_graph_topology_cache(
    config: C2RConfig = CFG,
    overwrite: bool = False,
) -> Dict[str, object]:
    validate_packed_training_data(config)
    root = graph_cache_directory(config)
    root.mkdir(parents=True, exist_ok=True)
    samples = []
    total_bytes = 0
    start = time.perf_counter()
    sample_ids = list(training_sample_ids(config))
    for number, sample_id in enumerate(sample_ids, start=1):
        target = root / f"{sample_id}.npz"
        if overwrite or not target.is_file():
            binary, pseudo_a, pseudo_b = load_packed_sample(
                packed_directory(config, "train") / f"{sample_id}.npy",
                config.volume_shape,
            )
            foreground = torch.from_numpy(binary).bool()
            label_a = torch.from_numpy(pseudo_a)
            label_b = torch.from_numpy(pseudo_b)
            core = build_consensus_core_mask(label_a, label_b, foreground, config)
            topology = build_sparse_graph_topology(
                foreground, label_a, label_b, core, config
            )
            _write_topology_atomic(target, topology)
        topology = load_graph_topology(target, validate=True)
        total_bytes += target.stat().st_size
        samples.append({
            "sample_id": sample_id,
            "nodes": topology.number_of_nodes,
            "edges": topology.number_of_edges,
            "bytes": target.stat().st_size,
        })
        if number % 20 == 0 or number == len(sample_ids):
            print(f"graph cache {number}/{len(sample_ids)}: {sample_id}", flush=True)
    manifest = {
        "format": "c2r_static_sparse_graph_topology",
        "format_version": config.graph_cache_format_version,
        "volume_shape": list(config.volume_shape),
        "graph_spatial_radius": config.graph_spatial_radius,
        "strict_consensus_min_iou": config.strict_consensus_min_iou,
        "source_packed_manifest": _source_manifest_signature(config),
        "sample_count": len(samples),
        "total_bytes": total_bytes,
        "build_seconds": time.perf_counter() - start,
        "samples": samples,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def validate_graph_topology_cache(config: C2RConfig = CFG) -> Dict[str, object]:
    root = graph_cache_directory(config)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"缺少{manifest_path}；请运行 python c2r_graph_cache.py build"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "format": "c2r_static_sparse_graph_topology",
        "format_version": config.graph_cache_format_version,
        "volume_shape": list(config.volume_shape),
        "graph_spatial_radius": config.graph_spatial_radius,
        "strict_consensus_min_iou": config.strict_consensus_min_iou,
        "source_packed_manifest": _source_manifest_signature(config),
        "sample_count": config.train_size,
    }
    mismatches = {
        key: (manifest.get(key), value)
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"图拓扑缓存已过期或配置不一致：{mismatches}")
    missing = [
        sample_id for sample_id in training_sample_ids(config)
        if not (root / f"{sample_id}.npz").is_file()
    ]
    if missing:
        raise RuntimeError(f"图拓扑缓存缺少{len(missing)}个样本：{missing[:10]}")
    return manifest


class GraphTopologyStore:
    """按batch从压缩缓存读取拓扑；不让180张大图同时常驻内存。"""

    def __init__(self, config: C2RConfig = CFG):
        self.config = config
        self.enabled = bool(config.use_graph_topology_cache)
        self.hits = 0
        self.misses = 0
        self._valid = False
        self._last_sample_id: str | None = None
        self._last_topology: SparseGraphTopology | None = None
        if self.enabled:
            try:
                validate_graph_topology_cache(config)
                self._valid = True
            except (FileNotFoundError, RuntimeError):
                self._valid = False

    def load_cached(self, sample_id: str) -> SparseGraphTopology | None:
        """读取静态拓扑，并保留单样本缓存供采样和随后图刷新共享。"""
        sample_id = str(sample_id)
        if self._last_sample_id == sample_id and self._last_topology is not None:
            self.hits += 1
            return self._last_topology
        path = graph_cache_directory(self.config) / f"{sample_id}.npz"
        if not (self._valid and path.is_file()):
            return None
        topology = load_graph_topology(path, validate=False)
        self._last_sample_id = sample_id
        self._last_topology = topology
        self.hits += 1
        return topology

    def get(
        self,
        sample_id: str,
        foreground: torch.Tensor,
        pseudo_a: torch.Tensor,
        pseudo_b: torch.Tensor,
        core: torch.Tensor,
    ) -> Tuple[SparseGraphTopology, bool]:
        topology = self.load_cached(sample_id)
        if topology is not None:
            if topology.number_of_nodes != int(foreground.sum()):
                raise RuntimeError(f"{sample_id}图缓存节点数与当前binary不一致")
            return topology, True
        self.misses += 1
        topology = build_sparse_graph_topology(
            foreground, pseudo_a, pseudo_b, core, self.config
        )
        self._last_sample_id = str(sample_id)
        self._last_topology = topology
        return topology, False


def run_self_test() -> None:
    shape = (8, 8, 8)
    config = CFG.with_updates(
        volume_shape=shape,
        maximum_graph_nodes=512,
        graph_spatial_radius=2,
    )
    foreground = torch.zeros(shape, dtype=torch.bool)
    foreground[1:7, 2:6, 3:5] = True
    label_a = torch.zeros(shape, dtype=torch.long)
    label_b = torch.zeros(shape, dtype=torch.long)
    label_a[foreground] = 1
    label_b[foreground] = 11
    topology = build_sparse_graph_topology(
        foreground, label_a, label_b, foreground, config
    )
    with tempfile.TemporaryDirectory(prefix="c2r_graph_cache_test_") as temporary:
        path = Path(temporary) / "syn.npz"
        _write_topology_atomic(path, topology)
        restored = load_graph_topology(path, validate=True)
    for name in (
        "linear_indices", "label_a", "label_b", "edge_i", "edge_j",
        "must_link", "cannot_link", "conflict", "core_node_mask",
    ):
        assert np.array_equal(getattr(topology, name), getattr(restored, name))
    print("C2R graph topology cache self-test passed.")
    print("nodes:", topology.number_of_nodes, "edges:", topology.number_of_edges)


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="构建C2R静态稀疏图拓扑缓存")
    parser.add_argument("command", choices=("build", "verify", "self-test"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.command == "self-test":
        run_self_test()
    elif args.command == "build":
        result = build_graph_topology_cache(CFG, overwrite=args.overwrite)
        print(json.dumps({
            "sample_count": result["sample_count"],
            "cache_gib": result["total_bytes"] / 1024**3,
            "build_seconds": result["build_seconds"],
        }, ensure_ascii=False, indent=2))
    else:
        result = validate_graph_topology_cache(CFG)
        print(json.dumps({
            "sample_count": result["sample_count"],
            "cache_gib": result["total_bytes"] / 1024**3,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_cli()

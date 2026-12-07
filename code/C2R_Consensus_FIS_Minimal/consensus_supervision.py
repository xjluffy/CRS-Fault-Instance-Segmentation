"""同框架监督来源对照；空间输入不变，所有标签派生量使用有效标签。"""

from dataclasses import replace

import numpy as np
import torch

from consensus_base import BASE_C2R_DIR
from c2r_graph_cache import GraphTopologyStore


SUPERVISION_MODES = ("consensus", "pseudo_a", "pseudo_b", "joint")


def effective_labels(a, b, foreground, mode):
    """适用于单体积或缓存前景节点；编号从不跨来源作数值比较。"""
    if mode not in SUPERVISION_MODES:
        raise ValueError(f"未知监督模式：{mode}")
    a, b, foreground = np.asarray(a), np.asarray(b), np.asarray(foreground)
    if a.shape != b.shape or a.shape != foreground.shape:
        raise ValueError("标签和前景形状必须一致")
    if mode == "consensus":
        return a, b
    valid = foreground.astype(bool) & (a > 0) & (b > 0)
    label = np.zeros(a.shape, dtype=np.int64)
    if mode == "joint":
        if valid.any():
            _, inverse = np.unique(np.column_stack((a[valid], b[valid])),
                                   axis=0, return_inverse=True)
            label[valid] = inverse + 1
    else:
        label[valid] = (a if mode == "pseudo_a" else b)[valid]
    return label, label


def prepare_supervision_batch(batch, mode):
    """必须在增强/核心/边界计算前调用；不修改调用方batch和binary。"""
    if mode == "consensus":
        return batch
    if mode not in SUPERVISION_MODES:
        raise ValueError(f"未知监督模式：{mode}")
    a, b, foreground = batch["pseudo_a"], batch["pseudo_b"], batch["foreground_mask"]
    if a.ndim != 4 or a.device.type != "cpu":
        raise ValueError("监督转换要求CPU上的[B,D,H,W]标签")
    labels = [torch.from_numpy(effective_labels(
        ai.numpy(), bi.numpy(), fi.numpy(), mode
    )[0]) for ai, bi, fi in zip(a, b, foreground)]
    label = torch.stack(labels)
    valid = foreground.bool() & (label > 0)
    result = dict(batch, pseudo_a=label, pseudo_b=label,
                  pseudo_a_valid_mask=valid, pseudo_b_valid_mask=valid,
                  dual_source_valid_mask=valid)
    # 这些掩膜必须由增强器按有效标签重新生成。
    for key in ("consensus_core_mask", "consensus_boundary_mask", "intersection_hard_mask"):
        result.pop(key, None)
    return result


def adapt_topology(topology, mode):
    if mode == "consensus":
        return topology
    a, b = effective_labels(topology.label_a, topology.label_b,
                            np.ones(topology.number_of_nodes, dtype=bool), mode)
    valid = (a > 0) & (b > 0)
    i, j = topology.edge_i, topology.edge_j
    edges_valid = valid[i] & valid[j]
    same = a[i] == a[j]
    # 新对象只共享只读空间几何；绝不修改磁盘或原始A/B缓存的关系。
    return replace(topology, label_a=a, label_b=b,
                   must_link=edges_valid & same,
                   cannot_link=edges_valid & ~same,
                   conflict=np.zeros(i.size, dtype=bool), core_node_mask=valid)


class SupervisionTopologyStore(GraphTopologyStore):
    """验证并读取原A/B缓存，然后在当前训练器内替换监督属性。"""

    def __init__(self, config):
        super().__init__(config)
        self._source_topology = None
        self._supervised_topology = None

    def load_cached(self, sample_id):
        original = super().load_cached(sample_id)
        if original is None or self.config.supervision_mode == "consensus":
            return original
        if original is not self._source_topology:
            self._supervised_topology = adapt_topology(original, self.config.supervision_mode)
            self._source_topology = original
        return self._supervised_topology


def run_self_test():
    from consensus_config import CFG
    from consensus_augment import build_augmentor
    from consensus_sampler import ConsensusPairSampler
    from consensus_losses import ConsensusLossComputer
    from c2r_graph import build_sparse_graph_topology

    shape = (12, 12, 12)
    a = torch.ones((1, *shape), dtype=torch.long)
    a[:, 6:] = 2
    b = torch.full_like(a, 11)
    b[:, :, 6:] = 12
    b[:, 0, 0, 0] = 0  # 标签缺失；仍是binary前景，不能当成背景删去。
    binary = torch.ones((1, 1, *shape))
    foreground = binary[:, 0].bool()
    batch = dict(sample_id=["syn_modes"], binary=binary,
                 foreground_mask=foreground, pseudo_a=a, pseudo_b=b)
    config = CFG.with_updates(volume_shape=shape, use_graph_topology_cache=False,
                              topology_cache_strict=False, maximum_graph_nodes=12**3)
    original = build_sparse_graph_topology(foreground[0], a[0], b[0],
                                          torch.zeros_like(foreground[0]), config)
    saved_cannot = original.cannot_link.copy()
    for mode in SUPERVISION_MODES:
        cfg = config.with_updates(supervision_mode=mode)
        effective = prepare_supervision_batch(batch, mode)
        assert effective["binary"] is binary
        if mode == "consensus":
            assert effective is batch
            continue
        assert effective["pseudo_a"][0, 0, 0, 0] == 0
        assert torch.equal(effective["pseudo_a"], effective["pseudo_b"])
        store = SupervisionTopologyStore(cfg)
        store._last_sample_id, store._last_topology = "syn_modes", original
        cached = store.load_cached("syn_modes")
        assert store.load_cached("syn_modes") is cached
        direct = build_sparse_graph_topology(
            foreground[0], effective["pseudo_a"][0], effective["pseudo_b"][0],
            effective["dual_source_valid_mask"][0], cfg)
        for name in ("label_a", "label_b", "must_link", "cannot_link", "conflict", "core_node_mask"):
            assert np.array_equal(getattr(cached, name), getattr(direct, name)), (mode, name)
        augmented = build_augmentor(cfg)(effective, epoch=1)
        assert not augmented["intersection_hard_mask"].any()
        assert torch.equal(augmented["consensus_core_mask"], augmented["dual_source_valid_mask"])
        pairs = ConsensusPairSampler(cfg, store)(augmented, epoch=1)
        assert len(pairs) and pairs.core_pair_mask.all()
        assert torch.equal(pairs.relation_a, pairs.relation_b)
        logits = torch.zeros(len(pairs), requires_grad=True)
        loss, _, _, _ = ConsensusLossComputer(cfg)._consensus_seed_loss(
            1, logits, torch.zeros_like(logits), pairs)
        loss.backward()
        assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
        print(mode, "pairs:", len(pairs), "cache/augmentation/gradient passed")
    assert np.array_equal(original.cannot_link, saved_cannot)
    assert batch["pseudo_a"] is a and batch["pseudo_b"] is b
    # A同/B异在joint中必须是负关系；单源A仍为正关系。
    aa, bb = np.array([1, 1, 2, 2]), np.array([11, 12, 11, 12])
    joint, _ = effective_labels(aa, bb, np.ones(4), "joint")
    assert len(np.unique(joint)) == 4
    permuted, _ = effective_labels(aa * 7, 30 - bb, np.ones(4), "joint")
    assert np.array_equal(joint[:, None] == joint, permuted[:, None] == permuted)
    print("Supervision modes self-test passed.")


if __name__ == "__main__":
    run_self_test()

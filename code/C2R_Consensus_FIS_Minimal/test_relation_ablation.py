"""Small deterministic checks for signs, distances, budgets and loss gradients."""
import itertools
import numpy as np
import torch

from relation_ablation import MODES, experiment_config, select_relations
from consensus_losses import ConsensusLossComputer
from consensus_pair_batch import ConsensusPairBatch
from dsr_pair_sampler import PAIR_LOCAL_SAME, PAIR_LOCAL_DIFFERENT, PAIR_LONG_SAME, PAIR_LONG_DIFFERENT


def main():
    configs = [experiment_config(mode, 2026).as_serializable_dict() for mode in MODES]
    for config in configs:
        config.pop("relation_ablation_mode")
    assert all(config == configs[0] for config in configs)
    shape = (4, 4, 4)
    coordinates = np.array(list(np.ndindex(shape)))
    pools = {t: [] for t in (PAIR_LOCAL_SAME, PAIR_LOCAL_DIFFERENT, PAIR_LONG_SAME, PAIR_LONG_DIFFERENT)}
    for i, j in itertools.combinations(range(64), 2):
        d = abs(coordinates[i] - coordinates[j])
        same = (coordinates[i, 0] < 2) == (coordinates[j, 0] < 2)
        if d.max() > 2:
            pools[PAIR_LONG_SAME if same else PAIR_LONG_DIFFERENT].append((i, j))
        elif d.max() <= 1 or (d.max() == 2 and d.sum() == 2):
            pools[PAIR_LOCAL_SAME if same else PAIR_LOCAL_DIFFERENT].append((i, j))
    rows, types = [], []
    for t, n in ((PAIR_LOCAL_SAME, 40), (PAIR_LOCAL_DIFFERENT, 4), (PAIR_LONG_SAME, 6), (PAIR_LONG_DIFFERENT, 2)):
        rows.extend(pools[t][:n])
        types.extend([t] * n)
    types = torch.tensor(types)
    target = ((types == PAIR_LOCAL_SAME) | (types == PAIR_LONG_SAME)).float()
    n = len(rows)
    candidate = ConsensusPairBatch(
        batch_index=torch.zeros(n, dtype=torch.long), index_i=torch.tensor([p[0] for p in rows]),
        index_j=torch.tensor([p[1] for p in rows]), relation_a=target, relation_b=target,
        source_target=target, source_confidence=torch.ones(n), core_pair_mask=torch.ones(n),
        visibility_weight=torch.ones(n), visible_endpoint_count=torch.full((n,), 2),
        pair_type=types, spatial_shape=shape, statistics=[{}],
        local_different_kind=(types == PAIR_LOCAL_DIFFERENT).long(),
    )
    foreground = torch.ones(1, *shape, dtype=torch.bool)
    results = {}
    for mode in MODES:
        result = select_relations(candidate, mode, ["toy"], foreground, budget=24)
        result2 = select_relations(candidate, mode, ["toy"], foreground, budget=24)
        assert torch.equal(result.index_i, result2.index_i)
        assert torch.equal(result.index_j, result2.index_j)
        assert len(result) == 24
        assert int((result.source_target == 0).sum()) == (0 if mode == "local_same" else 4)
        assert int((result.pair_type == PAIR_LONG_SAME).sum()) == (6 if mode in ("full", "local_long_same") else 0)
        assert int((result.pair_type == PAIR_LONG_DIFFERENT).sum()) == (2 if mode in ("full", "local_long_different") else 0)
        loss = ConsensusLossComputer(experiment_config(mode, 2026))
        logits = torch.zeros(24, requires_grad=True)
        cosine = torch.zeros(24, requires_grad=True)
        seed, _, _, _ = loss._consensus_seed_loss(1, logits, cosine, result)
        separation, *_ = loss._embedding_separation_loss(cosine, result)
        (seed + 0.2 * separation).backward()
        assert torch.isfinite(logits.grad).all() and torch.isfinite(cosine.grad).all()
        assert abs(float(seed.detach()) - (np.log(2) + 0.125 * 0.8)) < 1e-6
        if mode == "local_same":
            assert float(separation.detach()) == 0
        results[mode] = result
    # Shared positive and negative budgets independent of enabled long type.
    assert len({r.statistics[0]["sampled_same_pairs"] for m, r in results.items() if m != "local_same"}) == 1
    candidate.pair_type[candidate.pair_type == PAIR_LOCAL_DIFFERENT] = -1
    for mode in MODES:
        result = select_relations(candidate, mode, ["no_local_negative"], foreground, budget=24)
        assert int((result.source_target == 0).sum()) == 0
        assert len(result) == 24
    print("PASS: shared configs, five modes, exact budgets, unique/spatial relations, deterministic selection, scarce negatives, backward loss normalization")


if __name__ == "__main__":
    main()

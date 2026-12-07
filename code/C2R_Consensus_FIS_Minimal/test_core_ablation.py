"""Scientific contract: common proposal, exact class counts and active noncore loss."""
import itertools
from dataclasses import replace

import numpy as np
import torch

from core_ablation import MODES, experiment_config, select_relations
from consensus_losses import ConsensusLossComputer
from consensus_pair_batch import ConsensusPairBatch
from dsr_pair_sampler import PAIR_LOCAL_SAME, PAIR_LOCAL_DIFFERENT, PAIR_LONG_SAME, PAIR_LONG_DIFFERENT


def toy_pool():
    shape = (4, 4, 4)
    coordinates = np.array(list(np.ndindex(shape)))
    rows, types, kinds, cores = [], [], [], []
    for i, j in itertools.combinations(range(64), 2):
        delta = abs(coordinates[i] - coordinates[j])
        same = (coordinates[i, 0] < 2) == (coordinates[j, 0] < 2)
        if delta.max() > 2:
            kind = PAIR_LONG_SAME if same else PAIR_LONG_DIFFERENT
        elif delta.max() <= 1 or (delta.max() == 2 and delta.sum() == 2):
            kind = PAIR_LOCAL_SAME if same else PAIR_LOCAL_DIFFERENT
        else:
            continue
        rows.append((i, j))
        types.append(kind)
        kinds.append(int(kind == PAIR_LOCAL_DIFFERENT and (i + j) % 2 == 0))
        cores.append(coordinates[i, 1] < 2 and coordinates[j, 1] < 2)
    types = torch.tensor(types)
    target = ((types == PAIR_LOCAL_SAME) | (types == PAIR_LONG_SAME)).float()
    n = len(rows)
    return ConsensusPairBatch(
        batch_index=torch.zeros(n, dtype=torch.long), index_i=torch.tensor([p[0] for p in rows]),
        index_j=torch.tensor([p[1] for p in rows]), relation_a=target, relation_b=target.clone(),
        source_target=target.clone(), source_confidence=torch.ones(n), core_pair_mask=torch.tensor(cores).float(),
        visibility_weight=torch.ones(n), visible_endpoint_count=torch.full((n,), 2),
        pair_type=types, spatial_shape=shape, statistics=[{}], local_different_kind=torch.tensor(kinds),
    )


def expect_failure(operation):
    try:
        operation()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("Expected an invalid experiment/proposal to fail")


def main():
    configs = [experiment_config(mode, 2026).as_serializable_dict() for mode in MODES]
    for config in configs:
        config.pop("core_ablation_mode")
        config.pop("training_mode")
    assert all(config == configs[0] for config in configs)
    cfg = experiment_config("random_matched", 2026)
    for updates in ({"seed_core_only": True}, {"boundary_core_only": False},
                    {"relation_ablation_mode": "local"}, {"supervision_mode": "pseudo_a"}):
        expect_failure(lambda: cfg.with_updates(**updates))
    candidate = toy_pool()
    foreground = torch.ones(1, *candidate.spatial_shape, dtype=torch.bool)
    original_core = candidate.core_pair_mask.clone()
    rng_state = torch.get_rng_state().clone()
    results = {mode: select_relations(candidate, experiment_config(mode, 2026), ["toy"], foreground, 1)
               for mode in MODES}
    assert torch.equal(rng_state, torch.get_rng_state())
    strict, full, random = (results[m] for m in MODES)
    assert len(full) == len(candidate)
    assert int(strict.core_pair_mask.sum()) == len(strict) == len(random)
    assert len(random) < len(full) and (random.core_pair_mask == 0).any()
    assert strict.statistics[0]["selected_counts"] == random.statistics[0]["selected_counts"]
    assert all(n > 0 for n in strict.statistics[0]["selected_counts"].values())
    assert len({r.statistics[0]["candidate_pool_sha256"] for r in results.values()}) == 1
    assert torch.equal(candidate.core_pair_mask, original_core)
    # Keep the genuine core flags on every selected pair; never relabel noncore as core.
    core_lookup = {(int(i), int(j)): int(c) for i, j, c in zip(candidate.index_i, candidate.index_j, original_core)}
    for result in results.values():
        assert all(core_lookup[int(i), int(j)] == int(c) for i, j, c in
                   zip(result.index_i, result.index_j, result.core_pair_mask))
        loss = ConsensusLossComputer(experiment_config(result.statistics[0]["mode"], 2026))
        logits, cosine = torch.zeros(len(result), requires_grad=True), torch.zeros(len(result), requires_grad=True)
        seed, *_ = loss._consensus_seed_loss(1, logits, cosine, result)
        separation, *_ = loss._embedding_separation_loss(cosine, result)
        (seed + 0.2 * separation).backward()
        assert torch.isfinite(logits.grad).all() and (logits.grad != 0).all()
        assert torch.isfinite(cosine.grad).all()
    again = select_relations(candidate, cfg, ["toy"], foreground, 1)
    next_epoch = select_relations(candidate, cfg, ["toy"], foreground, 2)
    next_seed = select_relations(candidate, experiment_config("random_matched", 2027), ["toy"], foreground, 1)
    key = "selected_pairs_sha256"
    assert again.statistics[0][key] == random.statistics[0][key]
    assert next_epoch.statistics[0][key] != random.statistics[0][key]
    assert next_seed.statistics[0][key] != random.statistics[0][key]
    # A missing core class stays empty in both matched arms, without filling it from another class.
    cores = original_core.clone()
    cores[candidate.pair_type == PAIR_LONG_DIFFERENT] = 0
    sparse_core = replace(candidate, core_pair_mask=cores)
    for mode in ("strict_core", "random_matched"):
        result = select_relations(sparse_core, experiment_config(mode, 2026), ["toy"], foreground, 1)
        assert result.statistics[0]["selected_counts"]["long_different"] == 0
        assert len(result) == int(cores.sum())
    # No silent boundary-only fallback, unknown pair classes, conflicts or background endpoints.
    for mode in MODES:
        expect_failure(lambda: select_relations(replace(candidate, core_pair_mask=torch.zeros_like(cores)),
                       experiment_config(mode, 2026), ["toy"], foreground, 1))
    expect_failure(lambda: select_relations(replace(candidate, pair_type=torch.full_like(candidate.pair_type, -1)),
                   cfg, ["toy"], foreground, 1))
    expect_failure(lambda: select_relations(replace(candidate, relation_b=1 - candidate.relation_a),
                   cfg, ["toy"], foreground, 1))
    expect_failure(lambda: select_relations(candidate, cfg, ["toy"], torch.zeros_like(foreground), 1))
    print("PASS: identical configs/pools, exact five-class counts, deterministic no-replacement draws, genuine core flags, all selected/noncore gradients, zero-class and invalid-input guards")


if __name__ == "__main__":
    main()

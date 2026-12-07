"""Paired relation-scale experiments; no test-set evaluation or automatic resume."""
from __future__ import annotations

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

from consensus_config import CFG, SEED_PAIR_BUDGET
from consensus_sampler import ConsensusPairSampler
from consensus_pair_batch import ConsensusPairBatch, LOCAL_DIFFERENT_CROSSING
from dsr_pair_sampler import (
    PAIR_LOCAL_SAME, PAIR_LOCAL_DIFFERENT, PAIR_LONG_SAME, PAIR_LONG_DIFFERENT,
)

MODES = ("full", "local", "local_long_same", "local_long_different", "local_same")
DEFAULT_MODES = tuple(mode for mode in MODES if mode != "full")


def experiment_config(mode, seed):
    """All arms share the same training, inference and candidate proposal config."""
    return CFG.with_updates(
        relation_ablation_mode=mode, random_seed=seed,
        seed_hard_same_weight=0.125, lambda_separation=0.20,
        lambda_boundary=0.75,
        inference_pca_merge_max_normal_angle_degrees=25.0,
        inference_pca_merge_max_centroid_normal_projection=3.0,
    )


def select_relations(candidate, mode, sample_ids, foreground, budget=SEED_PAIR_BUDGET):
    """Match actual budgets per sample, without duplicate padding or cap relaxation.

    A common proposal pool is generated for every arm. Negative quota is limited
    by the scarcer local pool: two local negatives replace one local + one long.
    This matches signs across arms, not necessarily the nominal 5:1 on each body.
    The positive-only arm necessarily has a different sign ratio.
    """
    if mode not in MODES:
        raise ValueError(mode)
    indices, statistics = [], []
    for b, sample_id in enumerate(sample_ids):
        pool = {
            t: torch.where((candidate.batch_index == b) & (candidate.pair_type == t))[0]
            for t in (PAIR_LOCAL_SAME, PAIR_LOCAL_DIFFERENT, PAIR_LONG_SAME, PAIR_LONG_DIFFERENT)
        }
        # Preserve crossing/ordinary proportions when taking half of the local
        # negative proposal; avoid a prefix consisting entirely of crossing pairs.
        def take(t, n):
            p = pool[t]
            if n > len(p):
                raise RuntimeError(f"{sample_id}: type={t} needs {n}, has {len(p)}; no silent refill")
            if not n:
                return p[:0]
            if t == PAIR_LOCAL_DIFFERENT:
                return p[torch.arange(n) * len(p) // n]
            return p[:n]

        k = min(1024, len(pool[PAIR_LOCAL_DIFFERENT]) // 2, len(pool[PAIR_LONG_DIFFERENT]))
        positive = budget - 2 * k
        long_positive = min(6144, len(pool[PAIR_LONG_SAME]), positive)
        # Every arm must be feasible, including positive-only. This makes pool
        # insufficiency a shared failure instead of silently changing one arm.
        if len(pool[PAIR_LOCAL_SAME]) < budget:
            raise RuntimeError(f"{sample_id}: only {len(pool[PAIR_LOCAL_SAME])} unique local positives, need {budget}")
        use_pos = mode in ("full", "local_long_same")
        use_neg = mode in ("full", "local_long_different")
        only_pos = mode == "local_same"
        counts = {
            PAIR_LOCAL_SAME: budget if only_pos else positive - (long_positive if use_pos else 0),
            PAIR_LONG_SAME: long_positive if use_pos else 0,
            PAIR_LOCAL_DIFFERENT: 0 if only_pos else (k if use_neg else 2 * k),
            PAIR_LONG_DIFFERENT: k if use_neg else 0,
        }
        selected = torch.cat([take(t, n) for t, n in counts.items()])
        assert len(selected) == budget
        pairs = torch.stack((candidate.index_i[selected], candidate.index_j[selected]), dim=1)
        assert len(torch.unique(pairs.sort(dim=1).values, dim=0)) == budget
        coords_i = np.column_stack(np.unravel_index(pairs[:, 0].numpy(), candidate.spatial_shape))
        coords_j = np.column_stack(np.unravel_index(pairs[:, 1].numpy(), candidate.spatial_shape))
        delta = np.abs(coords_i - coords_j)
        is_long = np.isin(candidate.pair_type[selected].numpy(), (PAIR_LONG_SAME, PAIR_LONG_DIFFERENT))
        is_graph_edge = (delta.max(axis=1) <= 1) | ((delta.max(axis=1) == 2) & (delta.sum(axis=1) == 2))
        if not np.all(np.where(is_long, delta.max(axis=1) > 2, is_graph_edge)):
            raise RuntimeError(f"{sample_id}: relation spatial-domain mismatch")
        expected_same = (candidate.pair_type[selected] == PAIR_LOCAL_SAME) | (candidate.pair_type[selected] == PAIR_LONG_SAME)
        assert torch.equal(candidate.source_target[selected] > 0.5, expected_same)
        endpoints, reuse = torch.unique(torch.cat((candidate.index_i[selected], candidate.index_j[selected])), return_counts=True)
        coordinates = np.column_stack(np.unravel_index(endpoints.numpy(), candidate.spatial_shape))
        # Same spatial-bin diagnostic used across all new arms.
        bins = np.unique(coordinates // 8, axis=0).shape[0]
        mask = foreground[b].reshape(-1).bool()
        all_coords = np.column_stack(np.unravel_index(torch.where(mask)[0].numpy(), candidate.spatial_shape))
        all_bins = np.unique(all_coords // 8, axis=0).shape[0]
        crossing = int(((candidate.pair_type[selected] == PAIR_LOCAL_DIFFERENT) &
                        (candidate.local_different_kind[selected] == LOCAL_DIFFERENT_CROSSING)).sum())
        statistics.append({
            "sample_id": str(sample_id), "mode": mode,
            "total_pairs": budget, "configured_seed_pair_budget": budget,
            "sampled_same_pairs": counts[PAIR_LOCAL_SAME] + counts[PAIR_LONG_SAME],
            "sampled_different_pairs": counts[PAIR_LOCAL_DIFFERENT] + counts[PAIR_LONG_DIFFERENT],
            "sampled_core_pairs": int(candidate.core_pair_mask[selected].sum()),
            "sampled_noncore_pairs": 0,
            "local_same_pairs_added": counts[PAIR_LOCAL_SAME],
            "local_different_pairs_added": counts[PAIR_LOCAL_DIFFERENT],
            "long_same_pairs_added": counts[PAIR_LONG_SAME], "long_different": counts[PAIR_LONG_DIFFERENT],
            "crossing_negative_pairs_added": crossing,
            "ordinary_negative_pairs_added": counts[PAIR_LOCAL_DIFFERENT] - crossing,
            "unique_pair_endpoints": len(endpoints),
            "endpoint_coverage_fraction": len(endpoints) / max(int(mask.sum()), 1),
            "spatial_bin_coverage_fraction": bins / max(all_bins, 1),
            "maximum_endpoint_reuse": int(reuse.max()),
            "both_visible_pair_fraction": float((candidate.visible_endpoint_count[selected] == 2).float().mean()),
            "one_visible_pair_fraction": float((candidate.visible_endpoint_count[selected] == 1).float().mean()),
            "none_visible_pair_fraction": float((candidate.visible_endpoint_count[selected] == 0).float().mean()),
            "matched_negative_quota": 2 * k, "nominal_negative_shortfall": 2048 - 2 * k,
            "matched_long_positive_quota": long_positive,
            "candidate_local_negative_count": len(pool[PAIR_LOCAL_DIFFERENT]),
        })
        indices.append(selected)
    selected = torch.cat(indices)
    values = {}
    for field in fields(candidate):
        value = getattr(candidate, field.name)
        values[field.name] = value[selected] if isinstance(value, torch.Tensor) else value
    values["statistics"] = statistics
    result = ConsensusPairBatch(**values)
    result.validate()
    return result


class MatchedRelationSampler:
    def __init__(self, config, topology_store):
        self.config = config
        # Internal proposal budgets are larger than training budgets. Never used
        # as trainer config; every arm ultimately accepts exactly 12,288 pairs.
        proposal = replace(
            config, fixed_local_pair_count=14336,
            fixed_local_different_pair_count=2048,
            fixed_long_same_pair_count=6144, fixed_long_different_pair_count=1024,
            base=replace(config.base, consensus_boundary_pair_count=0,
                         crossing_consensus_boundary_pair_count=0,
                         small_group_seed_budget_fraction=0.0),
        )
        self.proposal = ConsensusPairSampler(proposal, topology_store)

    def __call__(self, batch, epoch):
        candidate = self.proposal(batch, epoch)
        return select_relations(candidate, self.config.relation_ablation_mode,
                                batch["sample_id"], batch["foreground_mask"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "smoke", "train"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(DEFAULT_MODES),
                        help="默认仅运行四组消融；full仅在显式指定时运行")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--prefix", default="relation_scale_v1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="preflight: 0 checks all training bodies")
    parser.add_argument("--audit-output", type=Path, help="preflight: create a new JSONL report")
    parser.add_argument("--resume", type=Path, help="train: resume one mode/seed with matching configuration")
    args = parser.parse_args()
    if args.resume and (args.command != "train" or len(args.modes) != 1 or len(args.seeds) != 1):
        parser.error("--resume requires train with exactly one --modes value and one --seeds value")
    from consensus_train import ConsensusTrainer, _make_run_directory
    from consensus_supervision import SupervisionTopologyStore, prepare_supervision_batch
    from consensus_augment import build_augmentor
    from c2r_data import build_c2r_dataloader, validate_split_contract
    from c2r_graph_cache import validate_graph_topology_cache

    if args.command == "plan":
        for seed in args.seeds:
            for mode in args.modes:
                config = experiment_config(mode, seed)
                print(json.dumps({"mode": mode, "seed": seed, "epochs": config.max_epochs,
                    "early_stopping_patience_epochs": config.early_stopping_patience_epochs,
                    "validation_interval": config.validation_interval,
                    "selection_primary_tolerance": config.selection_primary_tolerance,
                    "run": str(_make_run_directory(config, f"{args.prefix}_{mode}_s{seed}")),
                    "budget": SEED_PAIR_BUDGET, "pca": [25, 3],
                    "negative_policy": "paired availability; positive-only exception"}))
        return

    if args.command == "preflight":
        config = experiment_config(args.modes[0], args.seeds[0])
        validate_split_contract(config)
        store = SupervisionTopologyStore(config)
        sampler = MatchedRelationSampler(config, store)
        augment = build_augmentor(config)
        shortfalls, checked = 0, 0
        report = args.audit_output.open("x", encoding="utf-8") if args.audit_output else None
        for batch in build_c2r_dataloader("train", config, shuffle=False):
            batch = augment(prepare_supervision_batch(batch, "consensus"), 1)
            candidate = sampler.proposal(batch, 1)
            rows = []
            for mode in args.modes:
                result = select_relations(candidate, mode, batch["sample_id"], batch["foreground_mask"])
                rows.append(result.statistics[0])
            assert len({(r["sampled_same_pairs"], r["sampled_different_pairs"])
                        for r in rows if r["mode"] != "local_same"}) <= 1
            shortfalls += int(rows[0]["nominal_negative_shortfall"] > 0)
            line = json.dumps(rows, ensure_ascii=False)
            if report:
                report.write(line + "\n")
                report.flush()
            else:
                print(line, flush=True)
            checked += 1
            if args.limit and checked >= args.limit:
                break
        print(f"PASS: {checked} training bodies; {shortfalls} below nominal negative quota")
        if report:
            report.close()
        return

    if args.command == "smoke":
        for mode in args.modes:
            config = experiment_config(mode, args.seeds[0])
            trainer = ConsensusTrainer(config, device=torch.device(args.device))
            batch = next(iter(build_c2r_dataloader("train", config, shuffle=False)))
            loss = trainer.train_batch(batch, 1)
            assert torch.isfinite(loss.total)
            if mode == "local_same":
                assert float(loss.components["separation"]) == 0
                assert float(loss.diagnostics["sampled_different_pairs"]) == 0
            print(mode, float(loss.total), float(loss.diagnostics["sampled_same_pairs"]),
                  float(loss.diagnostics["sampled_different_pairs"]), flush=True)
            del trainer, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return

    for seed in args.seeds:
        for mode in args.modes:
            config = experiment_config(mode, seed)
            validate_split_contract(config)
            if config.use_graph_topology_cache:
                validate_graph_topology_cache(config)
            run = args.resume.resolve().parent if args.resume else _make_run_directory(config, f"{args.prefix}_{mode}_s{seed}")
            if not args.resume and run.exists() and any(run.iterdir()):
                raise FileExistsError(f"Refusing to overwrite existing run: {run}")
            trainer = ConsensusTrainer(config, run, torch.device(args.device))
            if args.resume:
                trainer.resume(args.resume)
            print(trainer.fit(test_after_training=False), flush=True)


if __name__ == "__main__":
    main()

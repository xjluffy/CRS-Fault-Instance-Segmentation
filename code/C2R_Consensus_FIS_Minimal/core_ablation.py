"""Core screening controls on a shared, finite A/B-agreement proposal pool."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from consensus_config import CFG
from consensus_losses import ConsensusLossComputer
from consensus_pair_batch import ConsensusPairBatch
from consensus_sampler import ConsensusPairSampler
from dsr_pair_sampler import PAIR_LOCAL_SAME, PAIR_LONG_SAME, PAIR_LONG_DIFFERENT


MODES = ("strict_core", "ab_agreement", "random_matched")


def experiment_config(mode, seed):
    """Only the selection rule differs between arms at the same seed."""
    if mode not in MODES:
        raise ValueError(mode)
    return CFG.with_updates(
        core_ablation_mode=mode, random_seed=seed,
        supervision_mode="consensus", relation_ablation_mode="legacy",
        seed_core_only=False, boundary_core_only=True,
        seed_hard_same_weight=0.125, lambda_separation=0.20, lambda_boundary=0.75,
        inference_pca_merge_max_normal_angle_degrees=25.0,
        inference_pca_merge_max_centroid_normal_projection=3.0,
        consensus_boundary_pair_count=0, crossing_consensus_boundary_pair_count=0,
        small_group_seed_budget_fraction=0.0,
    )


def _fingerprint(pairs, positions):
    values = torch.stack((pairs.index_i[positions], pairs.index_j[positions],
                          pairs.pair_type[positions], pairs.local_different_kind[positions],
                          pairs.core_pair_mask[positions].long()), dim=1)
    return hashlib.sha256(values.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def select_relations(candidate, config, sample_ids, foreground, epoch):
    """Filter or draw without replacement, matching each of the five loss classes.

    The reference count is the actual strict-core subset of this same proposal,
    per volume and epoch. It is NOT the nominal 12,288 or the number of all
    combinatorially possible core pairs. Core/noncore identity is never falsified.
    """
    if config.core_ablation_mode not in MODES or config.seed_core_only:
        raise ValueError("Use experiment_config() for core controls")
    candidate.validate()
    masks = ConsensusLossComputer(config)._seed_class_masks(candidate)
    if not bool((sum(mask.long() for mask in masks.values()) == 1).all()):
        raise RuntimeError("Proposal must contain only the five A/B-agreement loss classes")
    if len(sample_ids) != foreground.shape[0]:
        raise ValueError("Sample IDs and foreground batch size differ")
    if len(candidate) and (int(candidate.batch_index.min()) < 0
                           or int(candidate.batch_index.max()) >= len(sample_ids)):
        raise ValueError("Proposal batch index out of range")
    selected_batches, statistics = [], []
    for b, sample_id in enumerate(sample_ids):
        positions = torch.where(candidate.batch_index == b)[0]
        endpoints = torch.stack((candidate.index_i[positions], candidate.index_j[positions]), dim=1)
        if len(torch.unique(endpoints.sort(dim=1).values, dim=0)) != len(positions):
            raise RuntimeError(f"{sample_id}: duplicate proposal pairs")
        coords_i = np.column_stack(np.unravel_index(endpoints[:, 0].numpy(), candidate.spatial_shape))
        coords_j = np.column_stack(np.unravel_index(endpoints[:, 1].numpy(), candidate.spatial_shape))
        delta = np.abs(coords_i - coords_j)
        is_long = ((candidate.pair_type[positions] == PAIR_LONG_SAME)
                   | (candidate.pair_type[positions] == PAIR_LONG_DIFFERENT)).numpy()
        local = (delta.max(axis=1) <= 1) | ((delta.max(axis=1) == 2) & (delta.sum(axis=1) == 2))
        if not np.all(np.where(is_long, delta.max(axis=1) > 2, local)):
            raise RuntimeError(f"{sample_id}: proposal contains an invalid spatial relation")
        foreground_flat = foreground[b].reshape(-1).bool()
        if not bool(foreground_flat[endpoints].all()):
            raise RuntimeError(f"{sample_id}: proposal endpoint outside foreground")

        # Local RNG: subset selection must not disturb network/dropout/shuffle RNG.
        seed_text = f"core_control_v1|{config.random_seed}|{epoch}|{sample_id}"
        seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        chosen, pool_counts, reference_counts = [], {}, {}
        for name, mask in masks.items():
            pool = positions[mask[positions]]
            core = pool[candidate.core_pair_mask[pool] > 0.5]
            pool_counts[name], reference_counts[name] = len(pool), len(core)
            if config.core_ablation_mode == "strict_core":
                selected = core
            elif config.core_ablation_mode == "ab_agreement":
                selected = pool
            else:
                selected = pool[torch.from_numpy(rng.choice(len(pool), len(core), replace=False))]
            chosen.append(selected)
        if not sum(reference_counts.values()):
            raise RuntimeError(f"{sample_id}: empty strict-core reference; do not silently substitute boundary-only training")
        selected = torch.cat(chosen).sort().values
        counts = {name: int(mask[selected].sum()) for name, mask in masks.items()}
        if config.core_ablation_mode != "ab_agreement" and counts != reference_counts:
            raise RuntimeError(f"{sample_id}: five-class count matching failed")
        same = (candidate.pair_type[selected] == PAIR_LOCAL_SAME) | (candidate.pair_type[selected] == PAIR_LONG_SAME)
        if not torch.equal(candidate.source_target[selected] > 0.5, same):
            raise RuntimeError(f"{sample_id}: relation target/sign mismatch")
        unique_endpoints, reuse = torch.unique(
            torch.cat((candidate.index_i[selected], candidate.index_j[selected])), return_counts=True)
        coordinates = np.column_stack(np.unravel_index(unique_endpoints.numpy(), candidate.spatial_shape))
        all_coordinates = np.column_stack(np.unravel_index(torch.where(foreground_flat)[0].numpy(), candidate.spatial_shape))
        core_count = int((candidate.core_pair_mask[selected] > 0.5).sum())
        statistics.append({
            "sample_id": str(sample_id), "mode": config.core_ablation_mode,
            "seed": config.random_seed, "epoch": int(epoch),
            "candidate_pool_sha256": _fingerprint(candidate, positions),
            "selected_pairs_sha256": _fingerprint(candidate, selected),
            "candidate_counts": pool_counts, "reference_core_counts": reference_counts,
            "selected_counts": counts, "candidate_total": len(positions),
            "reference_core_total": sum(reference_counts.values()), "total_pairs": len(selected),
            "configured_seed_pair_budget": config.seed_pair_count(epoch),
            "sampled_core_pairs": core_count, "sampled_noncore_pairs": len(selected) - core_count,
            "sampled_same_pairs": int(same.sum()), "sampled_different_pairs": int((~same).sum()),
            "local_same_pairs_added": counts["local_same"],
            "long_same_pairs_added": counts["long_same"], "long_different": counts["long_different"],
            "local_different_pairs_added": counts["local_crossing_different"] + counts["local_ordinary_different"],
            "crossing_negative_pairs_added": counts["local_crossing_different"],
            "ordinary_negative_pairs_added": counts["local_ordinary_different"],
            "crossing_negative_candidates": pool_counts["local_crossing_different"],
            "ordinary_negative_candidates": pool_counts["local_ordinary_different"],
            "unique_endpoints": len(unique_endpoints),
            "endpoint_coverage_fraction": len(unique_endpoints) / max(int(foreground_flat.sum()), 1),
            "spatial_bin_coverage_fraction": np.unique(coordinates // 8, axis=0).shape[0] / max(np.unique(all_coordinates // 8, axis=0).shape[0], 1),
            "maximum_endpoint_reuse": int(reuse.max()),
            "both_visible_pair_fraction": float((candidate.visible_endpoint_count[selected] == 2).float().mean()),
            "one_visible_pair_fraction": float((candidate.visible_endpoint_count[selected] == 1).float().mean()),
            "none_visible_pair_fraction": float((candidate.visible_endpoint_count[selected] == 0).float().mean()),
        })
        selected_batches.append(selected)
    selected = torch.cat(selected_batches)
    values = {field.name: (getattr(candidate, field.name)[selected]
                          if isinstance(getattr(candidate, field.name), torch.Tensor)
                          else getattr(candidate, field.name)) for field in fields(candidate)}
    values["statistics"] = statistics
    result = ConsensusPairBatch(**values)
    result.validate()
    return result


class CoreControlSampler:
    def __init__(self, config, topology_store):
        self.config = config
        # All arms propose identical pairs without a core gate; selection happens
        # afterwards. Existing geometry priorities/caps are shared by all arms.
        self.proposal = ConsensusPairSampler(config, topology_store)

    def __call__(self, batch, epoch):
        candidate = self.proposal(batch, epoch)
        return select_relations(candidate, self.config, batch["sample_id"],
                                batch["foreground_mask"], epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "smoke", "train"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026])
    parser.add_argument("--prefix", default="core_controls_v1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", nargs="+", type=int, default=[1], help="preflight/smoke epochs only")
    parser.add_argument("--limit", type=int, default=0, help="preflight: 0 checks all training bodies")
    parser.add_argument("--audit-output", type=Path, help="preflight: new JSONL report, refuses overwrite")
    parser.add_argument("--resume", type=Path, help="train: resume exactly one mode and seed")
    args = parser.parse_args()
    if args.limit < 0 or any(not 1 <= e <= CFG.max_epochs for e in args.epochs):
        parser.error("--limit must be nonnegative; --epochs must be within 1..100")
    if len(set(args.modes)) != len(args.modes) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate modes/seeds are not allowed")
    if args.resume and (args.command != "train" or len(args.modes) != 1 or len(args.seeds) != 1):
        parser.error("--resume requires train with exactly one mode and one seed")
    from consensus_train import ConsensusTrainer, _make_run_directory
    from consensus_supervision import SupervisionTopologyStore
    from consensus_augment import build_augmentor
    from c2r_data import build_c2r_dataloader, validate_split_contract
    from c2r_graph_cache import validate_graph_topology_cache

    if args.command == "plan":
        for seed in args.seeds:
            for mode in args.modes:
                config = experiment_config(mode, seed)
                print(json.dumps({"mode": mode, "seed": seed,
                    "run": str(_make_run_directory(config, f"{args.prefix}_{mode}_s{seed}")),
                    "max_epochs": config.max_epochs, "early_stop_patience": config.early_stopping_patience_epochs,
                    "proposal_budget": config.seed_pair_count(1), "pca": [25, 3],
                    "selection": "shared finite proposal; strict/random match five actual class counts",
                    "boundary": "same strict-core boundary supervision in all arms",
                    "test_after_training": False}, ensure_ascii=False), flush=True)
        return

    validate_split_contract(experiment_config(args.modes[0], args.seeds[0]))
    if args.command == "preflight":
        report = args.audit_output.open("x", encoding="utf-8") if args.audit_output else None
        checked = 0
        try:
            for seed in args.seeds:
                configs = {m: experiment_config(m, seed) for m in MODES}
                config = configs["ab_agreement"]
                sampler = CoreControlSampler(config, SupervisionTopologyStore(config))
                augment = build_augmentor(config)
                for epoch in args.epochs:
                    for number, batch in enumerate(build_c2r_dataloader("train", config, shuffle=False), 1):
                        augmented = augment(batch, epoch)
                        candidate = sampler.proposal(augmented, epoch)
                        rows = []
                        for mode in MODES:
                            result = select_relations(candidate, configs[mode], augmented["sample_id"],
                                                      augmented["foreground_mask"], epoch)
                            rows.extend(result.statistics)
                        for sample_id in batch["sample_id"]:
                            sample_rows = {r["mode"]: r for r in rows if r["sample_id"] == sample_id}
                            assert sample_rows["strict_core"]["selected_counts"] == sample_rows["random_matched"]["selected_counts"]
                            assert len({r["candidate_pool_sha256"] for r in sample_rows.values()}) == 1
                        line = json.dumps(rows, ensure_ascii=False)
                        if report:
                            report.write(line + "\n")
                            report.flush()
                        else:
                            print(line, flush=True)
                        checked += len(batch["sample_id"])
                        if report and number % 20 == 0:
                            print(f"Checked seed={seed}, epoch={epoch}: {number} bodies", flush=True)
                        if args.limit and number >= args.limit:
                            break
            print(f"PASS: {checked} sample/epoch/seed combinations; all three arms verified", flush=True)
        finally:
            if report:
                report.close()
        return

    if args.command == "smoke":
        for seed in args.seeds:
            for mode in args.modes:
                config = experiment_config(mode, seed)
                trainer = ConsensusTrainer(config, device=torch.device(args.device))
                batch = next(iter(build_c2r_dataloader("train", config, shuffle=False)))
                for epoch in args.epochs:
                    loss = trainer.train_batch(batch, epoch)
                    if not bool(torch.isfinite(loss.total)):
                        raise RuntimeError(f"{mode}: nonfinite training loss")
                    print(json.dumps({"mode": mode, "seed": seed, "epoch": epoch,
                        "loss": float(loss.total),
                        "same": float(loss.diagnostics["sampled_same_pairs"]),
                        "different": float(loss.diagnostics["sampled_different_pairs"]),
                        "noncore": float(loss.diagnostics["sampled_noncore_pairs"])}, ensure_ascii=False), flush=True)
                del trainer, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return

    # Check every output path before beginning a potentially long experiment set.
    runs = []
    for seed in args.seeds:
        for mode in args.modes:
            config = experiment_config(mode, seed)
            run = args.resume.resolve().parent if args.resume else _make_run_directory(config, f"{args.prefix}_{mode}_s{seed}")
            if not args.resume and run.exists() and any(run.iterdir()):
                raise FileExistsError(f"Refusing to overwrite existing run: {run}")
            runs.append((config, run))
    if runs[0][0].use_graph_topology_cache:
        validate_graph_topology_cache(runs[0][0])
    for config, run in runs:
        trainer = ConsensusTrainer(config, run, torch.device(args.device))
        if args.resume:
            trainer.resume(args.resume)
        print(trainer.fit(test_after_training=False), flush=True)
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

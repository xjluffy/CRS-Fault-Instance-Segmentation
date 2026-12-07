"""Matched 2x2 experiment for positive and negative relation distance."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

from consensus_config import CFG, SEED_PAIR_BUDGET
from consensus_losses import ConsensusLossComputer
from consensus_pair_batch import ConsensusPairBatch, LOCAL_DIFFERENT_CROSSING
from consensus_sampler import ConsensusPairSampler
from dsr_pair_sampler import (
    PAIR_LOCAL_SAME, PAIR_LOCAL_DIFFERENT, PAIR_LONG_SAME, PAIR_LONG_DIFFERENT,
)

ARMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
PROTOCOL = "paired_distance_v1"
FIXED_POSITIVES = 4096
FIXED_NEGATIVES = 1024
POSITIVE_SWAP = 6144
NEGATIVE_SWAP = 1024


def configuration(seed):
    # Disable early stopping so every arm reaches the same predeclared epoch.
    return CFG.with_updates(random_seed=seed, early_stopping_patience_epochs=0,
                            seed_hard_same_weight=.125, lambda_separation=.20,
                            lambda_boundary=.75,
                            inference_pca_merge_max_normal_angle_degrees=25.0,
                            inference_pca_merge_max_centroid_normal_projection=3.0)


def matched_options(local, distant, group_keys, quota, rng):
    """Pair candidate indices within the same consensus group or group pair."""
    available = defaultdict(list)
    for index in distant:
        available[group_keys[index]].append(index)
    choices = []
    for index in local:
        matches = available.get(group_keys[index])
        if matches:
            choices.append((index, matches.pop()))
    if not choices:
        return [], []
    selected = rng.permutation(len(choices))[:quota]
    return ([int(choices[i][0]) for i in selected], [int(choices[i][1]) for i in selected])


class DistanceLoss(ConsensusLossComputer):
    """Use the same soft targets, normalization and hard mining across scales."""

    def _consensus_seed_loss(self, epoch, logits, cosine, pairs):
        pooled = pairs.pair_type.clone()
        pooled[pooled == PAIR_LONG_SAME] = PAIR_LOCAL_SAME
        pooled[pooled == PAIR_LONG_DIFFERENT] = PAIR_LOCAL_DIFFERENT
        # Distant negatives are ordinary. Keep the original sparse batch for
        # crossing separation, spatial diagnostics and actual distance counts.
        ordinary = pairs.local_different_kind.clone()
        ordinary[pairs.pair_type == PAIR_LONG_DIFFERENT] = 0
        return super()._consensus_seed_loss(
            epoch, logits, cosine, replace(pairs, pair_type=pooled, local_different_kind=ordinary)
        )


class DistanceSampler:
    def __init__(self, config, topology_store, arm, audit=None):
        self.arm = arm
        self.seed = config.random_seed
        self.audit = audit
        # The larger proposal is shared across arms and is never trained on.
        proposal_config = replace(
            config, fixed_local_pair_count=16384,
            fixed_local_different_pair_count=3072,
            fixed_long_same_pair_count=12288, fixed_long_different_pair_count=4096,
            base=replace(config.base, consensus_boundary_pair_count=0,
                         crossing_consensus_boundary_pair_count=0,
                         small_group_seed_budget_fraction=0.0),
        )
        self.proposal = ConsensusPairSampler(proposal_config, topology_store)

    def make_plan(self, batch, epoch):
        if len(batch["sample_id"]) != 1:
            raise ValueError("Distance factorial requires batch_size=1")
        sample = str(batch["sample_id"][0])
        candidate = self.proposal(batch, epoch)
        stats = candidate.statistics[0]
        xyz = np.column_stack(np.unravel_index(
            np.concatenate((candidate.index_i.numpy(), candidate.index_j.numpy())),
            candidate.spatial_shape,
        ))
        size = len(candidate)
        offsets = np.abs(xyz[:size] - xyz[size:])
        distance = offsets.max(axis=1)
        local = (distance <= 1) | ((distance == 2) & (offsets.sum(axis=1) == 2))
        kinds = candidate.pair_type.numpy()
        long = np.isin(kinds, (PAIR_LONG_SAME, PAIR_LONG_DIFFERENT))
        if not np.all(np.where(long, distance > 2, local)):
            raise RuntimeError(f"{sample}: invalid local32/long-range proposal")
        coordinates = np.stack((candidate.index_i.numpy(), candidate.index_j.numpy()), axis=1)
        labels_a = batch["pseudo_a"][0].numpy().ravel()
        labels_b = batch["pseudo_b"][0].numpy().ravel()
        def group(index):
            return (int(labels_a[index]), int(labels_b[index]))

        keys = [tuple(sorted((group(i), group(j)))) for i, j in coordinates]
        semantics = np.array([left == right for left, right in keys])
        assert np.array_equal(semantics, np.isin(kinds, (PAIR_LOCAL_SAME, PAIR_LONG_SAME)))
        assert candidate.core_pair_mask.bool().all() and (candidate.relation_a == candidate.relation_b).all()

        local_pos = np.flatnonzero(kinds == PAIR_LOCAL_SAME).tolist()
        local_neg = kinds == PAIR_LOCAL_DIFFERENT
        crossing = candidate.local_different_kind.numpy() == LOCAL_DIFFERENT_CROSSING
        crossing_neg = np.flatnonzero(local_neg & crossing).tolist()
        ordinary_neg = np.flatnonzero(local_neg & ~crossing).tolist()
        # In the proposal sampler, priority positives precede ordinary positives.
        priority = int(stats["bottleneck_same_pairs_added"] + stats["boundary_adjacent_same_pairs_added"])
        if priority > FIXED_POSITIVES or len(local_pos) < FIXED_POSITIVES:
            raise RuntimeError(f"{sample}: fixed local-positive quota cannot preserve priority pairs")
        fixed_pos = local_pos[:FIXED_POSITIVES]
        fixed_neg = crossing_neg[:FIXED_NEGATIVES]
        ordinary_fixed = min(FIXED_NEGATIVES - len(fixed_neg), len(ordinary_neg))
        fixed_neg += ordinary_neg[:ordinary_fixed]

        seed = int.from_bytes(hashlib.sha256(f"{self.seed}:{sample}:{epoch}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        neg_local, neg_long = matched_options(
            ordinary_neg[ordinary_fixed:], np.flatnonzero(kinds == PAIR_LONG_DIFFERENT),
            keys, NEGATIVE_SWAP, rng,
        )
        pos_local, pos_long = matched_options(
            local_pos[FIXED_POSITIVES:], np.flatnonzero(kinds == PAIR_LONG_SAME),
            keys, POSITIVE_SWAP, rng,
        )
        positive_count = SEED_PAIR_BUDGET - len(fixed_neg) - len(neg_local)
        used = set(fixed_pos) | set(pos_local)
        supplement = [index for index in local_pos if index not in used]
        gap = positive_count - len(fixed_pos) - len(pos_local)
        if len(supplement) < gap:
            raise RuntimeError(f"{sample}: needs {gap} extra local positives, has {len(supplement)}")
        fixed_pos += supplement[:gap]
        buckets = (fixed_pos, fixed_neg, pos_local, pos_long, neg_local, neg_long)
        audit = dict(
            sample_id=sample, epoch=epoch, fixed_pos=len(fixed_pos), fixed_neg=len(fixed_neg),
            fixed_crossing=min(len(crossing_neg), FIXED_NEGATIVES), priority_pos=priority,
            positive_swaps=len(pos_local), negative_swaps=len(neg_local),
            positive_count=positive_count, negative_count=len(fixed_neg) + len(neg_local),
            distance_means={name: float(distance[ids].mean()) if ids else None
                            for name, ids in zip(("local_pos", "long_pos", "local_neg", "long_neg"),
                                                 (pos_local, pos_long, neg_local, neg_long))},
            bucket_sha256=[hashlib.sha256(coordinates[ids].astype("<i8").tobytes()).hexdigest()
                           for ids in buckets],
        )
        return candidate, buckets, audit

    def select(self, plan, arm):
        candidate, buckets, audit = plan
        fp, fn, pl, pr, nl, nr = buckets
        long_pos, long_neg = ARMS[arm]
        indices = torch.tensor(fp + fn + (pr if long_pos else pl) + (nr if long_neg else nl))
        assert indices.numel() == SEED_PAIR_BUDGET
        pairs = torch.stack((candidate.index_i[indices], candidate.index_j[indices]), dim=1)
        assert len(torch.unique(pairs.sort(dim=1).values, dim=0)) == SEED_PAIR_BUDGET
        local_negative_idx = fn + ([] if long_neg else nl)
        effective = candidate.pair_type[indices]
        positive_count, negative_count = audit["positive_count"], audit["negative_count"]
        stats = dict(
            **audit, arm=arm, total_pairs=SEED_PAIR_BUDGET,
            sampled_same_pairs=positive_count, sampled_different_pairs=negative_count,
            sampled_core_pairs=SEED_PAIR_BUDGET, sampled_noncore_pairs=0,
            nominal_negative_shortfall=2048-negative_count, matched_negative_quota=negative_count,
            matched_long_positive_quota=audit["positive_swaps"],
            local_same_pairs_added=int((effective == PAIR_LOCAL_SAME).sum()),
            long_same_pairs_added=int((effective == PAIR_LONG_SAME).sum()),
            local_different_pairs_added=len(local_negative_idx),
            long_different=int((effective == PAIR_LONG_DIFFERENT).sum()),
            crossing_negative_pairs_added=audit["fixed_crossing"],
            ordinary_negative_pairs_added=len(local_negative_idx)-audit["fixed_crossing"],
            bottleneck_same_pairs_added=candidate.statistics[0]["bottleneck_same_pairs_added"],
            unique_endpoints=int(torch.unique(pairs).numel()),
        )
        values = {field.name: getattr(candidate, field.name)[indices]
                  if isinstance(getattr(candidate, field.name), torch.Tensor)
                  else getattr(candidate, field.name) for field in fields(candidate)}
        values["statistics"] = [stats]
        result = ConsensusPairBatch(**values)
        result.validate()
        return result

    def __call__(self, batch, epoch):
        result = self.select(self.make_plan(batch, epoch), self.arm)
        if self.audit is not None:
            with self.audit.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result.statistics[0]) + "\n")
        return result


def audit_plan(sampler, plan):
    batches = {arm: sampler.select(plan, arm) for arm in ARMS}
    for axis, comparisons in ((0, ("AB", "CD")), (1, ("AC", "BD"))):
        for left, right in comparisons:
            def unchanged(batch):
                positive = batch.source_target > .5
                keep = ~positive if axis == 0 else positive
                return torch.stack((batch.index_i[keep], batch.index_j[keep]))
            assert torch.equal(unchanged(batches[left]), unchanged(batches[right]))
    return plan[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "smoke", "train", "evaluate"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, choices=range(1, 101), default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Limit preflight training bodies or evaluation volumes")
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms must not repeat a group")
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    config = configuration(args.seed)
    from consensus_train import ConsensusTrainer
    from consensus_supervision import SupervisionTopologyStore, prepare_supervision_batch
    from consensus_augment import build_augmentor
    from c2r_data import build_c2r_dataloader, validate_split_contract

    if args.command == "evaluate":
        from distance_factorial_eval import evaluate
        evaluate(args, config)
        return

    if args.command == "preflight":
        validate_split_contract(config)
        if args.output.exists():
            raise FileExistsError(f"Preflight output already exists: {args.output}")
        augment = build_augmentor(config)
        sampler = DistanceSampler(config, SupervisionTopologyStore(config), "A")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for batch in build_c2r_dataloader("train", config, shuffle=False):
            plan = sampler.make_plan(augment(prepare_supervision_batch(batch, "consensus"), 1), 1)
            records.append(audit_plan(sampler, plan))
            if len(records) % 20 == 0:
                print(f"Preflight: {len(records)} volumes", flush=True)
            if args.limit and len(records) >= args.limit:
                break
        summary = {key: dict(min=min(r[key] for r in records), max=max(r[key] for r in records),
                             mean=float(np.mean([r[key] for r in records])),
                             zero=sum(r[key] == 0 for r in records))
                   for key in ("positive_swaps", "negative_swaps", "positive_count", "negative_count")}
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(dict(protocol=PROTOCOL, seed=args.seed, epoch=1, volumes=len(records),
                           summary=summary, records=records), stream, indent=2)
        print(json.dumps(summary), flush=True)
        return

    device = torch.device(args.device)
    if args.command == "train":
        validate_split_contract(config)
    else:
        # This volume has both positive and negative matched candidates.
        smoke_batch = next(
            batch for batch in build_c2r_dataloader("train", config, shuffle=False)
            if batch["sample_id"][0] == "syn_0001"
        )
    for arm in args.arms:
        run = args.output / f"{arm}_s{args.seed}"
        if args.command == "train":
            run.mkdir(parents=True, exist_ok=True)
            if any(run.iterdir()):
                raise FileExistsError(f"Refusing to overwrite run: {run}")
            (run / "distance_protocol.json").write_text(json.dumps(
                dict(protocol=PROTOCOL, arm=arm, seed=args.seed, epochs=args.epochs,
                     fixed_positive=FIXED_POSITIVES, fixed_negative=FIXED_NEGATIVES,
                     positive_swap_cap=POSITIVE_SWAP, negative_swap_cap=NEGATIVE_SWAP),
                indent=2), encoding="utf-8")
        trainer = ConsensusTrainer(config, run if args.command == "train" else None, device)
        trainer.pair_sampler = DistanceSampler(
            config, trainer.graph_topologies, arm,
            run / "distance_pair_audit.jsonl" if args.command == "train" else None,
        )
        trainer.loss_computer = DistanceLoss(config)
        if args.command == "smoke":
            loss = trainer.train_batch(smoke_batch, 1)
            assert torch.isfinite(loss.total)
            print(f"PASS {arm}: loss={float(loss.total):.6f}", flush=True)
            del loss
        else:
            print(arm, trainer.fit(args.epochs, test_after_training=False), flush=True)
        del trainer
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()



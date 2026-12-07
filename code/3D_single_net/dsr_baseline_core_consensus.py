"""BC: full binary -> 3D-UNet3+; Hungarian IoU > .5 core labels -> Lvar+Ldist.

MeanShift is explicitly selected: DSR's mutable default is NOT used.
No boundary head, relation loss, EMA, graph partition, or PCA merging.
"""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dsr_baseline_b1_b2 import (
    BaselineSpec, BaselineTrainer, PaperDiscriminativeLoss,
    TinyEmbeddingNetwork, default_run_name, ensure_fresh_or_resumable,
    experiment_manifest, float_token, load_best_model, print_metrics,
    resolve_best_checkpoint, resolve_device, set_global_seed,
)
from dsr_baseline_simple_fusion import make_fusion_train_loader
from dsr_config import CFG
from dsr_dataset import DSRVolumeDataset, build_dataloader
from dsr_metrics import validation_result_is_better
from dsr_pair_sampler import build_strict_consensus_core_mask
from dsr_postprocess import MeanShiftInstanceClusterer
from dsr_unet3plus_model import DSRUNet3Plus
from dsr_validate import ValidationRunner, write_json_atomic


SPEC = BaselineSpec("BC", "pseudo_ab_hungarian_core", "RANSAC+MC-DBRG, Hungarian IoU > 0.5",
                    "3D-UNet3+ + core instance supervision + pure MeanShift")
HUNGARIAN_SPEC = BaselineSpec(
    "BH", "pseudo_ab_hungarian_no_iou", "RANSAC+MC-DBRG, Hungarian without IoU filtering",
    "3D-UNet3+ + all nonempty Hungarian intersections + pure MeanShift")
CORE_IOU = 0.5
CORE_MAX_EPOCHS = 150
OUTPUT_ROOT = CFG.project_root / "net_result" / "DSR_CORE_CONSENSUS"
HUNGARIAN_OUTPUT_ROOT = CFG.project_root / "net_result" / "DSR_HUNGARIAN_ONLY"
SUPERVISION_MODES = ("strict_core", "hungarian_only")


def _build_matched_instance_label(a, b, foreground, minimum_iou):
    """CPU tensors; IDs identify matched intersections, not connected fragments."""
    mask = build_strict_consensus_core_mask(
        a, b, foreground, minimum_iou=minimum_iou)
    label = torch.zeros_like(a, dtype=torch.long)
    if mask.any():
        _, inverse = torch.unique(torch.stack((a[mask], b[mask]), dim=1),
                                  dim=0, sorted=True, return_inverse=True)
        label[mask] = inverse + 1
    return label, mask


def build_core_instance_label(a, b, foreground):
    # The shared helper retains IoU >= threshold. nextafter implements strict > .5.
    return _build_matched_instance_label(
        a, b, foreground, float(np.nextafter(CORE_IOU, np.inf)))


def build_hungarian_instance_label(a, b, foreground):
    """Keep every nonempty assigned intersection, with no minimum-overlap filter.

    The shared helper requires a positive minimum_iou. The smallest positive
    float excludes only zero-overlap assignments, which contain no label voxels
    anyway. Matching still maximizes total IoU; it is not an overlap union.
    """
    return _build_matched_instance_label(
        a, b, foreground, float(np.nextafter(0.0, np.inf)))


class CoreConsensusTrainDataset(DSRVolumeDataset):
    def __init__(self, supervision_mode="strict_core", **kwargs):
        if supervision_mode not in SUPERVISION_MODES:
            raise ValueError(f"Unknown supervision mode: {supervision_mode}")
        self.supervision_mode = supervision_mode
        self.spec = SPEC if supervision_mode == "strict_core" else HUNGARIAN_SPEC
        self.label_builder = (build_core_instance_label if supervision_mode == "strict_core"
                              else build_hungarian_instance_label)
        super().__init__(split="train", **kwargs)

    def __getitem__(self, index):
        source = super().__getitem__(index)
        label, mask = self.label_builder(
            source["pseudo_a"], source["pseudo_b"], source["foreground_mask"])
        if not mask.any():
            raise ValueError(f"{source['sample_id']}: no supervision under {self.supervision_mode}; refuse zero-supervision training")
        return dict(sample_id=source["sample_id"], split="train", binary=source["binary"],
                    foreground_mask=source["foreground_mask"], pseudo_label=label,
                    pseudo_valid_mask=mask, pseudo_source=self.spec.pseudo_key)


def collect_core_statistics(dataset):
    prefix = "core" if getattr(dataset, "supervision_mode", "strict_core") == "strict_core" else "matched"
    rows = []
    for index in range(len(dataset)):
        item = dataset[index]
        foreground = int(item["foreground_mask"].sum())
        core = int(item["pseudo_valid_mask"].sum())
        rows.append({"sample_id": item["sample_id"], "foreground_voxels": foreground,
                     f"{prefix}_voxels": core, f"{prefix}_fraction": core / max(foreground, 1),
                     f"{prefix}_instances": int(item["pseudo_label"].max()),
                     f"{prefix}_labels_sha256": hashlib.sha256(
                         item["pseudo_label"].numpy().astype("<i4").tobytes()).hexdigest()})
        if (index + 1) % 20 == 0:
            print(f"[{prefix} audit {index + 1}/{len(dataset)}]", flush=True)
    return {"volumes": rows, "train_volumes": len(rows),
            f"mean_{prefix}_fraction": float(np.mean([r[f"{prefix}_fraction"] for r in rows])),
            f"total_{prefix}_fraction": sum(r[f"{prefix}_voxels"] for r in rows) /
                                      max(sum(r["foreground_voxels"] for r in rows), 1),
            "single_instance_volumes": sum(r[f"{prefix}_instances"] == 1 for r in rows)}


def make_clusterer(bandwidth, seed):
    return MeanShiftInstanceClusterer(bandwidth=bandwidth, random_seed=seed,
                                    partition_backend="mean_shift", refinement_enabled=False)


def make_runner(device, bandwidth, seed, output):
    return ValidationRunner(device=device, clusterer=make_clusterer(bandwidth, seed),
                            use_amp=CFG.use_amp, output_directory=output)


def evaluate(checkpoint_path, output, device, split, bandwidth, seed, spec=SPEC):
    model, checkpoint = load_best_model(spec, checkpoint_path, device)
    result = make_runner(device, bandwidth, seed, output).run(
        model=model, dataloader=build_dataloader(split, shuffle=False),
        epoch=int(checkpoint["epoch"]), model_role=f"{spec.baseline_id.lower()}_model", split_name=split)
    print_metrics(f"[{split}] bandwidth={bandwidth:g}", result.macro_metrics)
    return result, checkpoint


def self_test(supervision_mode="strict_core"):
    builder = build_core_instance_label if supervision_mode == "strict_core" else build_hungarian_instance_label
    spec = SPEC if supervision_mode == "strict_core" else HUNGARIAN_SPEC
    a = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2, 7, 7, 0, 0]).reshape(2, 2, 3)
    b = torch.tensor([90, 90, 90, 0, 4, 4, 4, 4, 5, 5, 0, 0]).reshape_as(a)
    fg = torch.ones_like(a, dtype=torch.bool)
    fg.reshape(-1)[9] = False
    labels, mask = builder(a, b, fg)
    assert mask.sum() == 8 and labels.max() == 3
    assert labels.reshape(-1)[3] == 0 and labels.reshape(-1)[9] == 0
    renamed, other_mask = builder(a * 17, b * 31, fg)
    assert torch.equal(mask, other_mask)
    assert torch.equal(labels[mask, None] == labels[mask][None, :],
                       renamed[mask, None] == renamed[mask][None, :])
    half_a = torch.tensor([1, 1, 0, 0]).reshape(1, 1, 4)
    half_b = torch.tensor([9, 0, 0, 0]).reshape_as(half_a)
    half_mask = builder(half_a, half_b, torch.ones_like(half_a).bool())[1]
    assert int(half_mask.sum()) == (0 if supervision_mode == "strict_core" else 1)
    assert not builder(a, torch.zeros_like(b), fg)[1].any()
    # Unique optimum includes IoU .5, .4 and 1.0: no-IoU mode retains all three.
    audit_a = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2, 3, 3]).reshape(1, 2, 5)
    audit_b = torch.tensor([10, 10, 10, 20, 10, 10, 20, 20, 30, 30]).reshape_as(audit_a)
    audit_fg = torch.ones_like(audit_a).bool()
    audit_labels, audit_mask = builder(audit_a, audit_b, audit_fg)
    expected = [8, 9] if supervision_mode == "strict_core" else [0, 1, 2, 6, 7, 8, 9]
    assert torch.where(audit_mask.flatten())[0].tolist() == expected
    assert int(audit_labels.max()) == (1 if supervision_mode == "strict_core" else 3)
    # Rectangular matching: an unmatched B fragment is ignored, not unioned in.
    rectangular_a = torch.ones(1, 1, 6, dtype=torch.long)
    rectangular_b = torch.tensor([7, 7, 7, 7, 8, 8]).reshape_as(rectangular_a)
    assert builder(rectangular_a, rectangular_b, rectangular_a.bool())[1].sum() == 4
    # A zero-overlap assignment does not generate an empty instance ID.
    disjoint_a = torch.tensor([1, 0]).reshape(1, 1, 2)
    disjoint_b = torch.tensor([0, 9]).reshape_as(disjoint_a)
    assert not builder(disjoint_a, disjoint_b, torch.ones_like(disjoint_a).bool())[1].any()
    embedding = torch.randn(1, 6, *a.shape, requires_grad=True)
    loss = PaperDiscriminativeLoss()(embedding, labels[None], mask[None])["loss"]
    loss.backward()
    assert torch.isfinite(loss) and embedding.grad[0, :, ~mask].abs().sum() == 0
    assert embedding.grad[0, :, mask].abs().sum() > 0
    clusterer = make_clusterer(.6, 2025)
    assert clusterer.partition_backend == "mean_shift" and not clusterer.refinement_enabled
    # Exercise the reused augmentor/trainer with a full input and partial supervision.
    from tempfile import TemporaryDirectory
    from torch.utils.data import DataLoader
    cube_labels = torch.zeros(4, 4, 4, dtype=torch.long)
    cube_labels[:2, :2, :3] = labels
    cube_mask = cube_labels > 0
    sample = dict(sample_id="synthetic_core", binary=torch.ones(1, 4, 4, 4),
                  pseudo_label=cube_labels, pseudo_valid_mask=cube_mask)
    with TemporaryDirectory(prefix="bc_core_test_") as directory:
        trainer = BaselineTrainer(spec, TinyEmbeddingNetwork(), DataLoader([sample]), None,
                                  torch.device("cpu"), Path(directory), 3e-4, 1e-5, .6, 2025)
        assert sample["binary"].sum() > cube_mask.sum()
        for epoch in (1, 41):
            metrics = trainer.train_epoch(epoch)
            assert np.isfinite(metrics["loss"])
    print(f"{supervision_mode} self-test passed: matching, ignored gradients, full input, trainer, explicit MeanShift.")


def main(supervision_mode="strict_core"):
    if supervision_mode not in SUPERVISION_MODES:
        raise ValueError(f"Unknown supervision mode: {supervision_mode}")
    strict = supervision_mode == "strict_core"
    spec = SPEC if strict else HUNGARIAN_SPEC
    output_root = OUTPUT_ROOT if strict else HUNGARIAN_OUTPUT_ROOT
    overlap_threshold = CORE_IOU if strict else None
    overlap_operator = ">" if strict else "disabled"
    parser = argparse.ArgumentParser(description=__doc__ if strict else HUNGARIAN_SPEC.description)
    parser.add_argument("action", choices=("self-test", "inspect", "train", "tune-bandwidth", "test"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=CFG.random_seed)
    parser.add_argument("--learning-rate", type=float, default=CFG.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=CFG.weight_decay)
    parser.add_argument("--max-epochs", type=int, default=CORE_MAX_EPOCHS)
    parser.add_argument("--selection-bandwidth", type=float, default=.6)
    parser.add_argument("--bandwidths", nargs="+", type=float, default=[.5, .6, .7])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-interval", type=int, default=20)
    args = parser.parse_args()
    if args.action == "self-test":
        self_test(supervision_mode)
        return
    if not 1 <= args.max_epochs <= CORE_MAX_EPOCHS:
        parser.error(f"--max-epochs must be in 1..{CORE_MAX_EPOCHS}")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("Invalid optimizer parameters")
    if not args.bandwidths or any(not np.isfinite(v) or v <= 0 for v in [args.selection_bandwidth, *args.bandwidths]):
        parser.error("Bandwidths must be finite and positive")
    CFG.validate()
    set_global_seed(args.seed)
    name = args.run_name or default_run_name(args.learning_rate, args.weight_decay, args.seed)
    output = args.output_dir.resolve() if args.output_dir else output_root / name
    manifest_path = output / "experiment_config.json"
    manifest = experiment_manifest(spec, output, args.learning_rate, args.weight_decay,
                                   args.selection_bandwidth, args.seed, args.max_epochs)
    manifest.update(purpose="core-labelled embedding baseline; full binary input",
                    experiment=asdict(spec), core_iou=overlap_threshold, core_operator=overlap_operator,
                    core_label_rule="Hungarian maximum-total-IoU one-to-one; one new ID per accepted intersection",
                    input_policy="full original binary before B1/B2 augmentation; core-outside label=0 means IGNORE, not background target",
                    clustering_backend="mean_shift", postprocess_refinement_enabled=False,
                    pca_merge_enabled=False, mean_shift_max_fit_points=CFG.mean_shift_max_fit_points,
                    mean_shift_spatial_bin_size=CFG.mean_shift_spatial_bin_size,
                    mean_shift_random_seed=args.seed, actual_learning_rate_policy="constant Adam lr",
                    shared_dsr_configuration=CFG.as_serializable_dict() if hasattr(CFG, "as_serializable_dict") else asdict(CFG))
    if not strict:
        manifest.update(purpose="Hungarian-only intersection supervision; no IoU filter; full binary input",
                        supervision_mode=supervision_mode, iou_filter_enabled=False,
                        core_label_rule="Hungarian maximum-total-IoU one-to-one; one new ID per nonempty assigned intersection; no IoU cutoff",
                        input_policy="full original binary before B1/B2 augmentation; unmatched/outside-intersection label=0 means IGNORE, not background target")
    manifest["augmentation_schedule"] = {
        "epochs_1_40": "weak: permutation + flips",
        f"epochs_41_{args.max_epochs}": "strong: same DSR Student augmentation",
    }
    if args.action in ("inspect", "train"):
        dataset = CoreConsensusTrainDataset(supervision_mode=supervision_mode, validate_files=True)
        expected = [f"syn_{n:04d}" for n in range(180)]
        if [r["sample_id"] for r in dataset.records] != expected:
            raise ValueError("Expected exactly train syn_0000..syn_0179 in order")
        for split, start in (("val", 180), ("test", 200)):
            data = DSRVolumeDataset(split, validate_files=True)
            if [r["sample_id"] for r in data.records] != [f"syn_{n:04d}" for n in range(start, start + 20)]:
                raise ValueError(f"Incorrect {split} split")
        if args.action == "inspect":
            statistics = collect_core_statistics(dataset)
            print(json.dumps(statistics, ensure_ascii=False, indent=2))
            return
        resume = ensure_fresh_or_resumable(output, args.resume)
        if args.resume:
            recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
            current = json.loads(json.dumps(manifest, default=str))
            for key in ("experiment", "core_iou", "core_operator", "seed", "learning_rate", "weight_decay", "selection_bandwidth", "shared_dsr_configuration"):
                if current[key] != recorded[key]:
                    raise ValueError(f"Resume protocol changed: {key}")
        else:
            if output.exists() and any(output.iterdir()):
                raise FileExistsError(f"Nonempty output: {output}")
            write_json_atomic(manifest_path, manifest)
            statistics_name = "core_statistics.json" if strict else "matched_statistics.json"
            write_json_atomic(output / statistics_name, collect_core_statistics(dataset))
        device = resolve_device(args.device)
        trainer = BaselineTrainer(
            spec, DSRUNet3Plus(), make_fusion_train_loader(dataset, args.seed),
            build_dataloader("val", shuffle=False), device, output,
            args.learning_rate, args.weight_decay, args.selection_bandwidth, args.seed, args.log_interval)
        trainer.validation_runner = make_runner(device, args.selection_bandwidth, args.seed, trainer.validation_directory)
        trainer.train(args.max_epochs, resume_path=resume)
        write_json_atomic(output / "training_completion.json", dict(
            baseline_id=spec.baseline_id, completed_epoch=trainer.current_epoch,
            best_epoch=trainer.best_tracker.best_epoch, test_set_was_evaluated=False))
        return
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (recorded.get("clustering_backend") != "mean_shift"
            or recorded.get("core_operator") != overlap_operator
            or recorded.get("core_iou") != overlap_threshold
            or recorded.get("experiment") != asdict(spec)):
        raise ValueError(f"Not a compatible {spec.baseline_id} experiment")
    current_shared = json.loads(json.dumps(asdict(CFG), default=str))
    for key in ("data_root", "split_manifest_name", "volume_shape", "input_channels",
                "embedding_dim", "group_norm_groups", "use_amp", "mean_shift_max_fit_points",
                "mean_shift_assignment_chunk", "mean_shift_spatial_bin_size"):
        if recorded["shared_dsr_configuration"][key] != current_shared[key]:
            raise ValueError(f"Evaluation setting changed since training: {key}")
    seed = int(recorded["seed"])
    device = resolve_device(args.device)
    checkpoint = resolve_best_checkpoint(output, args.checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if args.action == "tune-bandwidth":
        best, best_bw, records = None, None, []
        for bandwidth in sorted(set(args.bandwidths)):
            result, saved = evaluate(checkpoint, output / "bandwidth_tuning" / float_token(bandwidth),
                                     device, "val", bandwidth, seed, spec=spec)
            records.append(dict(bandwidth=bandwidth, macro_metrics=result.macro_metrics,
                                per_volume_metrics=result.per_volume_metrics))
            if validation_result_is_better(result.macro_metrics, best, saved["epoch"], saved["epoch"]):
                best, best_bw = result.macro_metrics, bandwidth
        write_json_atomic(output / "bandwidth_selection.json", dict(
            selected_bandwidth=best_bw, selected_macro_metrics=best, all_results=records,
            checkpoint_sha256=digest, selection_split="val", test_set_was_used=False))
    else:
        selection = json.loads((output / "bandwidth_selection.json").read_text(encoding="utf-8"))
        if selection["checkpoint_sha256"] != digest:
            raise ValueError("Checkpoint changed since validation bandwidth selection")
        test_dir = output / "test"
        if test_dir.exists() and any(test_dir.iterdir()):
            raise FileExistsError("Test output already exists; refuse overwrite")
        result, saved = evaluate(checkpoint, test_dir, device, "test", selection["selected_bandwidth"], seed, spec=spec)
        write_json_atomic(test_dir / "test_summary.json", dict(
            checkpoint=str(checkpoint), checkpoint_sha256=digest, checkpoint_epoch=saved["epoch"],
            mean_shift_bandwidth=selection["selected_bandwidth"],
            macro_metrics=result.macro_metrics, per_volume_metrics=result.per_volume_metrics))


if __name__ == "__main__":
    main()

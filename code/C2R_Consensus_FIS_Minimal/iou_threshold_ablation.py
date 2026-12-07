"""Fresh CRS training with threshold-specific strict-core graph caches."""
import argparse
import csv
import json
from pathlib import Path

import torch

from consensus_config import CFG
from consensus_train import ConsensusTrainer
from c2r_data import validate_split_contract
from c2r_graph_cache import build_graph_topology_cache, validate_graph_topology_cache
from c2r_infer import evaluate_split, load_inference_model

THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)


def configuration(threshold, seed):
    return CFG.with_updates(
        strict_consensus_min_iou=threshold,
        graph_cache_dir_name=f"graph_topology_cache_iou_{round(100 * threshold):03d}",
        random_seed=seed,
        early_stopping_patience_epochs=30,
        inference_pca_merge_max_normal_angle_degrees=25.0,
        inference_pca_merge_max_centroid_normal_projection=3.0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "cache", "train", "evaluate"))
    parser.add_argument("--thresholds", type=float, nargs="+", choices=THRESHOLDS,
                        default=[0.30, 0.70])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, choices=range(1, 101), default=100,
                        help="Maximum training epochs, subject to early stopping")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, default=CFG.output_root / "iou_threshold_v1")
    args = parser.parse_args()
    if len(set(args.thresholds)) != len(args.thresholds):
        parser.error("thresholds must be unique")
    rows = []
    for threshold in args.thresholds:
        config = configuration(threshold, args.seed)
        if args.command in ("train", "evaluate") and args.epochs < config.validation_interval:
            parser.error("--epochs must allow at least one validation to save a best model")
        tag = f"iou{round(100 * threshold):03d}"
        run = args.output / f"{tag}_s{args.seed}_e{args.epochs}"
        if args.command == "plan":
            print(json.dumps(dict(threshold=threshold, seed=args.seed, max_epochs=args.epochs,
                                  validation_interval=config.validation_interval,
                                  early_stopping_patience_epochs=config.early_stopping_patience_epochs,
                                  evaluation_checkpoint="best_model.pth",
                                  graph_cache=str(config.data_root / config.graph_cache_dir_name),
                                  run=str(run)), ensure_ascii=False))
            continue
        if args.command == "cache":
            build_graph_topology_cache(config, overwrite=True)
            validate_graph_topology_cache(config)
            continue
        device = torch.device(args.device)
        if args.command == "train":
            if run.exists() and any(run.iterdir()):
                raise FileExistsError(run)
            validate_split_contract(config)
            validate_graph_topology_cache(config)
            trainer = ConsensusTrainer(config, run, device)
            print(trainer.fit(args.epochs, test_after_training=False), flush=True)
            del trainer
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        run_summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
        checkpoint = run / "best_model.pth"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        best_epoch = int(saved["epoch"])
        completed_epoch = int(run_summary["completed_epoch"])
        if not (best_epoch == int(run_summary["best_epoch"]) and 0 < best_epoch <= completed_epoch <= args.epochs):
            raise ValueError(f"Best checkpoint does not match the completed run: {checkpoint}")
        if json.dumps(saved["config"], sort_keys=True) != json.dumps(config.as_serializable_dict(), sort_keys=True):
            raise ValueError(f"Checkpoint configuration does not match the requested arm: {checkpoint}")
        del saved
        destination = run / f"best_{args.split}"
        if destination.exists():
            raise FileExistsError(destination)
        network = load_inference_model(checkpoint, device, config)
        summary, detail = evaluate_split(
            network, args.split, device, config, save_directory=destination, save_pre_pca=True,
        )
        summary_row = dict(iou_threshold=threshold, seed=args.seed, epoch=best_epoch,
                           completed_epoch=completed_epoch, early_stopped=run_summary["early_stopped"],
                           checkpoint=str(checkpoint), **summary)
        (destination / "metrics.json").write_text(json.dumps(
            dict(summary=summary_row, per_volume=detail), indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append(summary_row)
        del network
    if rows:
        tag = "_".join(str(round(float(x["iou_threshold"]) * 100)) for x in rows)
        with (args.output / f"summary_{args.split}_s{args.seed}_e{args.epochs}_{tag}.csv").open(
            "x", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

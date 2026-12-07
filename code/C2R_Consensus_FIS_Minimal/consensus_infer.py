from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from consensus_base import BASE_C2R_DIR
from consensus_config import CFG
from c2r_infer import evaluate_split, load_inference_model, _torch_load


def run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="验证/测试纯共识模型；推理和PCA合并与C2R保持一致"
    )
    parser.add_argument("command", choices=("val", "test"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--pca-angle",
        type=float,
        default=None,
        help="PCA簇合并的最大法向夹角（度）；不指定时使用配置默认值。",
    )
    parser.add_argument(
        "--pca-distance",
        type=float,
        default=None,
        help="PCA簇合并的最大重心法向投影距离（体素）；不指定时使用配置默认值。",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.pca_angle is not None and not 0.0 < args.pca_angle < 90.0:
        parser.error("--pca-angle必须位于(0, 90)度。")
    if args.pca_distance is not None and args.pca_distance <= 0.0:
        parser.error("--pca-distance必须大于0。")

    config = CFG.with_updates(
        inference_pca_merge_max_normal_angle_degrees=(
            args.pca_angle
            if args.pca_angle is not None
            else CFG.base.inference_pca_merge_max_normal_angle_degrees
        ),
        inference_pca_merge_max_centroid_normal_projection=(
            args.pca_distance
            if args.pca_distance is not None
            else CFG.base.inference_pca_merge_max_centroid_normal_projection
        ),
    )
    device = torch.device(args.device)
    saved = _torch_load(args.checkpoint, torch.device("cpu"))
    if saved.get("config", {}).get("consensus_design_version") != CFG.consensus_design_version:
        raise RuntimeError("检查点与当前Student/点对推理设计不一致，请使用对应版本程序。")
    supervision_mode = saved.get("config", {}).get("supervision_mode", "consensus")
    del saved
    model = load_inference_model(args.checkpoint, device, config)
    threshold_suffix = ""
    if args.pca_angle is not None or args.pca_distance is not None:
        threshold_suffix = (
            f"_pca_angle{config.base.inference_pca_merge_max_normal_angle_degrees:g}"
            f"_distance{config.base.inference_pca_merge_max_centroid_normal_projection:g}"
        )
    output = args.output or args.checkpoint.parent / (
        f"{args.command}_predictions{threshold_suffix}"
    )
    macro, volumes = evaluate_split(
        model, args.command, device, config, output, save_pre_pca=True
    )
    result = {
        "split": args.command,
        "supervision_mode": supervision_mode,
        "pca_angle_degrees": config.base.inference_pca_merge_max_normal_angle_degrees,
        "pca_distance_voxels": config.base.inference_pca_merge_max_centroid_normal_projection,
        "macro": macro,
        "volumes": volumes,
    }
    metrics_path = output.parent / f"{args.command}_metrics{threshold_suffix}.json"
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(macro, ensure_ascii=False, indent=2))
    print("predictions:", output)
    print("metrics:", metrics_path)


if __name__ == "__main__":
    run_cli()

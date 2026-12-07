from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from consensus_base import BASE_C2R_DIR
from consensus_augment import build_augmentor
from consensus_config import CFG, ConsensusConfig
from consensus_losses import (
    SEED_CLASS_NAMES,
    ConsensusLossComputer,
    ConsensusLossOutput,
)
from consensus_sampler import ConsensusPairSampler
from consensus_supervision import (
    SUPERVISION_MODES, SupervisionTopologyStore, prepare_supervision_batch,
)
from c2r_data import (
    build_c2r_dataloader,
    graph_capacity_report,
    validate_split_contract,
)
from c2r_graph_cache import validate_graph_topology_cache
from c2r_infer import evaluate_split
from c2r_losses import pair_visibility
from c2r_model import C2RUNet3Plus, _inverse_softplus


SEED_CLASS_COSINE_LOG_FIELDS = tuple(
    f"seed_class_{name}_cosine_{statistic}"
    for name in SEED_CLASS_NAMES
    for statistic in ("mean", "p10", "p50", "p90")
)


RELATION_NAMES = ("relation_scale", "relation_bias", "boundary_penalty")
RELATION_PROJECTION_FIELDS = tuple(
    f"{name}_{stat}" for name in RELATION_NAMES for stat in (
        "pre_min", "pre_max", "post_min", "post_max", "end",
        "clip_fraction", "clip_mean_correction", "clip_max_correction",
    )
)

LOG_FIELDS = (
    "relation_constraint_mode",
    *RELATION_PROJECTION_FIELDS,
    "epoch", "stage", "learning_rate",
    "loss_total", "loss_seed", "loss_boundary", "loss_separation",
    "weighted_seed_loss", "weighted_boundary_loss",
    "weighted_separation_loss",
    "seed_pairs", "sampled_core_pairs", "sampled_noncore_pairs",
    "sampled_same_pairs", "sampled_different_pairs",
    "matched_negative_quota", "nominal_negative_shortfall", "matched_long_positive_quota",
    "local_same_pairs_added", "local_different_pairs_added",
    "long_same_pairs_added", "long_different_pairs_added",
    "crossing_boundary_pairs_added",
    "crossing_negative_pairs_added",
    "crossing_negative_candidates",
    "ordinary_negative_pairs_added",
    "bottleneck_same_pairs_added", "negative_endpoint_cap_rejections",
    "unique_pair_endpoints", "endpoint_coverage_fraction",
    "spatial_bin_coverage_fraction", "maximum_endpoint_reuse",
    "both_visible_pair_fraction", "one_visible_pair_fraction",
    "none_visible_pair_fraction",
    "seed_same_probability", "seed_different_probability",
    "seed_same_cosine_mean", "seed_same_cosine_p10",
    "seed_same_cosine_p50", "seed_same_cosine_p90",
    "seed_different_cosine_mean", "seed_different_cosine_p10",
    "seed_different_cosine_p50", "seed_different_cosine_p90",
    *SEED_CLASS_COSINE_LOG_FIELDS,
    "seed_class_local_same_loss", "seed_class_long_same_loss",
    "seed_class_local_crossing_different_loss",
    "seed_class_local_ordinary_different_loss",
    "seed_class_long_different_loss", "seed_hard_same_loss",
    "separation_active_pair_fraction",
    "separation_crossing_active_pair_fraction",
    "separation_long_different_active_pair_fraction",
    "geometry_boundary_voxels", "crossing_boundary_voxels",
    "boundary_positive_voxels", "boundary_negative_voxels",
    "boundary_ignored_voxels",
    "relation_scale", "relation_bias", "boundary_penalty",
    "configured_point_dropout", "configured_block_dropout_probability",
    "configured_foreground_noise_std", "actual_dropout_fraction",
    "epoch_train_seconds", "epoch_validation_seconds", "epoch_total_seconds",
    "validation_ari", "validation_ami", "validation_homogeneity",
    "validation_completeness", "validation_hungarian_miou",
    "selection_score", "validation_predicted_instances",
    "validation_ground_truth_instances",
    "validation_same_instance_positive_edge_rate",
    "validation_cross_instance_positive_edge_rate",
    "validation_core_components_before_merge",
    "validation_components_before_pca_merge",
    "validation_core_components_after_merge",
    "validation_pca_merges",
    "validation_pca_merge_mean_normal_angle_degrees",
    "validation_pca_merge_mean_centroid_normal_projection",
    "validation_core_assigned_fraction", "validation_final_assigned_fraction",
    "validation_relation_rejected_edge_fraction",
    "validation_boundary_rejected_edge_fraction",
    "epochs_without_substantive_improvement",
)


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _torch_load(path: Path, device: torch.device) -> Dict[str, object]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class ConsensusTrainer:
    def __init__(
        self,
        config: ConsensusConfig = CFG,
        run_directory: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        config.validate()
        _set_random_seed(config.random_seed)
        self.config = config
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.student = C2RUNet3Plus(config).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.student.parameters(),
            lr=config.weak_learning_rate,
            weight_decay=config.weight_decay,
        )
        self.amp_enabled = bool(config.use_amp and self.device.type == "cuda")
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp_enabled)
        self.augmentor = build_augmentor(config)
        self.graph_topologies = SupervisionTopologyStore(config)
        self.pair_sampler = ConsensusPairSampler(config, self.graph_topologies)
        if config.relation_ablation_mode != "legacy":
            from relation_ablation import MatchedRelationSampler
            self.pair_sampler = MatchedRelationSampler(config, self.graph_topologies)
        if config.core_ablation_mode != "legacy":
            from core_ablation import CoreControlSampler
            self.pair_sampler = CoreControlSampler(config, self.graph_topologies)
        self.loss_computer = ConsensusLossComputer(config)
        self.run_directory = Path(run_directory) if run_directory else None
        self.start_epoch = 1
        self.best_epoch = 0
        self.best_selection_score = float("-inf")
        self.best_primary_ceiling = float("-inf")
        self.best_validation_metrics: Dict[str, float] = {}
        self._relation_parameters_frozen = False

    def _autocast(self):
        try:
            return torch.amp.autocast(
                device_type=self.device.type, enabled=self.amp_enabled
            )
        except AttributeError:
            return torch.cuda.amp.autocast(enabled=self.amp_enabled)

    def _set_learning_rate(self, epoch: int) -> float:
        learning_rate = self.config.learning_rate_for_epoch(epoch)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate

    def _project_relation_parameters(self) -> Dict[str, float]:
        """按消融模式投影，并记录本次投影前后有效值及实际修正幅度。

        s/gamma保留模型的softplus正值参数化；baseline保持原来的截断运算。
        clip_fraction统计发生数值修正的投影调用，而不是仅判断是否贴边。
        """
        config = self.config
        # relation_scale属性在softplus之外还加了1e-4（c2r_model.py:75-76），
        # softplus本身在float32下也会向上舍入，因此上界预留余量，保证投影
        # 后的有效值严格落在配置区间内；下界方向误差只会更大，无需余量。
        with torch.no_grad():
            before = torch.stack([getattr(self.student, name) for name in RELATION_NAMES])
            mode = config.relation_constraint_mode
            if mode != "none":
                self.student.raw_relation_scale.clamp_(
                    _inverse_softplus(config.relation_scale_min),
                    _inverse_softplus(config.relation_scale_max - 1e-3),
                )
            if mode not in ("no_bias", "none"):
                self.student.relation_bias.clamp_(config.relation_bias_min, config.relation_bias_max)
            if mode not in ("no_gamma", "none"):
                self.student.raw_boundary_penalty.clamp_(
                    _inverse_softplus(config.boundary_penalty_min),
                    _inverse_softplus(config.boundary_penalty_max - 1e-4),
                )
            after = torch.stack([getattr(self.student, name) for name in RELATION_NAMES])
            pre_values, post_values = torch.stack((before, after)).cpu().tolist()
        statistics = {}
        for name, pre, post in zip(RELATION_NAMES, pre_values, post_values):
            correction = abs(post - pre)
            statistics.update({
                name: post,
                f"{name}_pre_min": pre, f"{name}_pre_max": pre,
                f"{name}_post_min": post, f"{name}_post_max": post,
                f"{name}_end": post,
                f"{name}_clip_fraction": float(pre != post),
                f"{name}_clip_mean_correction": correction,
                f"{name}_clip_max_correction": correction,
            })
        return statistics

    def _apply_relation_parameter_freeze(self, epoch: int) -> None:
        """兼容显式冻结配置；当前实验三个标量全程学习。"""
        freeze_epoch = self.config.relation_parameter_freeze_epoch
        if freeze_epoch is None or self._relation_parameters_frozen:
            return
        if epoch < int(freeze_epoch):
            return
        for name in ("raw_relation_scale", "relation_bias",
                     "raw_boundary_penalty"):
            parameter = getattr(self.student, name)
            parameter.requires_grad_(False)
            parameter.grad = None
        self._relation_parameters_frozen = True
        print(
            f"[freeze] epoch {epoch}: relation_scale/bias/boundary_penalty "
            "已冻结，后续只训练嵌入与边界头",
            flush=True,
        )

    @staticmethod
    def _substantive_improvement(
        previous_best_score: float,
        previous_best_epoch: int,
        score: float,
        tolerance: float,
    ) -> bool:
        """分数超过历史最佳加容差才算实质改善；护栏换best不计入。"""
        if previous_best_epoch == 0:
            return True
        return score > previous_best_score + tolerance

    def _apply_visibility_policy(
        self, pairs: Any, augmented: Dict[str, Any], epoch: int
    ) -> None:
        visible = augmented["student_foreground_mask"].reshape(
            augmented["foreground_mask"].shape[0], -1
        ).bool()
        if len(pairs) == 0:
            return
        visible_count, visibility_weight = pair_visibility(
            visible,
            pairs.batch_index,
            pairs.index_i,
            pairs.index_j,
            self.config,
        )
        pairs.visible_endpoint_count = visible_count
        pairs.visibility_weight = visibility_weight
        pairs.validate()

    @staticmethod
    def _mean_pair_statistic(statistics: List[Dict[str, Any]], name: str) -> float:
        if not statistics:
            return 0.0
        return float(np.mean([
            float(values.get(name, 0.0)) for values in statistics
        ]))

    def train_batch(self, batch: Dict[str, Any], epoch: int) -> ConsensusLossOutput:
        self.student.train()
        batch = prepare_supervision_batch(batch, self.config.supervision_mode)
        augmented = self.augmentor(batch, epoch)
        student_input = augmented["student_input"].to(
            self.device, non_blocking=True
        )
        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            output = self.student(
                student_input,
                boundary_backbone_gradient_scale=1.0,
            )
            pairs_cpu = self.pair_sampler(augmented, epoch)
            if (self.config.relation_ablation_mode != "legacy"
                    or self.config.core_ablation_mode != "legacy") and self.run_directory:
                with (self.run_directory / "pair_budget_audit.jsonl").open(
                    "a", encoding="utf-8"
                ) as stream:
                    for item in pairs_cpu.statistics:
                        stream.write(json.dumps({"epoch": epoch, **item}) + "\n")
            self._apply_visibility_policy(pairs_cpu, augmented, epoch)
            pairs = pairs_cpu.to(self.device)
            losses = self.loss_computer(
                epoch=epoch,
                model=self.student,
                student_output=output,
                pairs=pairs,
                foreground_mask=augmented["foreground_mask"].to(
                    self.device, non_blocking=True
                ),
                dual_source_valid_mask=augmented["dual_source_valid_mask"].to(
                    self.device, non_blocking=True
                ),
                pseudo_a=augmented["pseudo_a"].to(
                    self.device, non_blocking=True
                ),
                pseudo_b=augmented["pseudo_b"].to(
                    self.device, non_blocking=True
                ),
                consensus_boundary_mask=augmented[
                    "consensus_boundary_mask"
                ].to(self.device, non_blocking=True),
                intersection_hard_mask=augmented["intersection_hard_mask"].to(
                    self.device, non_blocking=True
                ),
                consensus_core_mask=augmented["consensus_core_mask"].to(
                    self.device, non_blocking=True
                ),
            )

        statistics = pairs_cpu.statistics
        mean_stat = lambda name: self._mean_pair_statistic(statistics, name)
        augmentation = self.config.augmentation_parameters(epoch)
        losses.diagnostics.update({
            "sampled_core_pairs": mean_stat("sampled_core_pairs"),
            "sampled_noncore_pairs": mean_stat("sampled_noncore_pairs"),
            "sampled_same_pairs": mean_stat("sampled_same_pairs"),
            "sampled_different_pairs": mean_stat("sampled_different_pairs"),
            "matched_negative_quota": mean_stat("matched_negative_quota"),
            "nominal_negative_shortfall": mean_stat("nominal_negative_shortfall"),
            "matched_long_positive_quota": mean_stat("matched_long_positive_quota"),
            "local_same_pairs_added": mean_stat("local_same_pairs_added"),
            "local_different_pairs_added": mean_stat("local_different_pairs_added"),
            "long_same_pairs_added": mean_stat("long_same_pairs_added"),
            "long_different_pairs_added": mean_stat("long_different"),
            "crossing_boundary_pairs_added": mean_stat(
                "crossing_boundary_pairs_added"
            ),
            "crossing_negative_pairs_added": mean_stat(
                "crossing_negative_pairs_added"
            ),
            "crossing_negative_candidates": mean_stat(
                "crossing_negative_candidates"
            ),
            "ordinary_negative_pairs_added": mean_stat(
                "ordinary_negative_pairs_added"
            ),
            "bottleneck_same_pairs_added": mean_stat(
                "bottleneck_same_pairs_added"
            ),
            "negative_endpoint_cap_rejections": mean_stat(
                "negative_endpoint_cap_rejections"
            ),
            "unique_pair_endpoints": mean_stat("unique_endpoints"),
            "endpoint_coverage_fraction": mean_stat(
                "endpoint_coverage_fraction"
            ),
            "spatial_bin_coverage_fraction": mean_stat(
                "spatial_bin_coverage_fraction"
            ),
            "maximum_endpoint_reuse": mean_stat("maximum_endpoint_reuse"),
            "both_visible_pair_fraction": mean_stat(
                "both_visible_pair_fraction"
            ),
            "one_visible_pair_fraction": mean_stat("one_visible_pair_fraction"),
            "none_visible_pair_fraction": mean_stat(
                "none_visible_pair_fraction"
            ),
            "configured_point_dropout": augmentation["point_dropout_max"],
            "configured_block_dropout_probability": augmentation[
                "block_dropout_probability"
            ],
            "configured_foreground_noise_std": augmentation[
                "foreground_noise_std"
            ],
            "actual_dropout_fraction": float(
                augmented["dropout_fraction"].float().mean()
            ),
        })
        self.scaler.scale(losses.total).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=5.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        losses.diagnostics.update(self._project_relation_parameters())
        losses.total = losses.total.detach()
        losses.components = {
            name: value.detach() for name, value in losses.components.items()
        }
        return losses

    def _average_epoch(self, results: List[ConsensusLossOutput]) -> Dict[str, float]:
        if not results:
            raise RuntimeError("训练epoch没有batch")

        def mean_tensor(values: List[torch.Tensor]) -> float:
            return float(torch.stack([
                value.detach().float() for value in values
            ]).mean().cpu())

        def mean_diagnostic(name: str) -> float:
            values = [item.diagnostics[name] for item in results]
            if isinstance(values[0], torch.Tensor):
                return mean_tensor([value for value in values if isinstance(value, torch.Tensor)])
            return float(np.mean([float(value) for value in values]))

        output = {
            "loss_total": mean_tensor([item.total for item in results]),
            "loss_seed": mean_tensor([item.components["seed"] for item in results]),
            "loss_boundary": mean_tensor([
                item.components["boundary"] for item in results
            ]),
            "loss_separation": mean_tensor([
                item.components["separation"] for item in results
            ]),
        }
        output["weighted_seed_loss"] = output["loss_seed"]
        output["weighted_boundary_loss"] = (
            self.config.lambda_boundary * output["loss_boundary"]
        )
        output["weighted_separation_loss"] = (
            self.config.lambda_separation * output["loss_separation"]
        )
        for name in LOG_FIELDS:
            if name in results[0].diagnostics:
                output[name] = mean_diagnostic(name)
        output["relation_constraint_mode"] = self.config.relation_constraint_mode
        for name in RELATION_PROJECTION_FIELDS:
            values = [item.diagnostics[name] for item in results]
            if name.endswith("_min"):
                output[name] = min(values)
            elif name.endswith("_max") or name.endswith("_max_correction"):
                output[name] = max(values)
            elif name.endswith("_end"):
                output[name] = values[-1]
        return output

    def _selection_score(self, metrics: Dict[str, float]) -> float:
        information = float(np.mean([
            metrics[key]
            for key in ("ari", "ami", "homogeneity", "completeness")
        ]))
        weight = self.config.selection_geometry_weight
        return float(
            (1.0 - weight) * information
            + weight * float(metrics["hungarian_miou"])
        )

    def _selection_guardrail(self, metrics: Dict[str, float]) -> float:
        predicted = max(float(metrics.get("predicted_instances", 0.0)), 1e-6)
        truth = max(float(metrics.get("ground_truth_instances", 0.0)), 1e-6)
        ratio_error = abs(float(np.log(predicted / truth)))
        return float(metrics["hungarian_miou"]) - (
            self.config.selection_instance_ratio_penalty * ratio_error
        )

    def _should_select(self, score: float, metrics: Dict[str, float]) -> bool:
        previous_ceiling = self.best_primary_ceiling
        self.best_primary_ceiling = max(previous_ceiling, score)
        if self.best_epoch == 0:
            return True
        tolerance = self.config.selection_primary_tolerance
        if score > self.best_selection_score + tolerance:
            return True
        if score < self.best_primary_ceiling - tolerance:
            return False
        return self._selection_guardrail(metrics) > self._selection_guardrail(
            self.best_validation_metrics
        )

    def _append_log(self, row: Dict[str, Any]) -> None:
        if self.run_directory is None:
            return
        path = self.run_directory / "training_log.csv"
        if path.exists():
            with path.open("r", newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames or ()) != LOG_FIELDS:
                    previous_rows = list(reader)
                else:
                    previous_rows = None
            if previous_rows is not None:
                temporary = path.with_suffix(".csv.tmp")
                with temporary.open(
                    "w", newline="", encoding="utf-8-sig"
                ) as stream:
                    writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
                    writer.writeheader()
                    writer.writerows({
                        field: previous.get(field, "") for field in LOG_FIELDS
                    } for previous in previous_rows)
                temporary.replace(path)
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=LOG_FIELDS, extrasaction="ignore"
            )
            if write_header:
                writer.writeheader()
            writer.writerow({field: row.get(field, "") for field in LOG_FIELDS})

    def _checkpoint_payload(self, epoch: int) -> Dict[str, object]:
        return {
            "format_version": 1,
            "epoch": epoch,
            "config": self.config.as_serializable_dict(),
            "student": self.student.state_dict(),
            "model_source": "student",
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_epoch": self.best_epoch,
            "best_selection_score": self.best_selection_score,
            "best_primary_ceiling": self.best_primary_ceiling,
            "best_validation_metrics": self.best_validation_metrics,
        }

    def save_latest(self, epoch: int) -> None:
        if self.run_directory is not None:
            torch.save(
                self._checkpoint_payload(epoch),
                self.run_directory / "latest_training_checkpoint.pth",
            )

    def save_best(self, epoch: int, metrics: Dict[str, float]) -> None:
        if self.run_directory is None:
            return
        torch.save({
            "format_version": 1,
            "epoch": epoch,
            "config": self.config.as_serializable_dict(),
            "inference_model": self.student.state_dict(),
            "model_source": "student",
            "validation_metrics": metrics,
            "selection_score": self.best_selection_score,
        }, self.run_directory / "best_model.pth")
        _write_json(self.run_directory / "best_validation.json", {
            "epoch": epoch,
            "model_source": "student",
            "selection_score": self.best_selection_score,
            **metrics,
        })

    def resume(self, checkpoint_path: Path) -> int:
        state = _torch_load(checkpoint_path, self.device)
        saved = dict(state.get("config", {}))
        # 历史检查点未记录来源开关，语义固定为原始A/B共识模式。
        saved.setdefault("supervision_mode", "consensus")
        saved.setdefault("relation_constraint_mode", "baseline")
        saved.setdefault("relation_ablation_mode", "legacy")
        saved.setdefault("core_ablation_mode", "legacy")
        saved.setdefault("core_ablation_protocol", "legacy")
        current = self.config.as_serializable_dict()
        compatibility_keys = (
            "core_ablation_mode", "core_ablation_protocol",
            "relation_ablation_mode", "random_seed", "seed_hard_same_weight",
            "local_different_endpoint_reuse_cap",
            "relation_constraint_mode", "relation_scale_min", "relation_scale_max",
            "relation_bias_min", "relation_bias_max", "boundary_penalty_min", "boundary_penalty_max",
            "training_mode", "supervision_mode", "consensus_design_version",
            "consensus_loss_design_version",
            "relation_design_version", "region_design_version",
            "reused_embedding_dim", "embedding_dim", "max_epochs",
            "weak_end_epoch", "light_end_epoch",
            "weak_learning_rate", "light_learning_rate", "strong_learning_rate",
            "lambda_seed", "lambda_boundary", "lambda_separation",
            "separation_cosine_margin", "lambda_region",
            "fixed_seed_pair_components", "fixed_local_different_pair_count",
            "fixed_bottleneck_same_pair_count",
            "prioritize_crossing_negative_pairs",
            "maximum_pairs_per_endpoint", "augmentation_curriculum",
            "boundary_backbone_gradient_scale",
        )
        mismatches = {
            key: (saved.get(key), current.get(key))
            for key in compatibility_keys
            if saved.get(key) != current.get(key)
        }
        if self.config.core_ablation_mode != "legacy":
            # 新对照禁止用改变PCA、采样或停止规则的配置续训。
            mismatches.update({key: (saved.get(key), value)
                               for key, value in current.items()
                               if key != "output_root" and saved.get(key) != value})
        if mismatches:
            raise RuntimeError(f"检查点与纯共识训练配置不兼容：{mismatches}")
        self.student.load_state_dict(state["student"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.best_epoch = int(state.get("best_epoch", 0))
        self.best_selection_score = float(
            state.get("best_selection_score", float("-inf"))
        )
        self.best_primary_ceiling = float(
            state.get("best_primary_ceiling", self.best_selection_score)
        )
        self.best_validation_metrics = {
            key: float(value)
            for key, value in dict(state.get("best_validation_metrics", {})).items()
        }
        self.start_epoch = int(state["epoch"]) + 1
        return self.start_epoch

    def fit(self, end_epoch: Optional[int] = None, *, test_after_training: bool = False) -> Dict[str, Any]:
        if self.run_directory is None:
            raise ValueError("正式训练必须提供run_directory")
        self.run_directory.mkdir(parents=True, exist_ok=True)
        _write_json(
            self.run_directory / "hyperparameters.json",
            self.config.as_serializable_dict(),
        )
        loader = build_c2r_dataloader("train", self.config, shuffle=True)
        final_epoch = min(end_epoch or self.config.max_epochs, self.config.max_epochs)
        patience = int(self.config.early_stopping_patience_epochs)
        epochs_without_substantive = 0
        early_stopped = False
        early_stop_epoch = 0
        for epoch in range(self.start_epoch, final_epoch + 1):
            epoch_start = time.perf_counter()
            self._apply_relation_parameter_freeze(epoch)
            learning_rate = self._set_learning_rate(epoch)
            batch_results = [self.train_batch(batch, epoch) for batch in loader]
            train_seconds = time.perf_counter() - epoch_start
            summary = self._average_epoch(batch_results)
            row: Dict[str, Any] = {
                "epoch": epoch,
                "stage": self.config.stage(epoch),
                "learning_rate": learning_rate,
                **summary,
                "epoch_train_seconds": train_seconds,
                "epoch_validation_seconds": 0.0,
            }
            validation_metrics: Optional[Dict[str, float]] = None
            if self.config.validation_due(epoch):
                validation_start = time.perf_counter()
                validation_metrics, _ = evaluate_split(
                    self.student, "val", self.device, self.config
                )
                row["epoch_validation_seconds"] = (
                    time.perf_counter() - validation_start
                )
                score = self._selection_score(validation_metrics)
                row.update({
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                })
                row["selection_score"] = score
                # 实质改善必须在更新最佳纪录之前判定，且以带容差的主分数
                # 为准：护栏换best只是实例数权衡，不算训练方向的改善。
                substantive = self._substantive_improvement(
                    self.best_selection_score,
                    self.best_epoch,
                    score,
                    self.config.selection_primary_tolerance,
                )
                if self._should_select(score, validation_metrics):
                    self.best_epoch = epoch
                    self.best_selection_score = score
                    self.best_validation_metrics = dict(validation_metrics)
                    self.save_best(epoch, validation_metrics)
                epochs_without_substantive = (
                    0 if substantive
                    else epochs_without_substantive
                    + self.config.validation_interval
                )
                row["epochs_without_substantive_improvement"] = (
                    epochs_without_substantive
                )
            row["epoch_total_seconds"] = time.perf_counter() - epoch_start
            self._append_log(row)
            self.save_latest(epoch)
            print(
                f"[epoch {epoch:03d}] stage={row['stage']} "
                f"loss={summary['loss_total']:.6f} lr={learning_rate:.1e} "
                f"Lseed={summary['loss_seed']:.4f} "
                f"Lboundary={summary['loss_boundary']:.4f} "
                f"Lsep={summary['loss_separation']:.4f} "
                f"pairs+/-={summary['sampled_same_pairs']:.0f}/"
                f"{summary['sampled_different_pairs']:.0f} "
                f"cross-neg={summary['crossing_negative_pairs_added']:.0f} "
                f"ordinary-neg={summary['ordinary_negative_pairs_added']:.0f} "
                f"cos+/-={summary['seed_same_cosine_mean']:.3f}/"
                f"{summary['seed_different_cosine_mean']:.3f} "
                f"sep-active(cross/long)="
                f"{summary['separation_crossing_active_pair_fraction']:.3f}/"
                f"{summary['separation_long_different_active_pair_fraction']:.3f} "
                f"reuse-max={summary['maximum_endpoint_reuse']:.1f} "
                f"drop={summary['actual_dropout_fraction']:.3f} "
                f"time={row['epoch_total_seconds']:.1f}s",
                flush=True,
            )
            if validation_metrics is not None:
                print(
                    f"[validation {epoch:03d}] model=student "
                    f"ARI={validation_metrics['ari']:.6f} "
                    f"AMI={validation_metrics['ami']:.6f} "
                    f"H={validation_metrics['homogeneity']:.6f} "
                    f"C={validation_metrics['completeness']:.6f} "
                    f"mIoU={validation_metrics['hungarian_miou']:.6f} "
                    f"instances={validation_metrics['predicted_instances']:.1f}/"
                    f"{validation_metrics['ground_truth_instances']:.1f}",
                    flush=True,
                )
            if (
                patience > 0
                and epochs_without_substantive >= patience
                and epoch < final_epoch
            ):
                print(
                    f"[early-stop] 连续{epochs_without_substantive}轮无实质改善"
                    f"（耐心{patience}轮），第{epoch}轮后提前停止",
                    flush=True,
                )
                early_stopped = True
                early_stop_epoch = epoch
                break

        result: Dict[str, Any] = {
            "completed_epoch": (
                early_stop_epoch if early_stopped else final_epoch
            ),
            "best_epoch": self.best_epoch,
            "best_selection_score": self.best_selection_score,
            "early_stopped": early_stopped,
            "model_source": "student",
            "training_mode": self.config.as_serializable_dict()["training_mode"],
            "supervision_mode": self.config.supervision_mode,
        }
        if (
            test_after_training
            and (early_stopped or final_epoch == self.config.max_epochs)
            and self.best_epoch > 0
        ):
            best = _torch_load(
                self.run_directory / "best_model.pth", self.device
            )
            self.student.load_state_dict(best["inference_model"])
            test_macro, test_volumes = evaluate_split(
                self.student,
                "test",
                self.device,
                self.config,
                self.run_directory / "test_predictions",
                save_pre_pca=True,
            )
            _write_json(self.run_directory / "test_metrics.json", {
                "checkpoint_epoch": self.best_epoch,
                "macro": test_macro,
                "volumes": test_volumes,
            })
            result["test_metrics"] = test_macro
        _write_json(self.run_directory / "run_summary.json", result)
        return result


def _make_run_directory(config: ConsensusConfig, run_name: Optional[str]) -> Path:
    name = run_name or "consensus_" + datetime.now().strftime("%m%d_%H%M")
    if any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for character in name
    ):
        raise ValueError("run-name只能包含字母、数字、下划线和连字符")
    return config.output_root / "runs" / name


def run_self_test() -> None:
    shape = (16, 16, 16)
    config = CFG.with_updates(
        volume_shape=shape,
        use_amp=False,
        use_graph_topology_cache=False,
        topology_cache_strict=False,
        maximum_graph_nodes=shape[0] * shape[1] * shape[2],
    )
    binary = torch.zeros(1, 1, *shape)
    binary[:, :, 2:14, 3:7, 3:7] = 1.0
    binary[:, :, 2:14, 9:13, 9:13] = 1.0
    pseudo_a = torch.zeros(1, *shape, dtype=torch.long)
    pseudo_b = torch.zeros(1, *shape, dtype=torch.long)
    pseudo_a[:, 2:14, 3:7, 3:7] = 1
    pseudo_a[:, 2:14, 9:13, 9:13] = 2
    pseudo_b[:, 2:14, 3:7, 3:7] = 11
    pseudo_b[:, 2:14, 9:13, 9:13] = 27
    batch = {
        "sample_id": ["syn_test"],
        "binary": binary,
        "pseudo_a": pseudo_a,
        "pseudo_b": pseudo_b,
    }
    with tempfile.TemporaryDirectory(prefix="consensus_trainer_test_") as temporary:
        trainer = ConsensusTrainer(config, Path(temporary), torch.device("cpu"))
        # 续训时新增诊断列必须保留旧日志，并把旧表头原子扩展为当前表头。
        log_path = Path(temporary) / "training_log.csv"
        with log_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=("epoch", "stage"))
            writer.writeheader()
            writer.writerow({"epoch": 1, "stage": "old"})
        trainer._append_log({"epoch": 2, "stage": "new"})
        with log_path.open("r", newline="", encoding="utf-8-sig") as stream:
            migrated = csv.DictReader(stream)
            migrated_rows = list(migrated)
            assert tuple(migrated.fieldnames or ()) == LOG_FIELDS
            assert [row["epoch"] for row in migrated_rows] == ["1", "2"]
        weak = trainer.train_batch(batch, 1)
        light = trainer.train_batch(batch, 31)
        strong = trainer.train_batch(batch, 71)
        assert all(torch.isfinite(item.total) for item in (weak, light, strong))
        assert all(
            set(item.components) == {"seed", "boundary", "separation"}
            for item in (weak, light, strong)
        )
        # v4：增强从第1轮起恒为强档，三个轮次的配置值必须一致。
        assert float(weak.diagnostics["configured_point_dropout"]) == (
            config.strong_point_dropout_max
        )
        assert float(light.diagnostics["configured_point_dropout"]) == (
            config.strong_point_dropout_max
        )
        assert float(strong.diagnostics["configured_point_dropout"]) == (
            config.strong_point_dropout_max
        )
        assert trainer.config.boundary_backbone_gradient_scale(100) == 1.0
        for name in (
            "seed_class_local_same_loss", "seed_class_long_same_loss",
            "seed_class_local_crossing_different_loss",
            "seed_class_local_ordinary_different_loss",
            "seed_class_long_different_loss", "seed_hard_same_loss",
            "separation_active_pair_fraction",
            "separation_crossing_active_pair_fraction",
            "separation_long_different_active_pair_fraction",
            "boundary_positive_voxels", "boundary_negative_voxels",
            "boundary_ignored_voxels",
            "relation_scale", "relation_bias", "boundary_penalty",
        ):
            assert name in weak.diagnostics, name
            assert torch.isfinite(
                torch.as_tensor(weak.diagnostics[name], dtype=torch.float32)
            ), name
        for name in SEED_CLASS_COSINE_LOG_FIELDS:
            assert name in weak.diagnostics, name
            assert torch.isfinite(torch.as_tensor(weak.diagnostics[name])), name
        # 关系参数投影必须把越界值精确拉回配置区间。
        with torch.no_grad():
            trainer.student.raw_relation_scale.fill_(
                _inverse_softplus(50.0)
            )
            trainer.student.relation_bias.fill_(-9.0)
            trainer.student.raw_boundary_penalty.fill_(
                _inverse_softplus(30.0)
            )
        trainer._project_relation_parameters()
        assert 4.0 <= float(trainer.student.relation_scale.detach()) <= 12.0
        assert -1.5 <= float(trainer.student.relation_bias.detach()) <= 2.0
        assert 0.5 <= float(trainer.student.boundary_penalty.detach()) <= 3.0
        # 四种消融均保留正值参数化；统计真实投影修正而非仅统计贴边。
        for mode, clipped in (
            ("baseline", (True, True, True)),
            ("no_bias", (True, False, True)),
            ("no_gamma", (True, True, False)),
            ("none", (False, False, False)),
        ):
            trainer.config = config.with_updates(relation_constraint_mode=mode)
            assert trainer.config.as_serializable_dict()["relation_constraint_mode"] == mode
            for scale, bias, gamma in ((50.0, -9.0, 30.0), (1.0, 9.0, 0.1)):
                with torch.no_grad():
                    trainer.student.raw_relation_scale.fill_(_inverse_softplus(scale))
                    trainer.student.relation_bias.fill_(bias)
                    trainer.student.raw_boundary_penalty.fill_(_inverse_softplus(gamma))
                stats = trainer._project_relation_parameters()
                for name, expected in zip(RELATION_NAMES, clipped):
                    assert stats[f"{name}_clip_fraction"] == float(expected), (mode, name)
                    assert (stats[f"{name}_clip_max_correction"] > 0) == expected
                    assert stats[f"{name}_end"] == stats[name]
        trainer.config = config
        trainer._project_relation_parameters()
        # 早停判定：带容差的主分数超过历史最佳才算实质改善。
        tolerance = trainer.config.selection_primary_tolerance
        assert trainer._substantive_improvement(0.5, 0, 0.5, tolerance)
        assert not trainer._substantive_improvement(0.5, 10, 0.5 + tolerance, tolerance)
        assert trainer._substantive_improvement(
            0.5, 10, 0.5 + tolerance * 2, tolerance
        )
        # 冻结：到达冻结轮次后三个关系参数停止接收梯度。
        trainer.config = config.with_updates(relation_parameter_freeze_epoch=20)
        trainer._apply_relation_parameter_freeze(21)
        assert not trainer.student.raw_relation_scale.requires_grad
        assert not trainer.student.relation_bias.requires_grad
        assert not trainer.student.raw_boundary_penalty.requires_grad
        assert trainer._relation_parameters_frozen
        assert not hasattr(trainer, "teacher")
        validation_metrics = {
            "ari": 0.7, "ami": 0.7, "homogeneity": 0.7,
            "completeness": 0.7, "hungarian_miou": 0.6,
            "predicted_instances": 2.0, "ground_truth_instances": 2.0,
        }
        trainer.best_selection_score = trainer._selection_score(
            validation_metrics
        )
        trainer.save_best(30, validation_metrics)
        from c2r_infer import load_inference_model
        restored_inference = load_inference_model(
            Path(temporary) / "best_model.pth", torch.device("cpu"), config
        )
        assert isinstance(restored_inference, C2RUNet3Plus)
        for key, value in trainer.student.state_dict().items():
            assert torch.equal(value, restored_inference.state_dict()[key])
        assert "teacher" not in trainer._checkpoint_payload(31)
        trainer.save_latest(31)
        restored = ConsensusTrainer(
            config, Path(temporary), torch.device("cpu")
        )
        assert restored.resume(
            Path(temporary) / "latest_training_checkpoint.pth"
        ) == 32
        print("Consensus trainer self-test passed.")
        print("weak/light/strong losses:", *(
            float(item.total) for item in (weak, light, strong)
        ))


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="C2R Minimal共识及同框架监督来源对照")
    parser.add_argument(
        "command", choices=("train", "self-test", "check-data", "real-smoke")
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--end-epoch", type=int, default=None)
    parser.add_argument("--lambda-boundary", type=float, default=None)
    parser.add_argument("--lambda-separation", type=float, default=None)
    parser.add_argument("--hard-same-weight", type=float, default=None)
    parser.add_argument(
        "--relation-constraint-mode", choices=("baseline", "no_bias", "no_gamma", "none"),
        default="baseline", help="C0原约束/C1取消b截断/C2取消gamma截断/C3取消全部区间截断；保留正值参数化",
    )
    parser.add_argument(
        "--supervision-mode", choices=SUPERVISION_MODES, default="consensus",
        help="监督来源：原始A/B共识、单源A、单源B、联合标签对融合",
    )
    parser.add_argument(
        "--disable-seed-core-filter", action="store_true",
        help="允许严格核心外A/B一致点对参与Seed及分离损失；边界监督不变",
    )
    parser.add_argument(
        "--bottleneck-same-pairs", type=int, default=None,
        help="覆盖局部瓶颈同实例点对预算（基准512；消融可设0）",
    )
    parser.add_argument(
        "--boundary-adjacent-same-pairs", type=int, default=None,
        help="覆盖边界邻域同实例正点对预算（基准1536；消融可设0）",
    )
    parser.add_argument(
        "--disable-local-different-endpoint-cap",
        action="store_true",
        help="取消普通局部异实例点对的端点复用上限（基准为6）",
    )
    parser.add_argument(
        "--disable-crossing-priority", action="store_true",
        help="取消交叉负对专门配额，改为从交叉/普通cannot-link合并池随机抽取",
    )
    parser.add_argument("--test-after-training", action="store_true",
                        help="调参默认只验证，最终配置确定后才测试")
    parser.add_argument(
        "--smoke-epoch", type=int, default=1,
        help="real-smoke使用的课程epoch，建议分别检查1、31、71",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.command == "self-test":
        run_self_test()
        return
    config = CFG
    overrides = {key: value for key, value in {
        "relation_constraint_mode": args.relation_constraint_mode,
        "supervision_mode": args.supervision_mode,
        "lambda_boundary": args.lambda_boundary,
        "lambda_separation": args.lambda_separation,
        "seed_hard_same_weight": args.hard_same_weight,
        "fixed_bottleneck_same_pair_count": args.bottleneck_same_pairs,
        "boundary_adjacent_same_pair_count": args.boundary_adjacent_same_pairs,
        "prioritize_crossing_negative_pairs": (
            False if args.disable_crossing_priority else None
        ),
    }.items() if value is not None}
    if args.disable_local_different_endpoint_cap:
        overrides["local_different_endpoint_reuse_cap"] = None
    if args.disable_seed_core_filter:
        overrides["seed_core_only"] = False
    if overrides:
        config = config.with_updates(**overrides)
    config.validate()
    print("supervision mode:", config.supervision_mode, flush=True)
    print("relation constraint mode:", config.relation_constraint_mode, flush=True)
    if config.supervision_mode != "consensus":
        print("supervision domain: binary foreground with both A/B labels; "
              "core/boundary/graph relations rebuilt from effective labels", flush=True)
    if args.command == "check-data":
        print("dataset counts:", validate_split_contract(config))
        print("graph capacity:", graph_capacity_report(config))
        if config.use_graph_topology_cache:
            cache = validate_graph_topology_cache(config)
            print("graph topology cache:", {
                "sample_count": cache["sample_count"],
                "cache_gib": cache["total_bytes"] / 1024 ** 3,
            })
        return
    if args.command == "real-smoke":
        print("dataset counts:", validate_split_contract(config))
        loader = build_c2r_dataloader("train", config, shuffle=False)
        trainer = ConsensusTrainer(config, device=torch.device(args.device))
        losses = trainer.train_batch(
            next(iter(loader)), epoch=args.smoke_epoch
        )
        print("Real-data one-batch smoke test passed.")
        print("stage:", config.stage(args.smoke_epoch))
        print("loss:", float(losses.total))
        print("loss_separation:", float(losses.components["separation"]))
        for name in (
            "sampled_same_pairs", "sampled_different_pairs",
            "crossing_negative_pairs_added",
            "crossing_negative_candidates",
            "ordinary_negative_pairs_added",
            "seed_class_local_crossing_different_cosine_mean",
            "seed_class_long_different_cosine_mean",
            "separation_active_pair_fraction",
            "separation_crossing_active_pair_fraction",
            "separation_long_different_active_pair_fraction",
            "maximum_endpoint_reuse", "actual_dropout_fraction",
        ):
            print(f"{name}:", float(losses.diagnostics[name]))
        return

    validate_split_contract(config)
    if config.use_graph_topology_cache:
        validate_graph_topology_cache(config)
    if args.resume is not None:
        run_directory = args.resume.resolve().parent
    else:
        run_directory = _make_run_directory(config, args.run_name)
        if run_directory.exists() and any(run_directory.iterdir()):
            raise FileExistsError(
                f"运行目录已存在且非空：{run_directory}；"
                "请更换run-name或使用--resume"
            )
    trainer = ConsensusTrainer(config, run_directory, torch.device(args.device))
    if args.resume is not None:
        print(f"Resumed at epoch {trainer.resume(args.resume)}: {args.resume}")
    summary = trainer.fit(args.end_epoch, test_after_training=args.test_after_training)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("run directory:", run_directory)


if __name__ == "__main__":
    run_cli()

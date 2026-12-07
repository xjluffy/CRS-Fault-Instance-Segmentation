from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from consensus_base import BASE_C2R_DIR
from consensus_config import CFG, ConsensusConfig
from c2r_reuse import DSRTrainAugmentor


@dataclass(frozen=True)
class ConsensusAugmentSchedule:
    """只启用可逆空间变换的DSRTrainAugmentor兼容适配器。"""

    config: ConsensusConfig = CFG
    block_size_fraction_min: float = 0.10
    block_size_fraction_max: float = 0.25
    consensus_boundary_dropout_scale: float = 0.25
    consensus_core_dropout_scale: float = 0.25
    intersection_hard_dropout_scale: float = 0.50
    structure_aware_block_dropout: bool = True
    max_core_group_block_dropout_fraction: float = 0.35

    def validate(self) -> None:
        self.config.validate()
        if not 0.0 < self.block_size_fraction_min <= self.block_size_fraction_max <= 1.0:
            raise ValueError("块增强尺寸比例不合法")
        scales = (
            self.consensus_boundary_dropout_scale,
            self.consensus_core_dropout_scale,
            self.intersection_hard_dropout_scale,
            self.max_core_group_block_dropout_fraction,
        )
        if any(not 0.0 <= value <= 1.0 for value in scales):
            raise ValueError("结构保护比例必须位于[0,1]")

    def parameters_for_epoch(self, epoch: int) -> Dict[str, float]:
        return self.config.augmentation_parameters(epoch)


def build_augmentor(config: ConsensusConfig = CFG) -> DSRTrainAugmentor:
    return DSRTrainAugmentor(
        random_seed=config.random_seed,
        strong_config=ConsensusAugmentSchedule(config),
        strict_consensus_min_iou=config.strict_consensus_min_iou,
    )


def run_self_test() -> None:
    schedule = ConsensusAugmentSchedule(CFG)
    schedule.validate()
    # 点丢弃、块丢弃和前景噪声均关闭；空间置换/翻转由增强器独立执行。
    first = schedule.parameters_for_epoch(1)
    middle = schedule.parameters_for_epoch(50)
    last = schedule.parameters_for_epoch(100)
    for parameters in (first, middle, last):
        assert parameters["point_dropout_max"] == 0.0
        assert parameters["block_dropout_probability"] == 0.0
        assert parameters["foreground_noise_std"] == 0.0
    print("Consensus augmentation schedule self-test passed.")
    print("destructive augmentation profile:", {
        key: first[key]
        for key in (
            "point_dropout_max",
            "block_dropout_probability",
            "foreground_noise_std",
        )
    })


if __name__ == "__main__":
    run_self_test()

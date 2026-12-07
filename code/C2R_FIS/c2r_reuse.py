"""只读复用旧 DSR 模块；本项目不修改旧工程的任何全局配置。"""

from __future__ import annotations

import sys
from pathlib import Path


C2R_CODE_DIR = Path(__file__).resolve().parent
DSR_CODE_DIR = C2R_CODE_DIR.parent / "3D_single_net"

if not DSR_CODE_DIR.is_dir():
    raise RuntimeError(f"找不到可复用的 DSR 代码目录：{DSR_CODE_DIR}")

dsr_path = str(DSR_CODE_DIR)
if dsr_path not in sys.path:
    sys.path.insert(0, dsr_path)

from dsr_augment import DSRTrainAugmentor, SpatialTransform3D, StrongAugmentConfig
from dsr_dataset import DSRVolumeDataset
from dsr_metrics import InstanceMetricEvaluator, macro_average_metrics
from dsr_pair_sampler import (
    DualSourcePairSampler,
    SparsePairBatch,
    build_dual_source_hard_masks,
    build_strict_consensus_core_mask,
)
from dsr_unet3plus_model import DSRUNet3Plus


__all__ = [
    "DSR_CODE_DIR",
    "DSRTrainAugmentor",
    "SpatialTransform3D",
    "StrongAugmentConfig",
    "DSRVolumeDataset",
    "InstanceMetricEvaluator",
    "macro_average_metrics",
    "DualSourcePairSampler",
    "SparsePairBatch",
    "build_dual_source_hard_masks",
    "build_strict_consensus_core_mask",
    "DSRUNet3Plus",
]

from __future__ import annotations

import sys
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from c2r_config import CFG, C2RConfig
from c2r_packed_data import (
    load_packed_clean_sample,
    load_packed_sample,
    packed_directory,
    validate_packed_evaluation_data,
    validate_packed_training_data,
)
from c2r_reuse import DSRVolumeDataset


class C2RVolumeDataset(Dataset):
    """train/val/test优先读取各自的单文件稀疏记录。"""

    def __init__(
        self,
        split: str,
        config: C2RConfig = CFG,
        validate_files: bool = True,
    ):
        self.split = split
        self.config = config
        self.use_packed = (
            (split == "train" and config.use_packed_training_data)
            or (split in ("val", "test") and config.use_packed_evaluation_data)
        )
        self.base = DSRVolumeDataset(
            split=split,
            validate_files=validate_files and not self.use_packed,
        )
        self.records = self.base.records
        if self.use_packed:
            if split == "train":
                validate_packed_training_data(config)
            else:
                validate_packed_evaluation_data(split, config)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> Dict[str, object]:
        if not self.use_packed:
            return self.base[index]
        sample_id = str(self.records[index]["sample_id"])
        if self.split == "train":
            binary_np, pseudo_a_np, pseudo_b_np = load_packed_sample(
                packed_directory(self.config, "train") / f"{sample_id}.npy",
                self.config.volume_shape,
            )
        else:
            binary_np, clean_np = load_packed_clean_sample(
                packed_directory(self.config, self.split) / f"{sample_id}.npy",
                self.config.volume_shape,
            )
        binary = torch.from_numpy(binary_np).unsqueeze(0)
        foreground_mask = binary[0].bool()
        if self.split != "train":
            clean = torch.from_numpy(clean_np)
            return {
                "sample_id": sample_id,
                "split": self.split,
                "binary": binary,
                "foreground_mask": foreground_mask,
                "clean": clean,
                "clean_valid_mask": foreground_mask & (clean > 0),
            }
        pseudo_a = torch.from_numpy(pseudo_a_np)
        pseudo_b = torch.from_numpy(pseudo_b_np)
        pseudo_a_valid_mask = foreground_mask & (pseudo_a > 0)
        pseudo_b_valid_mask = foreground_mask & (pseudo_b > 0)
        return {
            "sample_id": sample_id,
            "split": "train",
            "binary": binary,
            "foreground_mask": foreground_mask,
            "pseudo_a": pseudo_a,
            "pseudo_b": pseudo_b,
            "pseudo_a_valid_mask": pseudo_a_valid_mask,
            "pseudo_b_valid_mask": pseudo_b_valid_mask,
            "dual_source_valid_mask": pseudo_a_valid_mask & pseudo_b_valid_mask,
        }


def expected_sample_ids(split: str, config: C2RConfig = CFG) -> List[str]:
    if split == "train":
        start, count = 0, config.train_size
    elif split == "val":
        start, count = config.train_size, config.val_size
    elif split == "test":
        start, count = config.train_size + config.val_size, config.test_size
    else:
        raise ValueError("split 必须是 train、val 或 test")
    return [f"syn_{index:04d}" for index in range(start, start + count)]


def validate_split_contract(config: C2RConfig = CFG) -> Dict[str, int]:
    """强制检查 180/20/20，避免无意间沿用过期的数据划分。"""
    counts: Dict[str, int] = {}
    train_dataset = None
    for split in ("train", "val", "test"):
        dataset = DSRVolumeDataset(split=split, validate_files=True)
        if split == "train":
            train_dataset = dataset
        actual = [str(record["sample_id"]) for record in dataset.records]
        expected = expected_sample_ids(split, config)
        if actual != expected:
            missing = sorted(set(expected) - set(actual))[:10]
            extra = sorted(set(actual) - set(expected))[:10]
            raise RuntimeError(
                f"{split} 数据划分不符合 C2R 约定；"
                f"期望 {expected[0]}..{expected[-1]}，"
                f"missing={missing}, extra={extra}"
            )
        counts[split] = len(dataset)
    maximum_count = 0
    maximum_sample = ""
    assert train_dataset is not None
    for record in train_dataset.records:
        binary_path = train_dataset._resolve_path(record["binary"])
        foreground_count = int(np.count_nonzero(
            np.fromfile(binary_path, dtype=np.float32) > 0.5
        ))
        if foreground_count > maximum_count:
            maximum_count = foreground_count
            maximum_sample = str(record["sample_id"])
    if maximum_count > config.maximum_graph_nodes:
        raise RuntimeError(
            f"图节点容量预检失败：{maximum_sample}有{maximum_count}个前景点，"
            f"超过maximum_graph_nodes={config.maximum_graph_nodes}"
        )
    return counts


def graph_capacity_report(config: C2RConfig = CFG) -> Dict[str, int | str]:
    dataset = DSRVolumeDataset(split="train", validate_files=False)
    maximum_count = 0
    maximum_sample = ""
    for record in dataset.records:
        path = dataset._resolve_path(record["binary"])
        count = int(np.count_nonzero(np.fromfile(path, dtype=np.float32) > 0.5))
        if count > maximum_count:
            maximum_count = count
            maximum_sample = str(record["sample_id"])
    return {
        "maximum_sample": maximum_sample,
        "maximum_foreground_nodes": maximum_count,
        "configured_limit": config.maximum_graph_nodes,
        "remaining_margin": config.maximum_graph_nodes - maximum_count,
    }


def build_c2r_dataloader(
    split: str,
    config: C2RConfig = CFG,
    shuffle: bool | None = None,
    validate_files: bool = True,
) -> DataLoader:
    dataset = C2RVolumeDataset(
        split=split,
        config=config,
        validate_files=validate_files,
    )
    if shuffle is None:
        shuffle = split == "train"
    generator = torch.Generator().manual_seed(config.random_seed)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


def run_self_test() -> None:
    expected = {
        "train": ("syn_0000", "syn_0179", 180),
        "val": ("syn_0180", "syn_0199", 20),
        "test": ("syn_0200", "syn_0219", 20),
    }
    for split, (first, last, count) in expected.items():
        ids = expected_sample_ids(split)
        assert (ids[0], ids[-1], len(ids)) == (first, last, count)
    print("C2R split contract self-test passed.")
    if "--check-files" in sys.argv:
        print("dataset counts:", validate_split_contract())
        for split in ("val", "test"):
            packed_dataset = C2RVolumeDataset(split=split, validate_files=True)
            dense_dataset = DSRVolumeDataset(split=split, validate_files=True)
            for index in range(len(packed_dataset)):
                packed_sample = packed_dataset[index]
                dense_sample = dense_dataset[index]
                for key in (
                    "binary", "foreground_mask", "clean", "clean_valid_mask"
                ):
                    if not torch.equal(packed_sample[key], dense_sample[key]):
                        raise AssertionError(
                            f"{split}/{packed_sample['sample_id']}/{key}合并读取不一致"
                        )
            print(f"{split} packed/dense equivalence passed: {len(packed_dataset)}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        raise SystemExit("用法：python c2r_data.py self-test [--check-files]")

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dsr_config import CFG


VALID_SPLITS = ("train", "val", "test")


class DSRVolumeDataset(Dataset):
    """
    DSR-FIS 三维体数据集。

    train:
        binary + pseudo_a(RANSAC) + pseudo_b(MC-DBRG)

    val/test:
        binary + clean(人工修订标签)

    训练接口不会返回 clean；
    验证和测试接口不会返回 pseudo_a、pseudo_b。
    """

    def __init__(
        self,
        split: str,
        manifest_path: Optional[Path] = None,
        data_root: Optional[Path] = None,
        volume_shape: Optional[Tuple[int, int, int]] = None,
        validate_files: bool = True,
    ):
        if split not in VALID_SPLITS:
            raise ValueError(
                f"split 必须是 {VALID_SPLITS} 之一，收到 {split}"
            )

        self.split = split
        self.data_root = Path(
            data_root if data_root is not None else CFG.data_root
        ).resolve()

        self.manifest_path = Path(
            manifest_path
            if manifest_path is not None
            else CFG.split_manifest_path
        ).resolve()

        self.volume_shape = tuple(
            volume_shape
            if volume_shape is not None
            else CFG.volume_shape
        )

        self.expected_voxel_count = math.prod(self.volume_shape)
        self.expected_file_bytes = self.expected_voxel_count * 4

        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"没有找到数据划分文件：{self.manifest_path}\n"
                "请生成固定180/20/20数据划分：\n"
                "python dsr_prepare_manifest.py build"
            )

        self.manifest = json.loads(
            self.manifest_path.read_text(encoding="utf-8")
        )

        manifest_shape = tuple(
            self.manifest.get("volume_shape", ())
        )

        if manifest_shape != self.volume_shape:
            raise ValueError(
                "manifest 中的数据形状与 Dataset 配置不一致："
                f"{manifest_shape} != {self.volume_shape}"
            )

        splits = self.manifest.get("splits")

        if not isinstance(splits, dict):
            raise ValueError("splits.json 缺少 splits 字段")

        self.records = splits.get(self.split)

        if not isinstance(self.records, list):
            raise ValueError(
                f"splits.json 中没有合法的 {self.split} 列表"
            )

        self._validate_record_schema()

        if validate_files:
            self.validate_all_files()

    def __len__(self) -> int:
        return len(self.records)

    def _validate_record_schema(self) -> None:
        """检查不同 split 的字段，防止 clean 标签泄漏。"""
        seen_ids = set()

        for record in self.records:
            sample_id = record.get("sample_id")

            if not sample_id:
                raise ValueError(
                    f"{self.split} 中存在没有 sample_id 的记录"
                )

            if sample_id in seen_ids:
                raise ValueError(
                    f"{self.split} 中存在重复 sample_id：{sample_id}"
                )

            seen_ids.add(sample_id)

            if "binary" not in record:
                raise ValueError(
                    f"{sample_id} 缺少 binary 路径"
                )

            if self.split == "train":
                required = ("pseudo_a", "pseudo_b")
                forbidden = ("clean",)
            else:
                required = ("clean",)
                forbidden = ("pseudo_a", "pseudo_b")

            for key in required:
                if key not in record:
                    raise ValueError(
                        f"{self.split}/{sample_id} 缺少字段 {key}"
                    )

            for key in forbidden:
                if key in record:
                    raise ValueError(
                        f"{self.split}/{sample_id} 不允许出现字段 {key}"
                    )

    def _resolve_path(self, relative_path: str) -> Path:
        """
        将 manifest 相对路径转换为绝对路径，并阻止路径越界。
        """
        candidate = (
            self.data_root / Path(relative_path)
        ).resolve()

        try:
            candidate.relative_to(self.data_root)
        except ValueError as error:
            raise ValueError(
                f"manifest 路径越过 data_root：{relative_path}"
            ) from error

        return candidate

    def validate_all_files(self) -> None:
        """检查当前 split 所需文件是否存在且大小正确。"""
        errors = []

        for record in self.records:
            sample_id = record["sample_id"]

            if self.split == "train":
                keys = ("binary", "pseudo_a", "pseudo_b")
            else:
                keys = ("binary", "clean")

            for key in keys:
                path = self._resolve_path(record[key])

                if not path.is_file():
                    errors.append(
                        f"{sample_id}/{key} 文件不存在：{path}"
                    )
                    continue

                actual_bytes = path.stat().st_size

                if actual_bytes != self.expected_file_bytes:
                    errors.append(
                        f"{sample_id}/{key} 文件大小错误："
                        f"应为 {self.expected_file_bytes} 字节，"
                        f"实际为 {actual_bytes} 字节，"
                        f"文件为 {path}"
                    )

        if errors:
            preview = "\n".join(errors[:30])

            raise RuntimeError(
                f"{self.split} 数据检查失败，"
                f"共发现 {len(errors)} 个问题：\n{preview}"
            )

    def _read_float32_volume(self, path: Path) -> np.ndarray:
        """读取一个 float32 三维 .dat 文件。"""
        data = np.fromfile(path, dtype=np.float32)

        if data.size != self.expected_voxel_count:
            raise ValueError(
                f"{path} 的体素数错误："
                f"应为 {self.expected_voxel_count}，"
                f"实际为 {data.size}"
            )

        volume = data.reshape(self.volume_shape)

        if not np.isfinite(volume).all():
            raise ValueError(
                f"{path} 中包含 NaN 或 Inf"
            )

        return volume

    def _read_binary(self, path: Path) -> np.ndarray:
        """
        读取严格二值输入。

        只接受接近 0 或 1 的值，不把概率体静默转换成二值体。
        """
        volume = self._read_float32_volume(path)

        is_zero = np.isclose(volume, 0.0, atol=1e-6)
        is_one = np.isclose(volume, 1.0, atol=1e-6)
        valid = is_zero | is_one

        if not valid.all():
            invalid_values = np.unique(volume[~valid])[:10]

            raise ValueError(
                f"{path} 不是严格二值体，"
                f"发现非法值示例：{invalid_values}"
            )

        return (volume > 0.5).astype(np.float32)

    def _read_instance_label(self, path: Path) -> np.ndarray:
        """
        读取实例标签。

        磁盘上仍使用 float32；
        进入 PyTorch 后转换为 int64。
        """
        volume = self._read_float32_volume(path)
        rounded = np.rint(volume)

        max_rounding_error = float(
            np.max(np.abs(volume - rounded))
        )

        if max_rounding_error > 1e-4:
            raise ValueError(
                f"{path} 中存在非整数实例标签，"
                f"最大取整误差为 {max_rounding_error}"
            )

        if np.any(rounded < 0):
            raise ValueError(
                f"{path} 中存在负数实例标签"
            )

        return rounded.astype(np.int64)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        sample_id = record["sample_id"]

        binary_np = self._read_binary(
            self._resolve_path(record["binary"])
        )

        # 网络输入：[1, D, H, W]
        binary = torch.from_numpy(
            binary_np.copy()
        ).unsqueeze(0)

        # 标签和关系采样使用：[D, H, W]
        foreground_mask = binary[0].bool()

        output: Dict[str, Any] = {
            "sample_id": sample_id,
            "split": self.split,
            "binary": binary,
            "foreground_mask": foreground_mask,
        }

        if self.split == "train":
            pseudo_a_np = self._read_instance_label(
                self._resolve_path(record["pseudo_a"])
            )
            pseudo_b_np = self._read_instance_label(
                self._resolve_path(record["pseudo_b"])
            )

            pseudo_a = torch.from_numpy(pseudo_a_np.copy()).long()
            pseudo_b = torch.from_numpy(pseudo_b_np.copy()).long()

            # 在 binary 前景中，标签大于 0 才表示该来源有效。
            pseudo_a_valid_mask = foreground_mask & (pseudo_a > 0)
            pseudo_b_valid_mask = foreground_mask & (pseudo_b > 0)

            # 双来源都给出实例归属的位置。
            dual_source_valid_mask = (
                pseudo_a_valid_mask & pseudo_b_valid_mask
            )

            output.update(
                {
                    "pseudo_a": pseudo_a,
                    "pseudo_b": pseudo_b,
                    "pseudo_a_valid_mask": pseudo_a_valid_mask,
                    "pseudo_b_valid_mask": pseudo_b_valid_mask,
                    "dual_source_valid_mask": dual_source_valid_mask,
                }
            )

        else:
            clean_np = self._read_instance_label(
                self._resolve_path(record["clean"])
            )

            clean = torch.from_numpy(clean_np.copy()).long()

            output.update(
                {
                    "clean": clean,
                    "clean_valid_mask": (
                        foreground_mask & (clean > 0)
                    ),
                }
            )

        return output


def build_dataloader(
    split: str,
    shuffle: Optional[bool] = None,
    validate_files: bool = True,
) -> DataLoader:
    """建立具有固定随机种子的 DataLoader。"""
    dataset = DSRVolumeDataset(
        split=split,
        validate_files=validate_files,
    )

    if shuffle is None:
        shuffle = split == "train"

    generator = torch.Generator()
    generator.manual_seed(CFG.random_seed)

    return DataLoader(
        dataset=dataset,
        batch_size=CFG.batch_size,
        shuffle=shuffle,
        num_workers=CFG.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


def write_test_volume(
    path: Path,
    volume: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    volume.astype(
        np.float32,
        copy=False,
    ).tofile(path)


def run_self_test() -> None:
    """
    使用临时 8×8×8 数据测试接口。

    不读取或修改项目 data 文件夹。
    """
    shape = (8, 8, 8)

    with tempfile.TemporaryDirectory(
        prefix="dsr_dataset_test_"
    ) as temporary_directory:
        root = Path(temporary_directory)
        manifest_path = root / "splits.json"

        binary = np.zeros(shape, dtype=np.float32)
        binary[1:7, 2:6, 2:6] = 1.0

        # A 和 B 故意使用不同实例编号。
        pseudo_a = np.zeros(shape, dtype=np.float32)
        pseudo_a[1:4, 2:6, 2:6] = 1
        pseudo_a[4:7, 2:6, 2:6] = 2

        pseudo_b = np.zeros(shape, dtype=np.float32)
        pseudo_b[1:4, 2:6, 2:6] = 11
        pseudo_b[4:7, 2:6, 2:6] = 27

        clean = np.zeros(shape, dtype=np.float32)
        clean[1:4, 2:6, 2:6] = 3
        clean[4:7, 2:6, 2:6] = 9

        sample_names = {
            "train": "syn_train",
            "val": "syn_val",
            "test": "syn_test",
        }

        for sample_id in sample_names.values():
            write_test_volume(
                root / "binary" / f"{sample_id}.dat",
                binary,
            )

        write_test_volume(
            root / "pseudo_a" / "syn_train.dat",
            pseudo_a,
        )
        write_test_volume(
            root / "pseudo_b" / "syn_train.dat",
            pseudo_b,
        )
        write_test_volume(
            root / "clean" / "syn_val.dat",
            clean,
        )
        write_test_volume(
            root / "clean" / "syn_test.dat",
            clean,
        )

        manifest = {
            "schema_version": 1,
            "volume_shape": list(shape),
            "splits": {
                "train": [
                    {
                        "sample_id": "syn_train",
                        "binary": "binary/syn_train.dat",
                        "pseudo_a": "pseudo_a/syn_train.dat",
                        "pseudo_b": "pseudo_b/syn_train.dat",
                    }
                ],
                "val": [
                    {
                        "sample_id": "syn_val",
                        "binary": "binary/syn_val.dat",
                        "clean": "clean/syn_val.dat",
                    }
                ],
                "test": [
                    {
                        "sample_id": "syn_test",
                        "binary": "binary/syn_test.dat",
                        "clean": "clean/syn_test.dat",
                    }
                ],
            },
        }

        manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        train_dataset = DSRVolumeDataset(
            split="train",
            manifest_path=manifest_path,
            data_root=root,
            volume_shape=shape,
        )

        val_dataset = DSRVolumeDataset(
            split="val",
            manifest_path=manifest_path,
            data_root=root,
            volume_shape=shape,
        )

        test_dataset = DSRVolumeDataset(
            split="test",
            manifest_path=manifest_path,
            data_root=root,
            volume_shape=shape,
        )

        train_sample = train_dataset[0]
        val_sample = val_dataset[0]
        test_sample = test_dataset[0]

        assert train_sample["binary"].shape == (1, 8, 8, 8)
        assert train_sample["pseudo_a"].shape == (8, 8, 8)
        assert train_sample["pseudo_b"].shape == (8, 8, 8)

        assert "clean" not in train_sample
        assert "pseudo_a" not in val_sample
        assert "pseudo_b" not in val_sample
        assert "pseudo_a" not in test_sample
        assert "pseudo_b" not in test_sample

        assert (
            train_sample["dual_source_valid_mask"].sum()
            == train_sample["foreground_mask"].sum()
        )

        print("DSRVolumeDataset self-test passed.")
        print(
            "train keys:",
            sorted(train_sample.keys()),
        )
        print(
            "val keys  :",
            sorted(val_sample.keys()),
        )
        print(
            "test keys :",
            sorted(test_sample.keys()),
        )


def inspect_real_split(split: str) -> None:
    """真实数据补齐后，用于查看一个样本的接口信息。"""
    dataset = DSRVolumeDataset(split=split)

    if len(dataset) == 0:
        raise RuntimeError(f"{split} 数据集为空")

    sample = dataset[0]

    print(f"split size: {len(dataset)}")
    print(f"sample_id : {sample['sample_id']}")

    for key, value in sample.items():
        if torch.is_tensor(value):
            print(
                f"{key:24s} "
                f"shape={tuple(value.shape)}, "
                f"dtype={value.dtype}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DSR-FIS Dataset 检查程序"
    )

    parser.add_argument(
        "action",
        choices=("self-test", "inspect"),
    )

    parser.add_argument(
        "--split",
        choices=VALID_SPLITS,
        default="train",
    )

    args = parser.parse_args()

    if args.action == "self-test":
        run_self_test()
    else:
        inspect_real_split(args.split)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import math
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from dsr_config import CFG


DEFAULT_SOURCE_DIR = (
    CFG.project_root
    / "data"
    / "datawithlabel"
    / "train_label"
    / "fault"
)


def expected_file_bytes(shape: Sequence[int]) -> int:
    """float32 三维体应占用的字节数。"""
    return math.prod(shape) * np.dtype(np.float32).itemsize


def discover_source_files(
    source_dir: Path,
    expected_count: int,
) -> List[Path]:
    """
    查找 0.dat 到 expected_count-1.dat。

    不依赖字符串排序，防止出现：
        0.dat, 1.dat, 10.dat, 100.dat, ...
    """
    source_dir = Path(source_dir).resolve()

    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"RANSAC 标签目录不存在：{source_dir}"
        )

    index_to_path: Dict[int, Path] = {}
    invalid_names = []
    duplicate_indices = []

    for path in source_dir.glob("*.dat"):
        try:
            index = int(path.stem)
        except ValueError:
            invalid_names.append(path.name)
            continue

        if index in index_to_path:
            duplicate_indices.append(index)
        else:
            index_to_path[index] = path

    if invalid_names:
        raise ValueError(
            "源目录中存在不能转换为整数编号的 .dat 文件："
            f"{invalid_names[:10]}"
        )

    if duplicate_indices:
        raise ValueError(
            f"源目录中存在重复数字编号：{duplicate_indices[:10]}"
        )

    expected_indices = set(range(expected_count))
    actual_indices = set(index_to_path)

    missing = sorted(expected_indices - actual_indices)
    unexpected = sorted(actual_indices - expected_indices)

    if missing:
        raise ValueError(
            f"RANSAC 标签缺少编号：{missing[:20]}"
        )

    if unexpected:
        raise ValueError(
            f"RANSAC 标签包含预期范围之外的编号："
            f"{unexpected[:20]}"
        )

    return [
        index_to_path[index]
        for index in range(expected_count)
    ]


def read_instance_label(
    path: Path,
    shape: Sequence[int],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    读取并检查一个实例标签。

    约定：
        background = 0
        fault instances = 1, 2, 3, ...
    """
    path = Path(path)
    expected_voxels = math.prod(shape)
    expected_bytes = expected_file_bytes(shape)

    actual_bytes = path.stat().st_size

    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{path} 文件大小错误："
            f"期望 {expected_bytes} 字节，"
            f"实际 {actual_bytes} 字节"
        )

    flat = np.fromfile(path, dtype=np.float32)

    if flat.size != expected_voxels:
        raise ValueError(
            f"{path} 体素数错误："
            f"期望 {expected_voxels}，实际 {flat.size}"
        )

    if not np.isfinite(flat).all():
        raise ValueError(
            f"{path} 中包含 NaN 或 Inf"
        )

    rounded = np.rint(flat)

    if not np.array_equal(flat, rounded):
        bad_values = np.unique(
            flat[flat != rounded]
        )[:10]

        raise ValueError(
            f"{path} 不是整数实例标签，"
            f"异常值示例：{bad_values.tolist()}"
        )

    if np.any(flat < 0):
        raise ValueError(
            f"{path} 中包含负数实例编号"
        )

    positive_ids = np.unique(flat[flat > 0])
    foreground_voxels = int(np.count_nonzero(flat))

    statistics = {
        "instances": int(positive_ids.size),
        "max_label": int(flat.max()),
        "foreground_voxels": foreground_voxels,
        "foreground_fraction": (
            foreground_voxels / expected_voxels
        ),
    }

    return flat, statistics


def validate_existing_array(
    path: Path,
    expected: np.ndarray,
    description: str,
) -> None:
    """
    检查已存在的目标文件。

    本程序不会覆盖目标文件；只有内容完全一致才允许跳过。
    """
    actual = np.fromfile(path, dtype=np.float32)

    if actual.shape != expected.shape:
        raise RuntimeError(
            f"已有 {description} 文件大小不一致：{path}"
        )

    if not np.array_equal(actual, expected):
        raise RuntimeError(
            f"已有 {description} 文件内容与源数据不一致："
            f"{path}\n"
            "为防止覆盖数据，程序已经停止。"
        )


def atomic_copy(source: Path, target: Path) -> None:
    """通过临时文件复制，避免留下不完整目标文件。"""
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        shutil.copyfile(source, temporary_path)

        if target.exists():
            raise FileExistsError(
                f"创建目标前发现同名文件：{target}"
            )

        temporary_path.rename(target)

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


def create_pseudo_a(
    source: Path,
    target: Path,
    source_flat: np.ndarray,
    label_mode: str,
) -> str:
    """
    创建 pseudo_a 文件。

    hardlink:
        不额外占用约 1.6 GB 标签空间，但源文件与目标文件
        指向同一份磁盘数据。

    copy:
        完整复制，磁盘占用较大，但相互独立。
    """
    if target.exists():
        validate_existing_array(
            target,
            source_flat,
            description="pseudo_a",
        )
        return "verified_existing"

    target.parent.mkdir(parents=True, exist_ok=True)

    if label_mode == "hardlink":
        try:
            os.link(source, target)
        except OSError as error:
            raise RuntimeError(
                "创建硬链接失败。可以改用：\n"
                "python dsr_migrate_data.py "
                "migrate-ransac --label-mode copy --apply"
            ) from error

        return "hardlinked"

    if label_mode == "copy":
        atomic_copy(source, target)
        return "copied"

    raise ValueError(
        f"不支持的 label_mode：{label_mode}"
    )


def create_binary(
    target: Path,
    binary_flat: np.ndarray,
) -> str:
    """原子写入严格由 0 和 1 组成的 float32 二值体。"""
    if target.exists():
        validate_existing_array(
            target,
            binary_flat,
            description="binary",
        )
        return "verified_existing"

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            binary_flat.tofile(temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        if target.exists():
            raise FileExistsError(
                f"创建目标前发现同名文件：{target}"
            )

        temporary_path.rename(target)

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    return "created"


def inspect_ransac_labels(
    source_dir: Path,
    shape: Sequence[int],
    expected_count: int,
    display_limit: int = 8,
) -> None:
    """检查全部 RANSAC 标签并输出统计信息。"""
    source_files = discover_source_files(
        source_dir,
        expected_count,
    )

    all_statistics = []

    for path in source_files:
        _, statistics = read_instance_label(path, shape)
        all_statistics.append(statistics)

    instance_counts = np.asarray(
        [item["instances"] for item in all_statistics],
        dtype=np.float64,
    )

    foreground_fractions = np.asarray(
        [
            item["foreground_fraction"]
            for item in all_statistics
        ],
        dtype=np.float64,
    )

    print("RANSAC label inspection passed.")
    print(f"source directory       : {Path(source_dir).resolve()}")
    print(f"number of volumes      : {len(source_files)}")
    print(f"volume shape           : {tuple(shape)}")
    print(
        "instance count range  : "
        f"{int(instance_counts.min())} - "
        f"{int(instance_counts.max())}"
    )
    print(
        "mean instance count   : "
        f"{instance_counts.mean():.3f}"
    )
    print(
        "foreground range      : "
        f"{foreground_fractions.min():.6f} - "
        f"{foreground_fractions.max():.6f}"
    )

    shown = min(display_limit, len(source_files))

    if shown > 0:
        print()
        print("Examples:")

        for index in range(shown):
            path = source_files[index]
            statistics = all_statistics[index]

            print(
                f"  {path.name:>8s} -> "
                f"syn_{index:04d}.dat, "
                f"instances={statistics['instances']}, "
                f"foreground="
                f"{statistics['foreground_voxels']}"
            )


def migrate_ransac_labels(
    source_dir: Path,
    data_root: Path,
    shape: Sequence[int],
    expected_count: int,
    label_mode: str,
) -> Counter:
    """
    执行映射：

        train_label/fault/0.dat
            -> dsr_fis/pseudo_a/syn_0000.dat
            -> dsr_fis/binary/syn_0000.dat
    """
    source_files = discover_source_files(
        source_dir,
        expected_count,
    )

    data_root = Path(data_root).resolve()
    pseudo_a_dir = data_root / CFG.pseudo_a_dir_name
    binary_dir = data_root / CFG.binary_dir_name

    pseudo_a_dir.mkdir(parents=True, exist_ok=True)
    binary_dir.mkdir(parents=True, exist_ok=True)

    summary = Counter()

    for index, source_path in enumerate(source_files):
        sample_id = f"syn_{index:04d}"
        target_name = f"{sample_id}.dat"

        source_flat, _ = read_instance_label(
            source_path,
            shape,
        )

        binary_flat = (
            source_flat > 0
        ).astype(np.float32, copy=False)

        pseudo_a_status = create_pseudo_a(
            source=source_path,
            target=pseudo_a_dir / target_name,
            source_flat=source_flat,
            label_mode=label_mode,
        )

        binary_status = create_binary(
            target=binary_dir / target_name,
            binary_flat=binary_flat,
        )

        summary[f"pseudo_a_{pseudo_a_status}"] += 1
        summary[f"binary_{binary_status}"] += 1

        completed = index + 1

        if completed % 25 == 0 or completed == expected_count:
            print(
                f"[{completed:03d}/{expected_count:03d}] "
                f"已处理 {target_name}"
            )

    return summary


def verify_migration(
    source_dir: Path,
    data_root: Path,
    shape: Sequence[int],
    expected_count: int,
) -> Dict[str, int]:
    """逐体素核验 pseudo_a 和 binary。"""
    source_files = discover_source_files(
        source_dir,
        expected_count,
    )

    data_root = Path(data_root).resolve()
    pseudo_a_dir = data_root / CFG.pseudo_a_dir_name
    binary_dir = data_root / CFG.binary_dir_name

    hardlink_count = 0

    for index, source_path in enumerate(source_files):
        file_name = f"syn_{index:04d}.dat"
        pseudo_a_path = pseudo_a_dir / file_name
        binary_path = binary_dir / file_name

        if not pseudo_a_path.is_file():
            raise FileNotFoundError(
                f"缺少 pseudo_a：{pseudo_a_path}"
            )

        if not binary_path.is_file():
            raise FileNotFoundError(
                f"缺少 binary：{binary_path}"
            )

        source_flat, _ = read_instance_label(
            source_path,
            shape,
        )

        validate_existing_array(
            pseudo_a_path,
            source_flat,
            description="pseudo_a",
        )

        expected_binary = (
            source_flat > 0
        ).astype(np.float32, copy=False)

        validate_existing_array(
            binary_path,
            expected_binary,
            description="binary",
        )

        binary_values = np.unique(
            np.fromfile(binary_path, dtype=np.float32)
        )

        if not set(binary_values.tolist()).issubset(
            {0.0, 1.0}
        ):
            raise RuntimeError(
                f"{binary_path} 不是严格二值文件"
            )

        if os.path.samefile(source_path, pseudo_a_path):
            hardlink_count += 1

    return {
        "verified_volumes": expected_count,
        "hardlinked_labels": hardlink_count,
        "independent_labels": (
            expected_count - hardlink_count
        ),
    }


def self_test() -> None:
    """使用小体数据测试映射、二值化、硬链接和重复执行。"""
    shape = (4, 5, 6)
    expected_count = 3

    with tempfile.TemporaryDirectory(
        prefix="dsr_migration_test_"
    ) as temporary_directory:
        root = Path(temporary_directory)
        source_dir = root / "source_fault"
        data_root = root / "dsr_fis"

        source_dir.mkdir(parents=True)

        expected_labels = []

        for index in range(expected_count):
            label = np.zeros(shape, dtype=np.float32)

            label[1, 1:4, 1:3] = 1
            label[2, 1:4, 3:5] = 2

            if index >= 1:
                label[3, 0:2, 0:2] = 3

            if index == 2:
                label[0, 3:5, 4:6] = 4

            label.tofile(source_dir / f"{index}.dat")
            expected_labels.append(label)

        first_summary = migrate_ransac_labels(
            source_dir=source_dir,
            data_root=data_root,
            shape=shape,
            expected_count=expected_count,
            label_mode="hardlink",
        )

        verification = verify_migration(
            source_dir=source_dir,
            data_root=data_root,
            shape=shape,
            expected_count=expected_count,
        )

        for index, expected_label in enumerate(
            expected_labels
        ):
            pseudo_a = np.fromfile(
                data_root
                / CFG.pseudo_a_dir_name
                / f"syn_{index:04d}.dat",
                dtype=np.float32,
            ).reshape(shape)

            binary = np.fromfile(
                data_root
                / CFG.binary_dir_name
                / f"syn_{index:04d}.dat",
                dtype=np.float32,
            ).reshape(shape)

            if not np.array_equal(
                pseudo_a,
                expected_label,
            ):
                raise AssertionError(
                    "pseudo_a 与源标签不一致"
                )

            if not np.array_equal(
                binary,
                (expected_label > 0).astype(np.float32),
            ):
                raise AssertionError(
                    "binary 生成结果错误"
                )

        second_summary = migrate_ransac_labels(
            source_dir=source_dir,
            data_root=data_root,
            shape=shape,
            expected_count=expected_count,
            label_mode="hardlink",
        )

        if first_summary["pseudo_a_hardlinked"] != 3:
            raise AssertionError(
                "第一次执行没有正确创建硬链接"
            )

        if first_summary["binary_created"] != 3:
            raise AssertionError(
                "第一次执行没有正确创建 binary"
            )

        if (
            second_summary[
                "pseudo_a_verified_existing"
            ]
            != 3
        ):
            raise AssertionError(
                "重复执行时没有核验已有 pseudo_a"
            )

        if (
            second_summary["binary_verified_existing"]
            != 3
        ):
            raise AssertionError(
                "重复执行时没有核验已有 binary"
            )

        print("DSR data migration self-test passed.")
        print(
            "source volumes retained :",
            len(list(source_dir.glob("*.dat"))) == 3,
        )
        print(
            "pseudo_a hardlinks      :",
            verification["hardlinked_labels"],
        )
        print(
            "binary volumes created  :",
            first_summary["binary_created"],
        )
        print(
            "second run idempotent   :",
            second_summary[
                "binary_verified_existing"
            ]
            == 3,
        )
        print("seismic volumes used    : False")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "将现有 RANSAC 实例标签安全接入 DSR-FIS"
        )
    )

    parser.add_argument(
        "command",
        choices=(
            "self-test",
            "inspect",
            "migrate-ransac",
            "verify-ransac",
        ),
    )

    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="现有 RANSAC fault 标签目录",
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=CFG.data_root,
        help="DSR-FIS 数据根目录",
    )

    parser.add_argument(
        "--label-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
        help=(
            "pseudo_a 使用硬链接还是独立复制；"
            "默认 hardlink"
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="inspect 时显示多少个样本示例",
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="真正执行迁移；没有此参数时只显示计划",
    )

    return parser


def main() -> None:
    parser = build_argument_parser()
    arguments = parser.parse_args()

    if arguments.command == "self-test":
        self_test()
        return

    expected_count = (
        CFG.train_size
        + CFG.val_size
        + CFG.test_size
    )

    source_dir = arguments.source_dir.resolve()
    data_root = arguments.data_root.resolve()

    if arguments.command == "inspect":
        inspect_ransac_labels(
            source_dir=source_dir,
            shape=CFG.volume_shape,
            expected_count=expected_count,
            display_limit=arguments.limit,
        )
        return

    if arguments.command == "migrate-ransac":
        source_files = discover_source_files(
            source_dir,
            expected_count,
        )

        if not arguments.apply:
            print("Migration plan only; no files were written.")
            print(f"source directory : {source_dir}")
            print(f"target data root : {data_root}")
            print(f"number of labels : {len(source_files)}")
            print(f"label mode       : {arguments.label_mode}")
            print()
            print(
                "Mapping example:"
            )
            print(
                f"  {source_files[0]}"
            )
            print(
                "    -> "
                f"{data_root / CFG.pseudo_a_dir_name / 'syn_0000.dat'}"
            )
            print(
                "    -> "
                f"{data_root / CFG.binary_dir_name / 'syn_0000.dat'}"
            )
            print()
            print(
                "确认后添加 --apply 才会真正写入。"
            )
            return

        summary = migrate_ransac_labels(
            source_dir=source_dir,
            data_root=data_root,
            shape=CFG.volume_shape,
            expected_count=expected_count,
            label_mode=arguments.label_mode,
        )

        print()
        print("RANSAC migration completed.")

        for key in sorted(summary):
            print(f"{key:28s}: {summary[key]}")

        return

    if arguments.command == "verify-ransac":
        verification = verify_migration(
            source_dir=source_dir,
            data_root=data_root,
            shape=CFG.volume_shape,
            expected_count=expected_count,
        )

        print("RANSAC migration verification passed.")

        for key, value in verification.items():
            print(f"{key:22s}: {value}")

        return

    raise RuntimeError(
        f"未处理的命令：{arguments.command}"
    )


if __name__ == "__main__":
    main()
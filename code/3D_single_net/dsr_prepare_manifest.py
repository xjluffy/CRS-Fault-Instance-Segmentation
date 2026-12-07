import argparse
import csv
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from dsr_config import CFG


METADATA_COLUMNS = (
    "sample_id",
    "group_id",
    "difficulty",
    "fault_count_bin",
)


def canonical_sample_ids() -> List[str]:
    """生成 syn_0000 到 syn_0219。"""
    total = CFG.train_size + CFG.val_size + CFG.test_size
    return [f"syn_{index:04d}" for index in range(total)]


def init_layout() -> None:
    """
    创建目录结构和 metadata.csv 模板。

    不复制、不移动现有数据，也不会覆盖已有 metadata.csv。
    """
    required_directories = (
        CFG.data_root,
        CFG.binary_dir,
        CFG.pseudo_a_dir,
        CFG.pseudo_b_dir,
        CFG.clean_dir,
    )

    for directory in required_directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"[目录已就绪] {directory}")

    if CFG.metadata_path.exists():
        print(f"[保留已有文件] {CFG.metadata_path}")
    else:
        with CFG.metadata_path.open(
            mode="w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=METADATA_COLUMNS,
            )
            writer.writeheader()

            for sample_id in canonical_sample_ids():
                writer.writerow(
                    {
                        "sample_id": sample_id,
                        "group_id": "",
                        "difficulty": "",
                        "fault_count_bin": "",
                    }
                )

        print(f"[已创建模板] {CFG.metadata_path}")

    print()
    print("标签来源约定：")
    print("  pseudo_a = RANSAC")
    print("  pseudo_b = MC-DBRG")
    print("  clean    = 人工修订的 validation/test 真值")


def load_metadata() -> List[Dict[str, str]]:
    """读取并检查 metadata.csv。"""
    if not CFG.metadata_path.is_file():
        raise FileNotFoundError(
            f"没有找到 {CFG.metadata_path}，请先运行 init"
        )

    with CFG.metadata_path.open(
        mode="r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        fieldnames = set(reader.fieldnames or [])
        missing_columns = set(METADATA_COLUMNS) - fieldnames

        if missing_columns:
            raise ValueError(
                f"metadata.csv 缺少字段：{sorted(missing_columns)}"
            )

        rows = []

        for raw_row in reader:
            row = {
                key: (raw_row.get(key) or "").strip()
                for key in METADATA_COLUMNS
            }
            rows.append(row)

    expected_ids = set(canonical_sample_ids())
    actual_ids = [row["sample_id"] for row in rows]

    duplicate_ids = [
        sample_id
        for sample_id, count in Counter(actual_ids).items()
        if count > 1
    ]

    if duplicate_ids:
        raise ValueError(
            f"metadata.csv 中存在重复 sample_id：{duplicate_ids[:10]}"
        )

    actual_id_set = set(actual_ids)

    missing_ids = sorted(expected_ids - actual_id_set)
    unexpected_ids = sorted(actual_id_set - expected_ids)

    if missing_ids:
        raise ValueError(
            f"metadata.csv 缺少样本：{missing_ids[:10]}"
        )

    if unexpected_ids:
        raise ValueError(
            f"metadata.csv 中存在未知样本：{unexpected_ids[:10]}"
        )

    required_values = (
        "group_id",
        "difficulty",
        "fault_count_bin",
    )

    incomplete_rows = []

    for row in rows:
        empty_fields = [
            field
            for field in required_values
            if not row[field]
        ]

        if empty_fields:
            incomplete_rows.append(
                f"{row['sample_id']} 缺少 {empty_fields}"
            )

    if incomplete_rows:
        preview = "\n".join(incomplete_rows[:10])
        raise ValueError(
            "metadata.csv 尚未填写完整，例如：\n"
            f"{preview}\n"
            "填写完成后才能生成 splits.json。"
        )

    return sorted(rows, key=lambda item: item["sample_id"])


def check_strata(rows: Sequence[Dict[str, str]]) -> None:
    """
    检查分层类别是否有足够样本。

    分层类别由 difficulty 和 fault_count_bin 共同组成。
    """
    strata = [
        f"{row['difficulty']}__{row['fault_count_bin']}"
        for row in rows
    ]

    counts = Counter(strata)

    too_small = {
        name: count
        for name, count in counts.items()
        if count < 10
    }

    if too_small:
        raise ValueError(
            "以下分层类别少于 10 个样本，无法稳定分成 10 折："
            f"{too_small}。请合并过细的 difficulty 或 fault_count_bin。"
        )


def make_record(
    sample_id: str,
    split_name: str,
    metadata: Optional[Dict[str, str]] = None,
) -> Dict:
    """
    为 splits.json 创建单个样本记录。

    train 记录只包含伪标签，不包含 clean 路径；
    val/test 记录只包含 clean 路径，不包含伪标签路径。
    """
    file_name = f"{sample_id}.dat"

    record = {
        "sample_id": sample_id,
        "binary": f"{CFG.binary_dir_name}/{file_name}",
    }

    # 固定顺序划分不依赖尚未填写的metadata。若以后补充了真实元数据，
    # 可将非空字段写入清单，但绝不编造difficulty或group_id。
    if metadata is not None:
        for key in ("group_id", "difficulty", "fault_count_bin"):
            value = (metadata.get(key) or "").strip()

            if value:
                record[key] = value

    if split_name == "train":
        record["pseudo_a"] = (
            f"{CFG.pseudo_a_dir_name}/{file_name}"
        )
        record["pseudo_b"] = (
            f"{CFG.pseudo_b_dir_name}/{file_name}"
        )
    else:
        record["clean"] = (
            f"{CFG.clean_dir_name}/{file_name}"
        )

    return record


def write_json_atomic(path: Path, payload: Dict) -> None:
    """在同一目录写临时文件后原子替换，避免中断留下半个清单。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(
                payload,
                temporary_file,
                ensure_ascii=False,
                indent=2,
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def build_manifest() -> None:
    """
    按人工clean标签的既定编号生成固定180/20/20划分。

    train: syn_0000 .. syn_0179
    val  : syn_0180 .. syn_0199
    test : syn_0200 .. syn_0219

    这是用户确认的实验划分，不使用随机数、metadata分层或交叉验证；
    因此重复运行会得到完全相同的清单。
    """
    sample_ids = canonical_sample_ids()
    expected_total = CFG.train_size + CFG.val_size + CFG.test_size

    if len(sample_ids) != expected_total:
        raise RuntimeError(
            f"规范样本编号应为{expected_total}个，实际为{len(sample_ids)}"
        )

    train_end = CFG.train_size
    val_end = train_end + CFG.val_size
    train_ids = sample_ids[:train_end]
    val_ids = sample_ids[train_end:val_end]
    test_ids = sample_ids[val_end:]

    if train_ids[0] != "syn_0000" or train_ids[-1] != "syn_0179":
        raise RuntimeError("训练集编号范围不是syn_0000..syn_0179")

    if val_ids[0] != "syn_0180" or val_ids[-1] != "syn_0199":
        raise RuntimeError("验证集编号范围不是syn_0180..syn_0199")

    if test_ids[0] != "syn_0200" or test_ids[-1] != "syn_0219":
        raise RuntimeError("测试集编号范围不是syn_0200..syn_0219")

    splits = {
        split_name: [
            make_record(sample_id, split_name)
            for sample_id in ids
        ]
        for split_name, ids in (
            ("train", train_ids),
            ("val", val_ids),
            ("test", test_ids),
        )
    }

    manifest = {
        "schema_version": 2,
        "random_seed": CFG.random_seed,
        "volume_shape": list(CFG.volume_shape),
        "dtype": "float32",
        "background_label": 0,
        "source_mapping": {
            "pseudo_a": "RANSAC",
            "pseudo_b": "MC-DBRG",
            "clean": "manual_correction",
        },
        "split_method": {
            "name": "fixed_sequential_manual_clean_holdout",
            "shuffle": False,
            "train_range": ["syn_0000", "syn_0179"],
            "validation_range": ["syn_0180", "syn_0199"],
            "test_range": ["syn_0200", "syn_0219"],
            "reason": "user_confirmed_manual_clean_split",
        },
        "splits": splits,
    }

    write_json_atomic(CFG.split_manifest_path, manifest)

    print(f"[已生成] {CFG.split_manifest_path}")
    print(f"train: {len(splits['train'])}")
    print(f"val  : {len(splits['val'])}")
    print(f"test : {len(splits['test'])}")


def check_manifest_files() -> None:
    """
    数据补齐后，检查 manifest 引用的文件是否存在、大小是否正确。
    """
    if not CFG.split_manifest_path.is_file():
        raise FileNotFoundError(
            f"没有找到 {CFG.split_manifest_path}，请先运行 build"
        )

    manifest = json.loads(
        CFG.split_manifest_path.read_text(encoding="utf-8")
    )

    expected_counts = {
        "train": CFG.train_size,
        "val": CFG.val_size,
        "test": CFG.test_size,
    }

    expected_bytes = (
        math.prod(CFG.volume_shape) * 4
    )

    errors = []

    for split_name, expected_count in expected_counts.items():
        records = manifest["splits"].get(split_name, [])

        if len(records) != expected_count:
            errors.append(
                f"{split_name} 应为 {expected_count} 个样本，"
                f"实际为 {len(records)}"
            )

        for record in records:
            required_keys = ["binary"]

            if split_name == "train":
                required_keys.extend(["pseudo_a", "pseudo_b"])
            else:
                required_keys.append("clean")

            for key in required_keys:
                relative_path = record.get(key)

                if not relative_path:
                    errors.append(
                        f"{split_name}/{record['sample_id']} "
                        f"缺少字段 {key}"
                    )
                    continue

                file_path = CFG.data_root / Path(relative_path)

                if not file_path.is_file():
                    errors.append(f"文件不存在：{file_path}")
                    continue

                actual_bytes = file_path.stat().st_size

                if actual_bytes != expected_bytes:
                    errors.append(
                        f"文件大小错误：{file_path}，"
                        f"应为 {expected_bytes} 字节，"
                        f"实际为 {actual_bytes} 字节"
                    )

    if errors:
        preview = "\n".join(errors[:30])
        raise RuntimeError(
            f"数据检查失败，共发现 {len(errors)} 个问题：\n"
            f"{preview}"
        )

    print("所有 manifest 文件均存在，尺寸检查通过。")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="准备 DSR-FIS 数据目录和固定划分清单"
    )

    parser.add_argument(
        "action",
        choices=("init", "build", "check"),
        help=(
            "init: 初始化目录；"
            "build: 生成固定180/20/20 splits.json；"
            "check: 检查数据完整性"
        ),
    )

    args = parser.parse_args()

    CFG.validate()

    if args.action == "init":
        init_layout()
    elif args.action == "build":
        build_manifest()
    elif args.action == "check":
        check_manifest_files()


if __name__ == "__main__":
    main()

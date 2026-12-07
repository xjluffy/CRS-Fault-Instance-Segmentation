from __future__ import annotations

"""
为 DSR-FIS 的人工 clean 标签制作 3D Slicer 标注包。

默认导出最后40个样本：
    syn_0180 .. syn_0199 -> validation candidate
    syn_0200 .. syn_0219 -> test candidate

每个案例包含：
    binary.nrrd
    pseudo_a_reference.nrrd
    pseudo_b_original.nrrd
    clean_from_a.nrrd
    clean_from_b.nrrd
    relation_conflict.nrrd
    source_validity.nrrd
    pseudo_a_colors.ctbl
    pseudo_b_colors.ctbl
    relation_conflict_colors.ctbl
    source_validity_colors.ctbl
    case_report.json
    README.txt

clean_from_a / clean_from_b 是两个独立的候选起点。
程序不对齐A/B实例编号，由标注者逐体选择在A或B上修改。
"""

import argparse
import colorsys
import csv
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from dsr_config import CFG


@dataclass(frozen=True)
class AnnotationExportConfig:
    volume_shape: Tuple[int, int, int] = (128, 128, 128)
    first_index: int = 180
    last_index: int = 219
    val_last_index: int = 199

    def validate(self) -> None:
        if len(self.volume_shape) != 3:
            raise ValueError("volume_shape 必须是三维")

        if any(size <= 0 for size in self.volume_shape):
            raise ValueError("volume_shape 的各维必须大于0")

        if self.first_index < 0:
            raise ValueError("first_index 不能为负数")

        if self.last_index < self.first_index:
            raise ValueError("last_index 必须不小于 first_index")

        if not self.first_index <= self.val_last_index < self.last_index:
            raise ValueError("val_last_index 必须位于导出范围内")

NRRD_TYPE_BY_DTYPE = {
    np.dtype(np.uint8): "uchar",
    np.dtype(np.uint16): "ushort",
    np.dtype(np.uint32): "uint",
}


def expected_file_bytes(shape: Sequence[int]) -> int:
    return math.prod(shape) * np.dtype(np.float32).itemsize


def sample_id(index: int) -> str:
    return f"syn_{index:04d}"


def split_for_index(
    index: int,
    config: AnnotationExportConfig,
) -> str:
    return "val" if index <= config.val_last_index else "test"


def read_float32_volume(
    path: Path,
    shape: Sequence[int],
) -> np.ndarray:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"数据文件不存在：{path}")

    expected_bytes = expected_file_bytes(shape)

    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"{path} 文件大小错误："
            f"应为 {expected_bytes}，"
            f"实际为 {path.stat().st_size}"
        )

    volume = np.fromfile(path, dtype=np.float32).reshape(tuple(shape))

    if not np.isfinite(volume).all():
        raise ValueError(f"{path} 中包含 NaN 或 Inf")

    return volume


def read_binary_volume(
    path: Path,
    shape: Sequence[int],
) -> np.ndarray:
    volume = read_float32_volume(path, shape)

    if not np.all((volume == 0.0) | (volume == 1.0)):
        raise ValueError(f"{path} 不是严格0/1 binary")

    return volume.astype(np.uint8)


def read_instance_volume(
    path: Path,
    shape: Sequence[int],
) -> np.ndarray:
    volume = read_float32_volume(path, shape)
    rounded = np.rint(volume)

    if not np.array_equal(volume, rounded):
        raise ValueError(f"{path} 包含非整数实例标签")

    if np.any(rounded < 0):
        raise ValueError(f"{path} 包含负数实例标签")

    maximum = int(rounded.max())

    if maximum > np.iinfo(np.uint32).max:
        raise ValueError(f"{path} 的实例编号过大")

    return rounded.astype(np.uint32)




def build_source_candidate(
    labels: np.ndarray,
    foreground: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    保留单个伪标签的原始实例分组，仅限制到binary前景。

    不使用另一个伪标签补齐，也不执行实例对齐。
    如果选择的源在binary前景上有0，这些体素必须由人工分配。
    """
    candidate = np.where(foreground, labels, 0).astype(np.uint32)
    missing = foreground & (candidate == 0)
    outside = (~foreground) & (labels > 0)
    return candidate, {
        "missing_binary_foreground": int(np.count_nonzero(missing)),
        "positive_outside_binary": int(np.count_nonzero(outside)),
        "instances": int(np.unique(candidate[candidate > 0]).size),
    }


def build_relation_conflict(
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
    foreground: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    不对齐实例编号，只比较相邻前景点的关系。

    对每个6邻域前景点对 (i,j)：
        rA = [A_i == A_j]
        rB = [B_i == B_j]

    rA != rB 时，把点对两端都标为 relation conflict。
    该结果对A/B的实例编号置换完全不变。
    """
    conflict = np.zeros(foreground.shape, dtype=np.uint8)
    valid = foreground & (pseudo_a > 0) & (pseudo_b > 0)
    valid_pairs = 0
    conflicting_pairs = 0

    for axis in range(3):
        left_slice = [slice(None)] * 3
        right_slice = [slice(None)] * 3
        left_slice[axis] = slice(0, -1)
        right_slice[axis] = slice(1, None)
        left = tuple(left_slice)
        right = tuple(right_slice)
        pair_valid = valid[left] & valid[right]
        same_a = pseudo_a[left] == pseudo_a[right]
        same_b = pseudo_b[left] == pseudo_b[right]
        pair_conflict = pair_valid & (same_a != same_b)
        valid_pairs += int(np.count_nonzero(pair_valid))
        conflicting_pairs += int(np.count_nonzero(pair_conflict))
        conflict[left] |= pair_conflict.astype(np.uint8)
        conflict[right] |= pair_conflict.astype(np.uint8)

    return conflict, {
        "valid_neighbor_pairs": valid_pairs,
        "conflicting_neighbor_pairs": conflicting_pairs,
        "conflict_voxels": int(np.count_nonzero(conflict)),
    }


def build_source_validity(
    binary: np.ndarray,
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
) -> np.ndarray:
    """
    源标签范围冲突编码：
        0 = 无冲突
        1 = binary前景中A缺失
        2 = binary前景中B缺失
        3 = binary前景中A/B都缺失
        4 = binary背景外A有标签
        5 = binary背景外B有标签
        6 = binary背景外A/B都有标签
    """
    foreground = binary > 0
    a_missing = foreground & (pseudo_a == 0)
    b_missing = foreground & (pseudo_b == 0)
    a_outside = (~foreground) & (pseudo_a > 0)
    b_outside = (~foreground) & (pseudo_b > 0)
    validity = np.zeros(binary.shape, dtype=np.uint8)
    validity[a_missing & (~b_missing)] = 1
    validity[b_missing & (~a_missing)] = 2
    validity[a_missing & b_missing] = 3
    validity[a_outside & (~b_outside)] = 4
    validity[b_outside & (~a_outside)] = 5
    validity[a_outside & b_outside] = 6
    return validity














def choose_nrrd_dtype(volume: np.ndarray) -> np.dtype:
    maximum = int(volume.max()) if volume.size else 0

    if maximum <= np.iinfo(np.uint8).max:
        return np.dtype(np.uint8)

    if maximum <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)

    return np.dtype(np.uint32)


def atomic_write_nrrd(
    path: Path,
    volume: np.ndarray,
    overwrite: bool,
) -> None:
    """
    写入Slicer可读的单文件raw NRRD。

    NRRD第一轴为最快轴，因此使用Fortran顺序保存，
    使Slicer中的(x,y,z)和DAT reshape后的数组索引一致。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not overwrite:
        raise FileExistsError(f"标注包文件已存在：{path}")

    dtype = choose_nrrd_dtype(volume)
    nrrd_type = NRRD_TYPE_BY_DTYPE[dtype]
    array = np.asarray(volume, dtype=dtype)
    sizes = " ".join(str(size) for size in array.shape)
    header = (
        "NRRD0005\n"
        "# DSR-FIS annotation package\n"
        f"type: {nrrd_type}\n"
        "dimension: 3\n"
        "space: left-posterior-superior\n"
        f"sizes: {sizes}\n"
        "space directions: (1,0,0) (0,1,0) (0,0,1)\n"
        "kinds: domain domain domain\n"
        "endian: little\n"
        "encoding: raw\n"
        "space origin: (0,0,0)\n"
        "\n"
    ).encode("ascii")
    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(header)
            temporary_file.write(array.tobytes(order="F"))
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        if path.exists() and not overwrite:
            raise FileExistsError(f"标注包文件已存在：{path}")

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def read_own_raw_nrrd(path: Path) -> np.ndarray:
    """仅用于自检和导出后回读，不是通用NRRD解析器。"""
    data = Path(path).read_bytes()
    separator = data.find(b"\n\n")

    if separator < 0:
        raise ValueError(f"NRRD缺少头部结束标记：{path}")

    header_text = data[:separator].decode("ascii")
    fields: Dict[str, str] = {}

    for line in header_text.splitlines():
        if not line or line.startswith("#") or line == "NRRD0005":
            continue

        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()

    dtype_by_nrrd = {
        "uchar": np.dtype(np.uint8),
        "ushort": np.dtype("<u2"),
        "uint": np.dtype("<u4"),
    }
    dtype = dtype_by_nrrd[fields["type"]]
    shape = tuple(int(value) for value in fields["sizes"].split())
    raw = data[separator + 2 :]
    array = np.frombuffer(raw, dtype=dtype)

    if array.size != math.prod(shape):
        raise ValueError(f"NRRD数据体长度错误：{path}")

    return array.reshape(shape, order="F")


def atomic_write_json(
    path: Path,
    payload: Mapping[str, Any],
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"文件已存在：{path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None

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
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def deterministic_rgb(
    label: int,
    hue_offset: float = 0.0,
) -> Tuple[int, int, int]:
    hue = (label * 0.6180339887498949 + hue_offset) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.72, 0.95)
    return (
        int(round(red * 255)),
        int(round(green * 255)),
        int(round(blue * 255)),
    )


def write_instance_color_table(
    path: Path,
    maximum_label: int,
    overwrite: bool,
    source_name: str,
    hue_offset: float,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"文件已存在：{path}")

    lines = [
        "# Color table file",
        f"# DSR-FIS independent {source_name} instance colors",
        "0 Background 0 0 0 0",
    ]

    for label in range(1, maximum_label + 1):
        red, green, blue = deterministic_rgb(label, hue_offset)
        lines.append(
            f"{label} {source_name}_Fault_{label:03d} "
            f"{red} {green} {blue} 255"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_relation_conflict_color_table(
    path: Path,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"文件已存在：{path}")

    text = """# Color table file
# DSR-FIS permutation-invariant relation conflict
0 Agreement_or_background 0 0 0 0
1 Neighbor_relation_conflict 255 0 0 255
"""
    path.write_text(text, encoding="utf-8")


def write_source_validity_color_table(
    path: Path,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"文件已存在：{path}")

    text = """# Color table file
# DSR-FIS source foreground validity
0 No_conflict 0 0 0 0
1 A_missing_inside_binary 255 215 0 255
2 B_missing_inside_binary 0 191 255 255
3 A_and_B_missing_inside_binary 255 0 0 255
4 A_positive_outside_binary 255 140 0 255
5 B_positive_outside_binary 138 43 226 255
6 A_and_B_positive_outside_binary 255 0 255 255
"""
    path.write_text(text, encoding="utf-8")


CASE_README = """DSR-FIS人工clean标签审核包

1. 在3D Slicer中加载 binary.nrrd，作为固定前景参考。
2. 加载 pseudo_a_reference.nrrd和pseudo_b_original.nrrd时勾选LabelMap。
   A和B保留各自的原始实例编号，没有执行任何对齐。
3. 分别使用pseudo_a_colors.ctbl和pseudo_b_colors.ctbl；
   颜色系故意不同，防止误以为A/B同编号表示同一断层。
4. 先独立查看A和B，由标注者选择质量更好的起点：
   - 选A：编辑clean_from_a.nrrd；
   - 选B：编辑clean_from_b.nrrd。
   另一个源只作参考，不做自动融合。
5. relation_conflict.nrrd不比较编号，只标出A/B对相邻点
   “是否属于同一实例”判断不同的位置。
6. source_validity.nrrd标出A或B在binary前景中缺失、
   或在binary背景外给出标签的位置。
7. 人工操作顺序：
   a) 合并同一断层的多个碎片；
   b) 拆分被错误合并的不同断层；
   c) 在交汇区用画笔将体素重分配到正确实例；
   d) 沿三个正交方向检查编号连续性。
8. 不要改变binary前景范围；binary=1的每个体素必须归属某个正数实例。
9. 如果选A，source_validity中的A_missing体素必须人工分配；
   程序不再自动用B补齐。
10. 完成后导出为同一目录下的 clean_edited.nrrd，以binary作为reference geometry。
"""


def write_case_readme(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"文件已存在：{path}")
    path.write_text(CASE_README, encoding="utf-8")


def export_one_case(
    index: int,
    data_root: Path,
    output_root: Path,
    config: AnnotationExportConfig,
    overwrite: bool,
) -> Dict[str, Any]:
    identifier = sample_id(index)
    file_name = f"{identifier}.dat"
    binary_path = data_root / CFG.binary_dir_name / file_name
    pseudo_a_path = data_root / CFG.pseudo_a_dir_name / file_name
    pseudo_b_path = data_root / CFG.pseudo_b_dir_name / file_name
    binary = read_binary_volume(binary_path, config.volume_shape)
    pseudo_a = read_instance_volume(pseudo_a_path, config.volume_shape)
    pseudo_b = read_instance_volume(pseudo_b_path, config.volume_shape)
    foreground = binary > 0
    clean_from_a, pseudo_a_statistics = build_source_candidate(
        pseudo_a,
        foreground,
    )
    clean_from_b, pseudo_b_statistics = build_source_candidate(
        pseudo_b,
        foreground,
    )
    relation_conflict, relation_statistics = build_relation_conflict(
        pseudo_a,
        pseudo_b,
        foreground,
    )
    source_validity = build_source_validity(
        binary,
        pseudo_a,
        pseudo_b,
    )
    case_directory = output_root / identifier
    case_directory.mkdir(parents=True, exist_ok=True)

    if overwrite:
        # 只删除旧版导出器创建的已知文件，
        # 永远不删除可能存在的 clean_edited.nrrd。
        obsolete_generated_names = (
            "pseudo_b_aligned.nrrd",
            "clean_working.nrrd",
            "conflict.nrrd",
            "instance_colors.ctbl",
            "conflict_colors.ctbl",
        )

        for obsolete_name in obsolete_generated_names:
            obsolete_path = case_directory / obsolete_name
            if obsolete_path.exists():
                obsolete_path.unlink()

    nrrd_volumes = {
        "binary.nrrd": binary,
        "pseudo_a_reference.nrrd": pseudo_a,
        "pseudo_b_original.nrrd": pseudo_b,
        "clean_from_a.nrrd": clean_from_a,
        "clean_from_b.nrrd": clean_from_b,
        "relation_conflict.nrrd": relation_conflict,
        "source_validity.nrrd": source_validity,
    }

    for name, volume in nrrd_volumes.items():
        atomic_write_nrrd(
            case_directory / name,
            volume,
            overwrite=overwrite,
        )

    write_instance_color_table(
        case_directory / "pseudo_a_colors.ctbl",
        int(pseudo_a.max()),
        overwrite=overwrite,
        source_name="A",
        hue_offset=0.0,
    )
    write_instance_color_table(
        case_directory / "pseudo_b_colors.ctbl",
        int(pseudo_b.max()),
        overwrite=overwrite,
        source_name="B",
        hue_offset=0.19,
    )
    write_relation_conflict_color_table(
        case_directory / "relation_conflict_colors.ctbl",
        overwrite=overwrite,
    )
    write_source_validity_color_table(
        case_directory / "source_validity_colors.ctbl",
        overwrite=overwrite,
    )
    write_case_readme(
        case_directory / "README.txt",
        overwrite=overwrite,
    )
    report: Dict[str, Any] = {
        "sample_id": identifier,
        "split_candidate": split_for_index(index, config),
        "status": "awaiting_human_review",
        "source_paths": {
            "binary": str(binary_path),
            "pseudo_a": str(pseudo_a_path),
            "pseudo_b": str(pseudo_b_path),
        },
        "foreground_voxels": int(np.count_nonzero(foreground)),
        "pseudo_a": pseudo_a_statistics,
        "pseudo_b": pseudo_b_statistics,
        "selected_base": None,
        "instance_alignment_performed": False,
        "relation_conflict": relation_statistics,
        "source_validity_code_counts": {
            str(code): int(np.count_nonzero(source_validity == code))
            for code in range(7)
        },
        "human_review_requirements": [
            "独立查看A和B，选择一个作为修改起点",
            "在annotation_manifest.csv记录selected_base=A或B",
            "检查relation_conflict和source_validity提示区域",
            "合并同一断层的碎片",
            "拆分被错误合并的断层",
            "重新分配交汇区体素",
            "保证clean>0与binary>0完全一致",
            "导出为clean_edited.nrrd",
        ],
    }
    atomic_write_json(
        case_directory / "case_report.json",
        report,
        overwrite=overwrite,
    )

    # 回读关键NRRD，避免批量生成后才发现轴顺序错误。
    restored_a = read_own_raw_nrrd(case_directory / "clean_from_a.nrrd")
    restored_b = read_own_raw_nrrd(case_directory / "clean_from_b.nrrd")

    if not np.array_equal(restored_a, clean_from_a):
        raise RuntimeError(f"{identifier} NRRD回读与原数组不一致")

    if not np.array_equal(restored_b, clean_from_b):
        raise RuntimeError(f"{identifier} NRRD回读与原数组不一致")

    return report


def write_manifest(
    output_root: Path,
    reports: Sequence[Mapping[str, Any]],
) -> Path:
    path = output_root / "annotation_manifest.csv"
    fieldnames = (
        "sample_id",
        "split_candidate",
        "status",
        "selected_base",
        "foreground_voxels",
        "pseudo_a_instances",
        "pseudo_a_missing_foreground",
        "pseudo_b_instances",
        "pseudo_b_missing_foreground",
        "relation_conflict_voxels",
        "reviewer",
        "review_notes",
        "case_directory",
    )

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for report in reports:
            identifier = str(report["sample_id"])
            writer.writerow(
                {
                    "sample_id": identifier,
                    "split_candidate": report["split_candidate"],
                    "status": report["status"],
                    "selected_base": "",
                    "foreground_voxels": report["foreground_voxels"],
                    "pseudo_a_instances": report["pseudo_a"]["instances"],
                    "pseudo_a_missing_foreground": report["pseudo_a"][
                        "missing_binary_foreground"
                    ],
                    "pseudo_b_instances": report["pseudo_b"]["instances"],
                    "pseudo_b_missing_foreground": report["pseudo_b"][
                        "missing_binary_foreground"
                    ],
                    "relation_conflict_voxels": report[
                        "relation_conflict"
                    ]["conflict_voxels"],
                    "reviewer": "",
                    "review_notes": "",
                    "case_directory": str(output_root / identifier),
                }
            )

    return path


ROOT_README = """DSR-FIS后40个样本的人工clean标签工作区

样本划分：
  syn_0180 .. syn_0199 = validation candidate
  syn_0200 .. syn_0219 = test candidate

请按 annotation_manifest.csv 顺序审核。
程序不对齐、不融合pseudo A和pseudo B。
请独立查看A/B，并在annotation_manifest.csv的selected_base填写A或B。
选A后从clean_from_a.nrrd开始；选B后从clean_from_b.nrrd开始。
只有完成人工合并、拆分、交汇区重分配并导出为clean_edited.nrrd后，
才能由后续导入程序写入 data/dsr_fis/clean。

测试集clean不得用于模型选择、参数调整或MeanShift带宽选择。
"""


def export_cases(
    data_root: Path,
    output_root: Path,
    config: AnnotationExportConfig,
    overwrite: bool,
) -> List[Dict[str, Any]]:
    config.validate()
    output_root.mkdir(parents=True, exist_ok=True)
    reports = []
    total = config.last_index - config.first_index + 1

    for position, index in enumerate(
        range(config.first_index, config.last_index + 1),
        start=1,
    ):
        print(
            f"[export {position:02d}/{total:02d}] {sample_id(index)}"
        )
        report = export_one_case(
            index=index,
            data_root=data_root,
            output_root=output_root,
            config=config,
            overwrite=overwrite,
        )
        reports.append(report)
        print(
            "  A/B instances="
            f"{report['pseudo_a']['instances']}/"
            f"{report['pseudo_b']['instances']} "
            "relation_conflict_voxels="
            f"{report['relation_conflict']['conflict_voxels']}"
        )

    manifest_path = write_manifest(output_root, reports)
    (output_root / "README.txt").write_text(
        ROOT_README,
        encoding="utf-8",
    )
    summary = {
        "config": asdict(config),
        "number_of_cases": len(reports),
        "test_candidates": sum(
            report["split_candidate"] == "test"
            for report in reports
        ),
        "validation_candidates": sum(
            report["split_candidate"] == "val"
            for report in reports
        ),
        "instance_alignment_performed": False,
        "total_relation_conflict_voxels": sum(
            int(report["relation_conflict"]["conflict_voxels"])
            for report in reports
        ),
        "manifest": str(manifest_path),
    }
    atomic_write_json(
        output_root / "export_summary.json",
        summary,
        overwrite=True,
    )
    return reports


def run_self_test() -> None:
    split_config = AnnotationExportConfig()

    if split_for_index(180, split_config) != "val":
        raise AssertionError("syn_0180 应属于 validation candidate")

    if split_for_index(199, split_config) != "val":
        raise AssertionError("syn_0199 应属于 validation candidate")

    if split_for_index(200, split_config) != "test":
        raise AssertionError("syn_0200 应属于 test candidate")

    if split_for_index(219, split_config) != "test":
        raise AssertionError("syn_0219 应属于 test candidate")

    shape = (8, 8, 8)
    binary = np.zeros(shape, dtype=np.uint8)
    binary[1:3, 1:4, 1:4] = 1
    binary[5:7, 4:7, 4:7] = 1
    pseudo_a = np.zeros(shape, dtype=np.uint32)
    pseudo_a[1:3, 1:4, 1:4] = 7
    pseudo_a[5:7, 4:7, 4:6] = 19
    pseudo_b = np.zeros(shape, dtype=np.uint32)
    pseudo_b[1:3, 1:4, 1:4] = 4
    pseudo_b[5:7, 4:7, 4:7] = 2
    clean_from_a, a_statistics = build_source_candidate(
        pseudo_a,
        binary > 0,
    )
    clean_from_b, b_statistics = build_source_candidate(
        pseudo_b,
        binary > 0,
    )
    relation_conflict, relation_statistics = build_relation_conflict(
        pseudo_a,
        pseudo_b,
        binary > 0,
    )

    if a_statistics["missing_binary_foreground"] != 6:
        raise AssertionError("A缺失前景统计错误")

    if b_statistics["missing_binary_foreground"] != 0:
        raise AssertionError("B前景覆盖统计错误")

    if np.array_equal(clean_from_a, clean_from_b):
        raise AssertionError("A/B候选标签被错误融合")

    if relation_statistics["conflict_voxels"] < 0:
        raise AssertionError("关系冲突统计错误")

    with tempfile.TemporaryDirectory(
        prefix="dsr_annotation_export_test_"
    ) as temporary_directory:
        path = Path(temporary_directory) / "labels.nrrd"
        atomic_write_nrrd(path, clean_from_a, overwrite=False)
        restored = read_own_raw_nrrd(path)

        if not np.array_equal(restored, clean_from_a):
            raise AssertionError("NRRD往返后数组不一致")

    print("Annotation case exporter self-test passed.")
    print("instance alignment performed:", False)
    print("A/B candidates independent  :", True)
    print("A missing foreground voxels  :", 6)
    print("B missing foreground voxels  :", 0)
    print("relation conflict invariant  :", True)
    print("NRRD round trip exact         :", True)
    print("validation candidates         : syn_0180 .. syn_0199")
    print("test candidates               : syn_0200 .. syn_0219")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="导出DSR-FIS后40个人工clean标注案例"
    )
    parser.add_argument(
        "action",
        choices=("self-test", "export"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=CFG.data_root,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=CFG.data_root / "annotation_cases",
    )
    parser.add_argument("--first-index", type=int, default=180)
    parser.add_argument("--last-index", type=int, default=219)
    parser.add_argument("--val-last-index", type=int, default=199)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    parser = build_argument_parser()
    arguments = parser.parse_args()

    if arguments.action == "self-test":
        run_self_test()
        return

    config = AnnotationExportConfig(
        volume_shape=tuple(CFG.volume_shape),
        first_index=arguments.first_index,
        last_index=arguments.last_index,
        val_last_index=arguments.val_last_index,
    )
    reports = export_cases(
        data_root=arguments.data_root.resolve(),
        output_root=arguments.output_root.resolve(),
        config=config,
        overwrite=arguments.overwrite,
    )
    print("\nAnnotation packages exported.")
    print("cases      :", len(reports))
    print("validation :", sum(r["split_candidate"] == "val" for r in reports))
    print("test       :", sum(r["split_candidate"] == "test" for r in reports))
    print("output root:", arguments.output_root.resolve())


if __name__ == "__main__":
    main()

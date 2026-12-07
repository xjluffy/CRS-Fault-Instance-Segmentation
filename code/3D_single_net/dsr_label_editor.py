from __future__ import annotations

"""
DSR-FIS 人工实例标签编辑器。

该程序以 napari 为显示和画笔前端，但把数据读取、A/B 起点选择、
合并实例、安全保存与导出校验保留在独立的 Python 数据模型中。

典型用法：

    python dsr_label_editor.py self-test
    python dsr_label_editor.py --case syn_0202

设计约束：

1. pseudo_a_reference.nrrd 和 pseudo_b_original.nrrd 永远只读。
2. 标注者必须明确选择 A 或 B 作为工作副本起点，不执行标签对齐或融合。
3. 草稿保存在案例目录，不自动写入 data/dsr_fis/clean。
4. 最终 DAT 严格按 DSRVolumeDataset 所需的 float32、C 顺序保存。
5. 所有交互式编辑都限制在 binary=1；binary=0 的标签不会被修改。
6. binary=1 且标签为0的前景漏标允许修改；仅当漏标同时低于数量和比例
   阈值时，才允许保持0并从验证/测试评价中忽略。
"""

import argparse
import importlib.metadata
import json
import math
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from dsr_config import CFG
from dsr_export_annotation_cases import (
    atomic_write_json,
    atomic_write_nrrd,
    read_own_raw_nrrd,
)


BASE_FILE_NAMES = {
    "A": "clean_from_a.nrrd",
    "B": "clean_from_b.nrrd",
}

# 40个待人工修订案例的统计结果：A源最多缺失383点（约0.23%），
# B源没有缺失。这里同时使用绝对数量和相对比例，防止较小体数据中的
# 大块漏标被错误视为可忽略噪点。
DEFAULT_MAX_IGNORED_MISSING_VOXELS = 512
DEFAULT_MAX_IGNORED_MISSING_FRACTION = 0.005

REQUIRED_CASE_FILES = (
    "binary.nrrd",
    "pseudo_a_reference.nrrd",
    "pseudo_b_original.nrrd",
    "clean_from_a.nrrd",
    "clean_from_b.nrrd",
    "relation_conflict.nrrd",
    "source_validity.nrrd",
)


def utc_now_text() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class LabelValidationReport:
    shape: Tuple[int, int, int]
    foreground_voxels: int
    labelled_foreground_voxels: int
    missing_foreground_voxels: int
    positive_outside_binary_voxels: int
    instance_count: int
    minimum_label: int
    maximum_label: int
    selected_base: Optional[str]
    missing_foreground_fraction: float
    max_ignored_missing_voxels: int
    max_ignored_missing_fraction: float

    @property
    def missing_within_tolerance(self) -> bool:
        return (
            self.missing_foreground_voxels
            <= self.max_ignored_missing_voxels
            and self.missing_foreground_fraction
            <= self.max_ignored_missing_fraction
        )

    @property
    def is_exportable(self) -> bool:
        return (
            self.selected_base in BASE_FILE_NAMES
            and self.foreground_voxels > 0
            and self.missing_within_tolerance
            and self.positive_outside_binary_voxels == 0
            and self.instance_count > 0
            and self.minimum_label >= 0
        )

    def summary_lines(self) -> Sequence[str]:
        source = self.selected_base or "尚未选择"
        return (
            f"起点：{source}",
            f"binary 前景体素：{self.foreground_voxels}",
            f"已分配前景体素：{self.labelled_foreground_voxels}",
            (
                f"未分配前景体素：{self.missing_foreground_voxels} "
                f"({self.missing_foreground_fraction * 100:.4f}%)"
            ),
            (
                "允许忽略上限："
                f"{self.max_ignored_missing_voxels} 点且不超过 "
                f"{self.max_ignored_missing_fraction * 100:.4f}%"
            ),
            (
                "漏标处理："
                + (
                    "保持label=0并从评价中忽略"
                    if self.missing_within_tolerance
                    else "超过容忍阈值，必须人工补标"
                )
            ),
            f"binary 外正标签：{self.positive_outside_binary_voxels}",
            f"实例数量：{self.instance_count}",
            f"标签范围：{self.minimum_label} .. {self.maximum_label}",
            f"可导出：{'是' if self.is_exportable else '否'}",
        )


def _require_integer_nonnegative(
    name: str,
    volume: np.ndarray,
) -> np.ndarray:
    array = np.asarray(volume)

    if array.ndim != 3:
        raise ValueError(f"{name} 必须是三维数组，实际为 {array.shape}")

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} 必须是数值数组")

    if not np.isfinite(array).all():
        raise ValueError(f"{name} 包含 NaN 或 Inf")

    rounded = np.rint(array)

    if not np.array_equal(array, rounded):
        raise ValueError(f"{name} 包含非整数标签")

    if np.any(rounded < 0):
        raise ValueError(f"{name} 包含负数标签")

    maximum = int(rounded.max()) if rounded.size else 0

    if maximum > np.iinfo(np.uint32).max:
        raise ValueError(f"{name} 的实例编号超过 uint32 范围")

    return rounded.astype(np.uint32, copy=False)


def restrict_edit_mask_to_foreground(
    proposed_mask: np.ndarray,
    foreground_region: np.ndarray,
) -> np.ndarray:
    """
    将画笔、填充或多边形的候选修改范围限制到 binary 前景。

    label=0 不是判断前景的依据；只有 binary>0 才是可编辑区域。
    因此 binary=1 且当前 label=0 的漏标体素仍然允许被补标，
    binary=0 的体素则无论当前工具为何都不会被修改。
    """
    proposed = np.asarray(proposed_mask, dtype=bool)
    allowed = np.asarray(foreground_region, dtype=bool)

    if proposed.shape != allowed.shape:
        raise ValueError(
            f"编辑掩码形状 {proposed.shape} 与前景区域形状 "
            f"{allowed.shape} 不一致"
        )

    return proposed & allowed


def _backup_previous(path: Path) -> Optional[Path]:
    """保留一个上次保存版本，避免误操作后无法回退。"""
    path = Path(path)

    if not path.is_file():
        return None

    backup_path = path.with_name(
        f"{path.stem}.previous{path.suffix}"
    )
    shutil.copy2(path, backup_path)
    return backup_path


def atomic_write_float32_dat(
    path: Path,
    volume: np.ndarray,
    overwrite: bool,
) -> None:
    """以 float32、C 顺序原子写入 DSRVolumeDataset 使用的 DAT。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not overwrite:
        raise FileExistsError(f"DAT 已存在：{path}")

    array = np.asarray(volume, dtype=np.float32)
    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(array.tobytes(order="C"))
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        if path.exists() and not overwrite:
            raise FileExistsError(f"DAT 已存在：{path}")

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class AnnotationSession:
    """一个案例的只读参考数据和可编辑工作副本。"""

    def __init__(
        self,
        case_directory: Path,
        max_ignored_missing_voxels: int = (
            DEFAULT_MAX_IGNORED_MISSING_VOXELS
        ),
        max_ignored_missing_fraction: float = (
            DEFAULT_MAX_IGNORED_MISSING_FRACTION
        ),
    ) -> None:
        self.case_directory = Path(case_directory).resolve()
        self.sample_id = self.case_directory.name
        self.state_path = self.case_directory / "annotation_state.json"
        self.draft_nrrd_path = self.case_directory / "clean_edited.nrrd"
        self.output_dat_path = self.case_directory / "clean_edited.dat"
        self.selected_base: Optional[str] = None
        self.working: Optional[np.ndarray] = None
        self.dirty = False
        self.loaded_existing_draft = False
        self.max_ignored_missing_voxels = int(
            max_ignored_missing_voxels
        )
        self.max_ignored_missing_fraction = float(
            max_ignored_missing_fraction
        )

        if self.max_ignored_missing_voxels < 0:
            raise ValueError("允许忽略的漏标点数不能为负数")

        if not 0.0 <= self.max_ignored_missing_fraction <= 1.0:
            raise ValueError("允许忽略的漏标比例必须位于[0,1]")

        self._check_case_files()
        self.binary = self._read("binary.nrrd")
        self.pseudo_a = self._read("pseudo_a_reference.nrrd")
        self.pseudo_b = self._read("pseudo_b_original.nrrd")
        self.clean_from_a = self._read("clean_from_a.nrrd")
        self.clean_from_b = self._read("clean_from_b.nrrd")
        self.relation_conflict = self._read("relation_conflict.nrrd")
        self.source_validity = self._read("source_validity.nrrd")
        self._validate_case_shapes()
        self.binary = self._validate_binary(self.binary)
        self.pseudo_a = _require_integer_nonnegative(
            "pseudo_a_reference",
            self.pseudo_a,
        )
        self.pseudo_b = _require_integer_nonnegative(
            "pseudo_b_original",
            self.pseudo_b,
        )
        self.clean_from_a = _require_integer_nonnegative(
            "clean_from_a",
            self.clean_from_a,
        )
        self.clean_from_b = _require_integer_nonnegative(
            "clean_from_b",
            self.clean_from_b,
        )
        self.relation_conflict = _require_integer_nonnegative(
            "relation_conflict",
            self.relation_conflict,
        )
        self.source_validity = _require_integer_nonnegative(
            "source_validity",
            self.source_validity,
        )
        self._restore_existing_draft()

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(int(size) for size in self.binary.shape)

    @property
    def foreground(self) -> np.ndarray:
        return self.binary > 0

    @property
    def has_working_copy(self) -> bool:
        return self.working is not None

    def _check_case_files(self) -> None:
        if not self.case_directory.is_dir():
            raise FileNotFoundError(
                f"案例目录不存在：{self.case_directory}"
            )

        missing = [
            name
            for name in REQUIRED_CASE_FILES
            if not (self.case_directory / name).is_file()
        ]

        if missing:
            raise FileNotFoundError(
                f"{self.case_directory} 缺少文件：{', '.join(missing)}"
            )

    def _read(self, file_name: str) -> np.ndarray:
        return read_own_raw_nrrd(self.case_directory / file_name).copy()

    def _validate_case_shapes(self) -> None:
        volumes = {
            "binary": self.binary,
            "pseudo_a": self.pseudo_a,
            "pseudo_b": self.pseudo_b,
            "clean_from_a": self.clean_from_a,
            "clean_from_b": self.clean_from_b,
            "relation_conflict": self.relation_conflict,
            "source_validity": self.source_validity,
        }
        reference_shape = self.binary.shape

        if len(reference_shape) != 3:
            raise ValueError(
                f"binary 必须是三维，实际为 {reference_shape}"
            )

        mismatches = {
            name: volume.shape
            for name, volume in volumes.items()
            if volume.shape != reference_shape
        }

        if mismatches:
            raise ValueError(
                f"案例内体数据形状不一致：{mismatches}，"
                f"参考形状为 {reference_shape}"
            )

    @staticmethod
    def _validate_binary(volume: np.ndarray) -> np.ndarray:
        array = np.asarray(volume)

        if not np.all((array == 0) | (array == 1)):
            values = np.unique(array)[:10]
            raise ValueError(f"binary 不是严格 0/1：{values}")

        return array.astype(np.uint8, copy=False)

    def _load_state(self) -> Mapping[str, Any]:
        if not self.state_path.is_file():
            return {}

        try:
            payload = json.loads(
                self.state_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"无法读取标注状态文件 {self.state_path}: {error}"
            ) from error

        if not isinstance(payload, dict):
            raise ValueError(f"标注状态必须是 JSON 对象：{self.state_path}")

        return payload

    def _restore_existing_draft(self) -> None:
        if not self.draft_nrrd_path.is_file():
            return

        state = self._load_state()
        source = state.get("selected_base")

        if source in BASE_FILE_NAMES:
            self.selected_base = str(source)

        draft = _require_integer_nonnegative(
            "clean_edited",
            read_own_raw_nrrd(self.draft_nrrd_path),
        )

        if draft.shape != self.shape:
            raise ValueError(
                f"已有草稿形状 {draft.shape} 与案例形状 {self.shape} 不同"
            )

        self.working = draft.copy()
        self.loaded_existing_draft = True
        self.dirty = False

    def choose_base(self, source: str) -> np.ndarray:
        normalized = source.strip().upper()

        if normalized not in BASE_FILE_NAMES:
            raise ValueError("source 必须是 A 或 B")

        candidate = (
            self.clean_from_a
            if normalized == "A"
            else self.clean_from_b
        )
        self.selected_base = normalized
        self.working = candidate.copy()
        self.sanitize_outside_binary()
        self.dirty = True
        return self.working

    def replace_working(self, volume: np.ndarray) -> None:
        labels = _require_integer_nonnegative("working", volume)

        if labels.shape != self.shape:
            raise ValueError(
                f"working 形状 {labels.shape} 与案例形状 {self.shape} 不同"
            )

        self.working = labels.copy()
        self.dirty = True

    def sanitize_outside_binary(self) -> int:
        if self.working is None:
            return 0

        invalid = (~self.foreground) & (self.working > 0)
        count = int(np.count_nonzero(invalid))

        if count:
            self.working[invalid] = 0

        return count

    def next_unused_label(self) -> int:
        if self.working is None or self.working.size == 0:
            return 1

        maximum = int(self.working.max())

        if maximum >= np.iinfo(np.uint32).max:
            raise OverflowError("没有可用的 uint32 实例编号")

        return maximum + 1

    def merge_labels(self, source_label: int, target_label: int) -> int:
        if self.working is None:
            raise RuntimeError("请先选择 A 或 B 作为起点")

        source_label = int(source_label)
        target_label = int(target_label)

        if source_label <= 0 or target_label <= 0:
            raise ValueError("合并实例时源编号和目标编号都必须大于 0")

        if source_label == target_label:
            raise ValueError("源编号与目标编号不能相同")

        mask = self.foreground & (self.working == source_label)
        changed = int(np.count_nonzero(mask))

        if changed == 0:
            raise ValueError(f"工作标签中不存在实例 {source_label}")

        self.working[mask] = target_label
        self.dirty = True
        return changed

    def validate(self) -> LabelValidationReport:
        foreground_count = int(np.count_nonzero(self.foreground))

        if self.working is None:
            return LabelValidationReport(
                shape=self.shape,
                foreground_voxels=foreground_count,
                labelled_foreground_voxels=0,
                missing_foreground_voxels=foreground_count,
                positive_outside_binary_voxels=0,
                instance_count=0,
                minimum_label=0,
                maximum_label=0,
                selected_base=self.selected_base,
                missing_foreground_fraction=(
                    1.0 if foreground_count > 0 else 0.0
                ),
                max_ignored_missing_voxels=(
                    self.max_ignored_missing_voxels
                ),
                max_ignored_missing_fraction=(
                    self.max_ignored_missing_fraction
                ),
            )

        labels = _require_integer_nonnegative("working", self.working)
        foreground = self.foreground
        labelled = foreground & (labels > 0)
        missing = foreground & (labels == 0)
        outside = (~foreground) & (labels > 0)
        positive_labels = labels[labelled]
        instances = np.unique(positive_labels)
        missing_count = int(np.count_nonzero(missing))

        return LabelValidationReport(
            shape=self.shape,
            foreground_voxels=foreground_count,
            labelled_foreground_voxels=int(np.count_nonzero(labelled)),
            missing_foreground_voxels=missing_count,
            positive_outside_binary_voxels=int(np.count_nonzero(outside)),
            instance_count=int(instances.size),
            minimum_label=int(labels.min()) if labels.size else 0,
            maximum_label=int(labels.max()) if labels.size else 0,
            selected_base=self.selected_base,
            missing_foreground_fraction=(
                missing_count / foreground_count
                if foreground_count > 0
                else 0.0
            ),
            max_ignored_missing_voxels=(
                self.max_ignored_missing_voxels
            ),
            max_ignored_missing_fraction=(
                self.max_ignored_missing_fraction
            ),
        )

    def _state_payload(
        self,
        status: str,
        report: LabelValidationReport,
    ) -> Dict[str, Any]:
        validation_payload = asdict(report)
        validation_payload["missing_within_tolerance"] = (
            report.missing_within_tolerance
        )
        validation_payload["is_exportable"] = report.is_exportable
        return {
            "sample_id": self.sample_id,
            "status": status,
            "selected_base": self.selected_base,
            "instance_alignment_performed": False,
            "automatic_source_fusion_performed": False,
            "updated_at_utc": utc_now_text(),
            "shape": list(self.shape),
            "validation": validation_payload,
            "draft_nrrd": str(self.draft_nrrd_path),
            "output_dat": str(self.output_dat_path),
        }

    def save_draft(self) -> LabelValidationReport:
        if self.working is None or self.selected_base is None:
            raise RuntimeError("请先选择 A 或 B 作为起点")

        self.working = _require_integer_nonnegative(
            "working",
            self.working,
        ).copy()
        self.sanitize_outside_binary()
        report = self.validate()
        _backup_previous(self.draft_nrrd_path)
        atomic_write_nrrd(
            self.draft_nrrd_path,
            self.working,
            overwrite=True,
        )
        atomic_write_json(
            self.state_path,
            self._state_payload("in_progress", report),
            overwrite=True,
        )
        self.dirty = False
        return report

    def export_final(self) -> LabelValidationReport:
        if self.working is None or self.selected_base is None:
            raise RuntimeError("请先选择 A 或 B 作为起点")

        self.working = _require_integer_nonnegative(
            "working",
            self.working,
        ).copy()
        self.sanitize_outside_binary()
        report = self.validate()

        if not report.is_exportable:
            details = "\n".join(report.summary_lines())
            raise ValueError(f"标签尚未通过最终导出检查：\n{details}")

        _backup_previous(self.draft_nrrd_path)
        _backup_previous(self.output_dat_path)
        atomic_write_nrrd(
            self.draft_nrrd_path,
            self.working,
            overwrite=True,
        )
        atomic_write_float32_dat(
            self.output_dat_path,
            self.working,
            overwrite=True,
        )
        expected_bytes = math.prod(self.shape) * np.dtype(np.float32).itemsize

        if self.output_dat_path.stat().st_size != expected_bytes:
            raise RuntimeError(
                f"DAT 文件大小错误：应为 {expected_bytes}，"
                f"实际为 {self.output_dat_path.stat().st_size}"
            )

        restored = np.fromfile(
            self.output_dat_path,
            dtype=np.float32,
        ).reshape(self.shape)

        if not np.array_equal(restored, self.working.astype(np.float32)):
            raise RuntimeError("DAT 写入后回读结果与工作标签不一致")

        completion_status = (
            "completed_with_ignored_foreground"
            if report.missing_foreground_voxels > 0
            else "completed"
        )
        atomic_write_json(
            self.state_path,
            self._state_payload(completion_status, report),
            overwrite=True,
        )
        self.dirty = False
        return report


def resolve_case_directory(
    case: str,
    annotation_root: Path,
) -> Path:
    direct = Path(case)

    if direct.is_dir():
        return direct.resolve()

    candidate = Path(annotation_root) / case

    if candidate.is_dir():
        return candidate.resolve()

    raise FileNotFoundError(
        f"找不到案例 {case}。尝试过：{direct} 和 {candidate}"
    )


def _message_text(
    heading: str,
    report: LabelValidationReport,
) -> str:
    return heading + "\n\n" + "\n".join(report.summary_lines())


def launch_napari_editor(
    session: AnnotationSession,
    initial_base: Optional[str],
) -> None:
    try:
        import napari
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import (
            QCheckBox,
            QComboBox,
            QFormLayout,
            QGroupBox,
            QHBoxLayout,
            QLabel,
            QMessageBox,
            QPushButton,
            QSpinBox,
            QVBoxLayout,
            QWidget,
        )
    except ImportError as error:
        raise RuntimeError(
            "无法导入 napari/Qt。请激活 dsr_label 环境并安装 "
            "napari[pyqt6,optional]。"
        ) from error

    class ForegroundRestrictedLabels(napari.layers.Labels):
        """
        只允许在固定 binary 前景上画标签的 napari Labels 层。

        napari 的画笔、填充、橡皮擦和多边形最终都会进入
        ``_apply_mask_to_data``。在写入和记录撤销历史之前收紧掩码，
        可以保证 binary=0 的体素从未被修改，而不是等到保存时清理。
        """

        def __init__(
            self,
            data: np.ndarray,
            foreground_mask: np.ndarray,
            **kwargs: Any,
        ) -> None:
            mask = np.asarray(foreground_mask, dtype=bool)

            if np.asarray(data).shape != mask.shape:
                raise ValueError(
                    "工作标签与可编辑前景掩码的形状必须一致"
                )

            self._dsr_foreground_mask = mask.copy()
            super().__init__(data, **kwargs)

        def _apply_mask_to_data(
            self,
            data: np.ndarray,
            mask: np.ndarray,
            new_label: int,
            volume_slice: Tuple[slice, ...],
        ) -> Optional[np.ndarray]:
            foreground_region = self._dsr_foreground_mask[volume_slice]
            restricted_mask = restrict_edit_mask_to_foreground(
                mask,
                foreground_region,
            )

            if not np.any(restricted_mask):
                return None

            return super()._apply_mask_to_data(
                data,
                restricted_mask,
                new_label,
                volume_slice,
            )

    viewer = napari.Viewer(
        title=f"DSR-FIS 标签编辑器 - {session.sample_id}"
    )
    viewer.dims.axis_labels = ("axis0", "axis1", "axis2")
    viewer.dims.current_step = tuple(size // 2 for size in session.shape)

    binary_layer = viewer.add_image(
        session.binary.astype(np.float32),
        name="binary（固定前景）",
        colormap="gray",
        opacity=0.28,
        blending="additive",
        visible=True,
    )
    pseudo_a_layer = viewer.add_labels(
        session.pseudo_a,
        name="伪标签A（只读参考）",
        opacity=0.62,
        visible=True,
    )
    pseudo_b_layer = viewer.add_labels(
        session.pseudo_b,
        name="伪标签B（只读参考）",
        opacity=0.62,
        visible=False,
    )
    conflict_layer = viewer.add_labels(
        session.relation_conflict,
        name="A-B关系冲突（提示）",
        opacity=0.85,
        visible=False,
    )
    validity_layer = viewer.add_labels(
        session.source_validity,
        name="来源有效性（提示）",
        opacity=0.85,
        visible=False,
    )

    for layer in (
        pseudo_a_layer,
        pseudo_b_layer,
        conflict_layer,
        validity_layer,
    ):
        layer.editable = False

    if initial_base is not None:
        if session.loaded_existing_draft:
            if session.selected_base not in (None, initial_base.upper()):
                raise ValueError(
                    "--base 与已有草稿记录的 selected_base 不一致"
                )
        elif not session.has_working_copy:
            session.choose_base(initial_base)

    initial_working = (
        session.working
        if session.working is not None
        else np.zeros(session.shape, dtype=np.uint32)
    )
    working_layer = ForegroundRestrictedLabels(
        initial_working,
        foreground_mask=session.foreground,
        name="clean工作标签（可编辑）",
        opacity=0.78,
        visible=session.has_working_copy,
    )
    viewer.add_layer(working_layer)
    working_layer.editable = session.has_working_copy

    panel = QWidget()
    layout = QVBoxLayout(panel)
    title = QLabel(f"案例：{session.sample_id}")
    title.setTextInteractionFlags(Qt.TextSelectableByMouse)
    layout.addWidget(title)
    status_label = QLabel()
    status_label.setWordWrap(True)
    status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    layout.addWidget(status_label)

    source_group = QGroupBox("1. 选择人工修改起点")
    source_layout = QHBoxLayout(source_group)
    choose_a_button = QPushButton("以 A 为起点")
    choose_b_button = QPushButton("以 B 为起点")
    source_layout.addWidget(choose_a_button)
    source_layout.addWidget(choose_b_button)
    layout.addWidget(source_group)

    display_group = QGroupBox("2. 参考层显示")
    display_layout = QVBoxLayout(display_group)
    a_visible = QCheckBox("显示伪标签 A")
    b_visible = QCheckBox("显示伪标签 B")
    conflict_visible = QCheckBox("显示 A-B 关系冲突")
    validity_visible = QCheckBox("显示来源有效性")
    binary_visible = QCheckBox("显示 binary 前景")
    a_visible.setChecked(True)
    b_visible.setChecked(False)
    conflict_visible.setChecked(False)
    validity_visible.setChecked(False)
    binary_visible.setChecked(True)

    for checkbox in (
        a_visible,
        b_visible,
        conflict_visible,
        validity_visible,
        binary_visible,
    ):
        display_layout.addWidget(checkbox)

    layout.addWidget(display_group)

    edit_group = QGroupBox("3. 标签编辑辅助")
    edit_layout = QFormLayout(edit_group)
    current_label = QSpinBox()
    current_label.setRange(1, 1_000_000)
    current_label.setValue(1)
    new_label_button = QPushButton("新建编号并启用画笔")
    merge_source = QSpinBox()
    merge_target = QSpinBox()
    merge_source.setRange(1, 1_000_000)
    merge_target.setRange(1, 1_000_000)
    merge_button = QPushButton("整实例合并：源 → 目标")
    undo_merge_button = QPushButton("撤销上一次整实例合并")
    undo_merge_button.setEnabled(False)
    edit_layout.addRow("当前画笔实例编号", current_label)
    edit_layout.addRow(new_label_button)
    edit_layout.addRow("待合并的源编号", merge_source)
    edit_layout.addRow("保留的目标编号", merge_target)
    edit_layout.addRow(merge_button)
    edit_layout.addRow(undo_merge_button)
    layout.addWidget(edit_group)

    save_group = QGroupBox("4. 保存与检查")
    save_layout = QVBoxLayout(save_group)
    validate_button = QPushButton("检查当前标签")
    save_button = QPushButton("保存草稿 NRRD")
    export_button = QPushButton("通过检查并导出 float32 DAT")
    save_layout.addWidget(validate_button)
    save_layout.addWidget(save_button)
    save_layout.addWidget(export_button)
    layout.addWidget(save_group)

    hint = QLabel(
        "编辑方法：在图层列表选中 clean工作标签，然后使用 napari 的"
        "拾取、画笔、填充或多边形工具。建议在二维切片中编辑，三维模式"
        "只用于检查。所有工具都被硬性限制在binary=1的前景体素上；"
        "binary=0的点不会被修改。少量未分配前景点可以保持label=0并在"
        "评价时忽略；超过右侧检查报告中的数量或比例阈值则禁止导出。"
    )
    hint.setWordWrap(True)
    layout.addWidget(hint)
    layout.addStretch(1)

    guard = {"layer_update": False}
    merge_undo: Dict[str, Any] = {
        "data": None,
        "description": None,
    }

    def sync_session_from_layer() -> None:
        session.replace_working(np.asarray(working_layer.data))

    def refresh_status(prefix: str = "") -> None:
        if session.has_working_copy:
            report = session.validate()
            summary = (
                f"起点={report.selected_base or '未知'}，"
                f"实例={report.instance_count}，"
                f"漏标={report.missing_foreground_voxels}"
                f"({'可忽略' if report.missing_within_tolerance else '超限'})，"
                f"前景外标签={report.positive_outside_binary_voxels}"
            )
        else:
            summary = "尚未选择A或B，工作层不可编辑"

        status_label.setText(
            f"{prefix}\n{summary}" if prefix else summary
        )

    def set_working_layer_data() -> None:
        guard["layer_update"] = True

        try:
            assert session.working is not None
            working_layer.data = session.working
            working_layer.visible = True
            working_layer.editable = True
            viewer.layers.selection.active = working_layer
        finally:
            guard["layer_update"] = False

    def confirm_discard_if_needed(source: str) -> bool:
        if not session.has_working_copy:
            return True

        if session.selected_base == source and not session.dirty:
            return True

        answer = QMessageBox.question(
            panel,
            "重新选择起点",
            "这会用伪标签起点重新创建工作副本，当前未保存修改将丢失。"
            "是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def choose_source(source: str) -> None:
        if not confirm_discard_if_needed(source):
            return

        session.choose_base(source)
        set_working_layer_data()
        merge_undo["data"] = None
        merge_undo["description"] = None
        undo_merge_button.setEnabled(False)
        pseudo_a_layer.visible = False
        pseudo_b_layer.visible = False
        a_visible.setChecked(False)
        b_visible.setChecked(False)
        current_label.setValue(
            min(session.next_unused_label(), current_label.maximum())
        )
        refresh_status(f"已选择伪标签 {source} 作为人工修改起点")

    def on_layer_data_changed(event: Any = None) -> None:
        del event

        if guard["layer_update"] or not session.has_working_copy:
            return

        session.replace_working(np.asarray(working_layer.data))
        refresh_status("工作标签已修改，尚未保存")

    def on_current_label_changed(value: int) -> None:
        working_layer.selected_label = int(value)

    def create_new_label() -> None:
        if not session.has_working_copy:
            QMessageBox.warning(panel, "不能编辑", "请先选择 A 或 B。")
            return

        sync_session_from_layer()
        value = session.next_unused_label()

        if value > current_label.maximum():
            QMessageBox.critical(panel, "编号过大", f"新编号 {value} 超出界面范围")
            return

        current_label.setValue(value)
        working_layer.mode = "paint"
        viewer.layers.selection.active = working_layer
        refresh_status(f"已创建实例编号 {value}，现在可用画笔标注")

    def merge_instances() -> None:
        try:
            sync_session_from_layer()
            source_value = merge_source.value()
            target_value = merge_target.value()
            answer = QMessageBox.question(
                panel,
                "确认整实例合并",
                f"将把实例 {source_value} 的全部体素改为实例 "
                f"{target_value}。是否继续？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )

            if answer != QMessageBox.Yes:
                return

            assert session.working is not None
            merge_undo["data"] = session.working.copy()
            merge_undo["description"] = (
                f"实例 {source_value} → {target_value}"
            )
            changed = session.merge_labels(
                source_value,
                target_value,
            )
            set_working_layer_data()
            undo_merge_button.setEnabled(True)
            refresh_status(
                f"已把实例 {source_value} 合并到 "
                f"{target_value}，修改 {changed} 个体素"
            )
        except (RuntimeError, ValueError) as error:
            merge_undo["data"] = None
            merge_undo["description"] = None
            undo_merge_button.setEnabled(False)
            QMessageBox.warning(panel, "合并失败", str(error))

    def undo_last_merge() -> None:
        data = merge_undo.get("data")

        if data is None:
            return

        description = str(merge_undo.get("description") or "")
        session.replace_working(np.asarray(data))
        set_working_layer_data()
        merge_undo["data"] = None
        merge_undo["description"] = None
        undo_merge_button.setEnabled(False)
        refresh_status(f"已撤销整实例合并：{description}")

    def validate_current() -> None:
        try:
            if session.has_working_copy:
                sync_session_from_layer()
            report = session.validate()
            QMessageBox.information(
                panel,
                "标签检查",
                _message_text("当前检查结果", report),
            )
            refresh_status("已完成检查")
        except (RuntimeError, ValueError) as error:
            QMessageBox.critical(panel, "检查失败", str(error))

    def save_current() -> None:
        try:
            sync_session_from_layer()
            report = session.save_draft()
            set_working_layer_data()
            QMessageBox.information(
                panel,
                "草稿已保存",
                _message_text(
                    f"已保存到\n{session.draft_nrrd_path}",
                    report,
                ),
            )
            refresh_status("草稿已安全保存")
        except (RuntimeError, ValueError, OSError) as error:
            QMessageBox.critical(panel, "保存失败", str(error))

    def export_current() -> None:
        try:
            sync_session_from_layer()
            report = session.export_final()
            set_working_layer_data()
            QMessageBox.information(
                panel,
                "DAT 导出成功",
                _message_text(
                    f"最终文件已写入\n{session.output_dat_path}\n\n"
                    "该文件尚未自动复制到 clean 文件夹。",
                    report,
                ),
            )
            refresh_status("当前案例已通过检查并导出 DAT")
        except (RuntimeError, ValueError, OSError) as error:
            QMessageBox.critical(panel, "不能导出", str(error))

    choose_a_button.clicked.connect(lambda: choose_source("A"))
    choose_b_button.clicked.connect(lambda: choose_source("B"))
    a_visible.toggled.connect(
        lambda checked: setattr(pseudo_a_layer, "visible", checked)
    )
    b_visible.toggled.connect(
        lambda checked: setattr(pseudo_b_layer, "visible", checked)
    )
    conflict_visible.toggled.connect(
        lambda checked: setattr(conflict_layer, "visible", checked)
    )
    validity_visible.toggled.connect(
        lambda checked: setattr(validity_layer, "visible", checked)
    )
    binary_visible.toggled.connect(
        lambda checked: setattr(binary_layer, "visible", checked)
    )
    current_label.valueChanged.connect(on_current_label_changed)
    new_label_button.clicked.connect(create_new_label)
    merge_button.clicked.connect(merge_instances)
    undo_merge_button.clicked.connect(undo_last_merge)
    validate_button.clicked.connect(validate_current)
    save_button.clicked.connect(save_current)
    export_button.clicked.connect(export_current)
    working_layer.events.data.connect(on_layer_data_changed)
    working_layer.events.paint.connect(on_layer_data_changed)

    viewer.window.add_dock_widget(
        panel,
        area="right",
        name="DSR-FIS 标签编辑",
    )
    refresh_status(
        "已恢复已有草稿"
        if session.loaded_existing_draft
        else "请选择 A 或 B 作为人工修改起点"
    )
    napari.run()


def _write_test_case(case_directory: Path) -> None:
    shape = (8, 8, 8)
    binary = np.zeros(shape, dtype=np.uint8)
    binary[1:7, 2:6, 2:6] = 1
    pseudo_a = np.zeros(shape, dtype=np.uint32)
    pseudo_a[1:4, 2:6, 2:6] = 1
    pseudo_a[4:7, 2:6, 2:6] = 2
    pseudo_b = np.zeros(shape, dtype=np.uint32)
    pseudo_b[1:7, 2:6, 2:4] = 5
    pseudo_b[1:7, 2:6, 4:6] = 9
    clean_from_b = pseudo_b.copy()
    clean_from_b[1, 2, 2] = 0
    volumes = {
        "binary.nrrd": binary,
        "pseudo_a_reference.nrrd": pseudo_a,
        "pseudo_b_original.nrrd": pseudo_b,
        "clean_from_a.nrrd": pseudo_a,
        "clean_from_b.nrrd": clean_from_b,
        "relation_conflict.nrrd": np.zeros(shape, dtype=np.uint8),
        "source_validity.nrrd": np.zeros(shape, dtype=np.uint8),
    }

    for name, volume in volumes.items():
        atomic_write_nrrd(
            case_directory / name,
            volume,
            overwrite=False,
        )


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(
        prefix="dsr_label_editor_test_"
    ) as temporary_directory:
        case_directory = Path(temporary_directory) / "syn_test"
        case_directory.mkdir()
        _write_test_case(case_directory)
        session = AnnotationSession(
            case_directory,
            max_ignored_missing_voxels=0,
            max_ignored_missing_fraction=0.0,
        )

        if session.has_working_copy:
            raise AssertionError("新案例不应自动选择A/B")

        empty_report = session.validate()

        if empty_report.is_exportable:
            raise AssertionError("未选择起点时不应允许导出")

        session.choose_base("B")
        incomplete_report = session.validate()

        if incomplete_report.missing_foreground_voxels != 1:
            raise AssertionError("未正确检出 B 起点中的一个漏标体素")

        try:
            session.export_final()
        except ValueError:
            over_tolerance_export_rejected = True
        else:
            over_tolerance_export_rejected = False

        if not over_tolerance_export_rejected:
            raise AssertionError("漏标超过容忍阈值时应拒绝最终导出")

        tolerant_case_directory = (
            Path(temporary_directory) / "syn_tolerant"
        )
        tolerant_case_directory.mkdir()
        _write_test_case(tolerant_case_directory)
        tolerant_session = AnnotationSession(
            tolerant_case_directory,
            max_ignored_missing_voxels=1,
            max_ignored_missing_fraction=0.02,
        )
        tolerant_session.choose_base("B")
        tolerant_report = tolerant_session.export_final()

        if not tolerant_report.is_exportable:
            raise AssertionError("阈值内的小量漏标应允许导出")

        tolerant_restored = np.fromfile(
            tolerant_session.output_dat_path,
            dtype=np.float32,
        ).reshape(tolerant_session.shape)

        if tolerant_restored[1, 2, 2] != 0:
            raise AssertionError("被忽略的未标注前景点必须保持label=0")

        assert session.working is not None
        session.working[1, 2, 2] = 5
        session.working[0, 0, 0] = 99
        removed = session.sanitize_outside_binary()

        if removed != 1:
            raise AssertionError("未正确清除 binary 外标签")

        merged_voxels = session.merge_labels(9, 5)

        if merged_voxels <= 0:
            raise AssertionError("整实例合并未修改任何体素")

        draft_report = session.save_draft()

        if not draft_report.is_exportable:
            raise AssertionError("补齐漏标后草稿应满足导出条件")

        final_report = session.export_final()

        if not final_report.is_exportable:
            raise AssertionError("最终标签应可导出")

        expected_bytes = math.prod(session.shape) * 4

        if session.output_dat_path.stat().st_size != expected_bytes:
            raise AssertionError("DAT 文件字节数错误")

        restored_session = AnnotationSession(
            case_directory,
            max_ignored_missing_voxels=0,
            max_ignored_missing_fraction=0.0,
        )

        if not restored_session.loaded_existing_draft:
            raise AssertionError("未恢复已有草稿")

        if restored_session.selected_base != "B":
            raise AssertionError("未恢复 selected_base")

        if not np.array_equal(restored_session.working, session.working):
            raise AssertionError("恢复的工作标签不一致")

        proposed_edit = np.ones((3, 3), dtype=bool)
        foreground_region = np.zeros((3, 3), dtype=bool)
        foreground_region[1, 1] = True
        restricted_edit = restrict_edit_mask_to_foreground(
            proposed_edit,
            foreground_region,
        )

        if int(np.count_nonzero(restricted_edit)) != 1:
            raise AssertionError("编辑掩码没有被严格限制到binary前景")

        if not restricted_edit[1, 1]:
            raise AssertionError("binary前景点被错误禁止编辑")

        try:
            napari_version = importlib.metadata.version("napari")
        except importlib.metadata.PackageNotFoundError:
            napari_version = "not installed in current interpreter"

        print("DSRLabelEditor core self-test passed.")
        print("case shape              :", session.shape)
        print("selected base           :", session.selected_base)
        print("missing before repair   :", 1)
        print("merged voxels           :", merged_voxels)
        print("final instances         :", final_report.instance_count)
        print("DAT bytes               :", expected_bytes)
        print("draft restored          :", True)
        print("over-limit export denied:", over_tolerance_export_rejected)
        print("small missing accepted   :", tolerant_report.is_exportable)
        print("ignored voxel kept zero  :", True)
        print("foreground-only editing :", True)
        print("napari version          :", napari_version)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用 napari 人工修订 DSR-FIS 三维实例标签。"
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("self-test",),
        help="运行无GUI核心自检。",
    )
    parser.add_argument(
        "--case",
        help="案例编号（如 syn_0202）或案例目录绝对路径。",
    )
    parser.add_argument(
        "--annotation-root",
        type=Path,
        default=CFG.data_root / "annotation_cases",
        help="人工标注包根目录。",
    )
    parser.add_argument(
        "--base",
        choices=("A", "B", "a", "b"),
        help="可选：首次启动时直接选择A或B；不会覆盖已有草稿。",
    )
    parser.add_argument(
        "--max-ignored-missing-voxels",
        type=int,
        default=DEFAULT_MAX_IGNORED_MISSING_VOXELS,
        help=(
            "最终导出时允许保持label=0的前景点数上限，"
            f"默认{DEFAULT_MAX_IGNORED_MISSING_VOXELS}。"
        ),
    )
    parser.add_argument(
        "--max-ignored-missing-fraction",
        type=float,
        default=DEFAULT_MAX_IGNORED_MISSING_FRACTION,
        help=(
            "允许忽略的漏标点占binary前景比例上限，"
            f"默认{DEFAULT_MAX_IGNORED_MISSING_FRACTION}（即0.5%%）。"
        ),
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    arguments = parser.parse_args()

    if arguments.command == "self-test":
        run_self_test()
        return

    if not arguments.case:
        parser.error("启动编辑器时必须提供 --case，例如 --case syn_0202")

    case_directory = resolve_case_directory(
        arguments.case,
        arguments.annotation_root,
    )
    session = AnnotationSession(
        case_directory,
        max_ignored_missing_voxels=(
            arguments.max_ignored_missing_voxels
        ),
        max_ignored_missing_fraction=(
            arguments.max_ignored_missing_fraction
        ),
    )
    print(f"正在打开案例：{session.sample_id}")
    print(f"案例目录：{session.case_directory}")
    print("伪标签A/B只读；输出不会自动复制到clean文件夹。")
    launch_napari_editor(session, arguments.base)


if __name__ == "__main__":
    main()

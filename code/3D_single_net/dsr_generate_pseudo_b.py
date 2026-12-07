from __future__ import annotations

"""
DSR-FIS 的 MC-DBRG 伪标签 B 批处理程序。

输入：
    data/dsr_fis/binary/syn_xxxx.dat
    float32, [128, 128, 128], 只含 0/1

输出：
    data/dsr_fis/pseudo_b/syn_xxxx.dat
    float32, [128, 128, 128]
    0 = 背景，1..K = 断层实例编号

该程序复用原 MC_DBRG.py 的特征提取、几何合并和回填逻辑，
但不调用其可视化和 PCD 保存流程。
"""

import argparse
import contextlib
import importlib.util
import io
import json
import math
import os
import re
import tempfile
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as connected_component_label
from scipy.spatial import Delaunay, QhullError, cKDTree
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler

from dsr_config import CFG


# 在加载原程序前禁用 Matplotlib GUI，批处理时不弹窗。
os.environ.setdefault("MPLBACKEND", "Agg")


DEFAULT_CORE_PATH = Path(
    r"D:\Automatic fault interpretation\code\MC_DBRG.py"
)

SAMPLE_PATTERN = re.compile(r"^syn_(\d{4})\.dat$")


@dataclass(frozen=True)
class MCDBRGParameters:
    """MC-DBRG 批处理的可复现参数。"""

    volume_shape: Tuple[int, int, int] = (128, 128, 128)
    neighborhood_sizes: Tuple[int, ...] = (15, 25, 35)
    voxel_size: float = 3.0
    contour_probability_threshold: float = 0.75
    contour_neighbor_ratio: float = 0.75
    contour_iterations: int = 5
    area_ratio_threshold: float = 2.5
    density_distance_threshold: float = 1.2
    growth_angle_degrees: float = 15.0
    minimum_cluster_points: int = 30
    merge_angle_degrees: float = 15.0
    maximum_projection_distance: float = 5.0
    refill_neighbors: int = 30
    random_seed: int = 0
    query_chunk_size: int = 250_000

    def validate(self) -> None:
        if len(self.volume_shape) != 3:
            raise ValueError("volume_shape 必须包含3个维度")

        if any(size <= 0 for size in self.volume_shape):
            raise ValueError("volume_shape 的各维必须大于0")

        if not self.neighborhood_sizes:
            raise ValueError("neighborhood_sizes 不能为空")

        if any(size < 3 for size in self.neighborhood_sizes):
            raise ValueError("每个邻域点数必须至少为3")

        if self.voxel_size <= 0:
            raise ValueError("voxel_size 必须大于0")

        if not 0.0 < self.contour_probability_threshold < 1.0:
            raise ValueError(
                "contour_probability_threshold 必须位于 (0, 1)"
            )

        if not 0.0 < self.contour_neighbor_ratio <= 1.0:
            raise ValueError(
                "contour_neighbor_ratio 必须位于 (0, 1]"
            )

        if self.minimum_cluster_points < 1:
            raise ValueError("minimum_cluster_points 必须大于0")

        if self.refill_neighbors < 1:
            raise ValueError("refill_neighbors 必须大于0")

        if self.query_chunk_size < 1:
            raise ValueError("query_chunk_size 必须大于0")


@dataclass
class SegmentationResult:
    instance_volume: np.ndarray
    foreground_points: int
    downsampled_points: int
    number_of_instances: int
    used_fallback: bool
    fallback_reason: Optional[str]


def load_mc_dbrg_core(core_path: Path) -> ModuleType:
    """动态加载原 MC_DBRG.py，不执行其 main。"""
    core_path = Path(core_path).resolve()

    if not core_path.is_file():
        raise FileNotFoundError(
            f"找不到 MC-DBRG 核心程序：{core_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "dsr_external_mc_dbrg_core",
        core_path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 MC-DBRG 程序：{core_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required_functions = (
        "voxel_downsample",
        "compute_average_spacing",
        "extract_multi_scale_features",
        "seal_contour_gaps_pure_topology",
        "secondary_merge_clusters_by_geometry",
        "reassign_unsegmented_points",
    )

    missing = [
        name
        for name in required_functions
        if not callable(getattr(module, name, None))
    ]

    if missing:
        raise AttributeError(
            f"MC_DBRG.py 缺少必要函数：{missing}"
        )

    return module


def expected_file_bytes(shape: Sequence[int]) -> int:
    return math.prod(shape) * np.dtype(np.float32).itemsize


def sample_index(path: Path) -> int:
    match = SAMPLE_PATTERN.fullmatch(path.name)

    if match is None:
        raise ValueError(
            f"文件名不符合 syn_xxxx.dat 约定：{path.name}"
        )

    return int(match.group(1))


def discover_binary_files(input_directory: Path) -> List[Path]:
    input_directory = Path(input_directory).resolve()

    if not input_directory.is_dir():
        raise FileNotFoundError(
            f"binary 目录不存在：{input_directory}"
        )

    dat_files = list(input_directory.glob("*.dat"))
    invalid = [
        path.name
        for path in dat_files
        if SAMPLE_PATTERN.fullmatch(path.name) is None
    ]

    if invalid:
        raise ValueError(
            "binary 目录中存在非标准名称的 .dat 文件："
            f"{invalid[:20]}"
        )

    files = sorted(dat_files, key=sample_index)
    indices = [sample_index(path) for path in files]

    if len(indices) != len(set(indices)):
        raise ValueError("binary 目录中存在重复样本编号")

    return files


def read_binary_volume(
    path: Path,
    shape: Sequence[int],
) -> np.ndarray:
    """严格读取 float32 0/1 三维体。"""
    path = Path(path)
    expected_bytes = expected_file_bytes(shape)

    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在：{path}")

    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"{path} 文件大小错误："
            f"应为 {expected_bytes} 字节，"
            f"实际为 {path.stat().st_size} 字节"
        )

    flat = np.fromfile(path, dtype=np.float32)

    if flat.size != math.prod(shape):
        raise ValueError(f"{path} 体素数与形状不匹配")

    if not np.isfinite(flat).all():
        raise ValueError(f"{path} 中包含 NaN 或 Inf")

    if not np.all((flat == 0.0) | (flat == 1.0)):
        values = np.unique(flat)[:20]
        raise ValueError(
            f"{path} 不是严格0/1数据，值示例：{values.tolist()}"
        )

    return flat.reshape(tuple(shape))


def validate_instance_volume(
    instance_volume: np.ndarray,
    binary_volume: np.ndarray,
) -> int:
    """
    检查实例标签是否满足：
        - 与 binary 形状相同；
        - float32 可安全表示的非负整数；
        - 背景/前景与 binary 完全一致；
        - 正数实例编号紧凑为 1..K。
    """
    if instance_volume.shape != binary_volume.shape:
        raise ValueError(
            "实例标签与 binary 形状不同："
            f"{instance_volume.shape} != {binary_volume.shape}"
        )

    if not np.isfinite(instance_volume).all():
        raise ValueError("实例标签中包含 NaN 或 Inf")

    if np.any(instance_volume < 0):
        raise ValueError("实例标签中包含负数")

    rounded = np.rint(instance_volume)

    if not np.array_equal(instance_volume, rounded):
        raise ValueError("实例标签中包含非整数")

    if not np.array_equal(instance_volume > 0, binary_volume > 0):
        mismatch = int(
            np.count_nonzero(
                (instance_volume > 0) != (binary_volume > 0)
            )
        )
        raise ValueError(
            "实例标签前景与 binary 不一致，"
            f"差异体素数：{mismatch}"
        )

    positive_ids = np.unique(instance_volume[instance_volume > 0])
    expected_ids = np.arange(
        1,
        positive_ids.size + 1,
        dtype=positive_ids.dtype,
    )

    if not np.array_equal(positive_ids, expected_ids):
        raise ValueError(
            "实例编号必须紧凑为 1..K，"
            f"实际为：{positive_ids[:30].tolist()}"
        )

    return int(positive_ids.size)


def read_existing_instance_volume(
    path: Path,
    binary_volume: np.ndarray,
) -> int:
    if path.stat().st_size != binary_volume.size * 4:
        raise ValueError(f"已有输出大小错误：{path}")

    output = np.fromfile(path, dtype=np.float32).reshape(
        binary_volume.shape
    )
    return validate_instance_volume(output, binary_volume)


def atomic_write_float32_volume(
    path: Path,
    volume: np.ndarray,
    overwrite: bool,
) -> None:
    """原子写入DAT，防止中途终止留下半个文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not overwrite:
        raise FileExistsError(f"输出已存在：{path}")

    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.asarray(volume, dtype=np.float32).tofile(temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        if path.exists() and not overwrite:
            raise FileExistsError(f"输出已存在：{path}")

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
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


def build_robust_delaunay(points: np.ndarray) -> Delaunay:
    """
    QJ 对近似共面的断层点作微小扰动，
    比原程序直接 Delaunay(points) 更不容易因 Qhull 退化而中断。
    """
    try:
        return Delaunay(points, qhull_options="QJ Qbb Qc")
    except QhullError:
        return Delaunay(points)


def run_region_growing(
    points: np.ndarray,
    normals: np.ndarray,
    is_contour: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    parameters: MCDBRGParameters,
) -> np.ndarray:
    """
    原 run_mc_dbrg_segmentation 的批处理版。

    直接复用已构建的稳健 Delaunay 邻接表，
    避免每个样本重复构建两次拓扑网。
    """
    number_of_points = len(points)
    point_labels = np.full(number_of_points, -1, dtype=np.int64)
    unvisited = set(np.flatnonzero(~is_contour).tolist())
    cluster_id = 0
    cosine_threshold = np.cos(
        np.radians(parameters.growth_angle_degrees)
    )

    while unvisited:
        seed = min(unvisited)
        queue = deque([seed])
        current_cluster = {seed}
        unvisited.remove(seed)
        cluster_areas: List[float] = []

        while queue:
            current = queue.popleft()
            start, end = indptr[current], indptr[current + 1]
            neighbors = indices[start:end]
            neighbors = neighbors[neighbors < number_of_points]

            if neighbors.size == 0:
                continue

            distances = np.linalg.norm(
                points[neighbors] - points[current],
                axis=1,
            )
            median_distance = float(np.median(distances))

            for local_index, neighbor_value in enumerate(neighbors):
                neighbor = int(neighbor_value)

                if neighbor not in unvisited:
                    continue

                if is_contour[neighbor]:
                    continue

                distance = float(distances[local_index])

                if (
                    median_distance > 0
                    and distance
                    > median_distance
                    * parameters.density_distance_threshold
                ):
                    continue

                new_area = distance**2

                if len(cluster_areas) > 10:
                    average_area = float(
                        np.mean(cluster_areas[-20:])
                    )

                    if (
                        average_area > 0
                        and new_area
                        > average_area
                        * parameters.area_ratio_threshold
                    ):
                        continue

                normal_similarity = abs(
                    float(
                        np.dot(
                            normals[current],
                            normals[neighbor],
                        )
                    )
                )

                if normal_similarity < cosine_threshold:
                    continue

                unvisited.remove(neighbor)
                current_cluster.add(neighbor)
                queue.append(neighbor)
                cluster_areas.append(new_area)

        if len(current_cluster) > parameters.minimum_cluster_points:
            cluster_indices = np.fromiter(
                current_cluster,
                dtype=np.int64,
            )
            point_labels[cluster_indices] = cluster_id
            cluster_id += 1

    return point_labels


def repair_and_compact_point_labels(
    points: np.ndarray,
    labels: np.ndarray,
) -> Optional[np.ndarray]:
    """
    用最近已归类点修复残留 -1，再紧凑化为 0..K-1。

    如果一个有效簇都没有，返回 None，上层改用
    三维连通域作为明确标记的降级结果。
    """
    labels = np.asarray(labels, dtype=np.int64).copy()
    valid_mask = labels >= 0

    if not np.any(valid_mask):
        return None

    invalid_mask = ~valid_mask

    if np.any(invalid_mask):
        tree = cKDTree(points[valid_mask])
        _, nearest = tree.query(points[invalid_mask], k=1)
        labels[invalid_mask] = labels[valid_mask][nearest]

    unique_labels = np.unique(labels)
    compact = np.empty_like(labels)

    for new_label, old_label in enumerate(unique_labels):
        compact[labels == old_label] = new_label

    return compact


def upsample_point_labels_to_volume(
    raw_coordinates: np.ndarray,
    downsampled_points: np.ndarray,
    downsampled_labels: np.ndarray,
    shape: Sequence[int],
    chunk_size: int,
) -> np.ndarray:
    """
    将下采样点的0基实例标签映射回全部前景体素，
    并转成背景0、实例1..K的完整三维体。
    """
    tree = cKDTree(downsampled_points)
    raw_labels = np.empty(len(raw_coordinates), dtype=np.int64)

    for start in range(0, len(raw_coordinates), chunk_size):
        end = min(start + chunk_size, len(raw_coordinates))
        _, nearest = tree.query(
            raw_coordinates[start:end],
            k=1,
        )
        raw_labels[start:end] = downsampled_labels[nearest] + 1

    output = np.zeros(tuple(shape), dtype=np.float32)
    integer_coordinates = raw_coordinates.astype(np.int64, copy=False)
    output[
        integer_coordinates[:, 0],
        integer_coordinates[:, 1],
        integer_coordinates[:, 2],
    ] = raw_labels.astype(np.float32)

    return output


def connected_component_fallback(
    binary_volume: np.ndarray,
) -> np.ndarray:
    """
    MC-DBRG 完全无法形成有效簇时的降级路径。

    使用26邻域三维连通域，并在报告中标记 used_fallback=true，
    不会将它伪装成正常MC-DBRG结果。
    """
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    labels, _ = connected_component_label(
        binary_volume > 0,
        structure=structure,
    )
    return labels.astype(np.float32)


def segment_binary_volume(
    binary_volume: np.ndarray,
    core: ModuleType,
    parameters: MCDBRGParameters,
    allow_fallback: bool,
) -> SegmentationResult:
    """对单个二值体执行无GUI的MC-DBRG实例分割。"""
    parameters.validate()
    foreground_coordinates = np.argwhere(binary_volume > 0)
    foreground_count = int(len(foreground_coordinates))

    if foreground_count == 0:
        empty = np.zeros_like(binary_volume, dtype=np.float32)
        return SegmentationResult(
            instance_volume=empty,
            foreground_points=0,
            downsampled_points=0,
            number_of_instances=0,
            used_fallback=False,
            fallback_reason=None,
        )

    raw_points = foreground_coordinates.astype(np.float64)
    fallback_reason: Optional[str] = None

    try:
        point_cloud = core.o3d.geometry.PointCloud()
        point_cloud.points = core.o3d.utility.Vector3dVector(raw_points)
        point_cloud, _ = core.voxel_downsample(
            point_cloud,
            parameters.voxel_size,
        )
        downsampled_points = np.asarray(point_cloud.points)

        minimum_required = max(
            4,
            max(parameters.neighborhood_sizes) + 1,
        )

        if len(downsampled_points) < minimum_required:
            raise RuntimeError(
                "下采样后点数过少："
                f"{len(downsampled_points)} < {minimum_required}"
            )

        features, roughness, normals = (
            core.extract_multi_scale_features(
                point_cloud,
                list(parameters.neighborhood_sizes),
            )
        )

        if not np.isfinite(features).all():
            raise RuntimeError("几何特征中包含 NaN 或 Inf")

        if not np.isfinite(normals).all():
            raise RuntimeError("法向量中包含 NaN 或 Inf")

        normalized_features = MinMaxScaler().fit_transform(features)
        gmm = GaussianMixture(
            n_components=2,
            random_state=parameters.random_seed,
            n_init=10,
            covariance_type="full",
        )
        gmm.fit(normalized_features)
        hard_labels = gmm.predict(normalized_features)

        mean_roughness = []
        for component in (0, 1):
            component_mask = hard_labels == component
            mean_roughness.append(
                float(np.mean(roughness[component_mask]))
                if np.any(component_mask)
                else -np.inf
            )

        contour_component = int(np.argmax(mean_roughness))
        contour_probability = gmm.predict_proba(
            normalized_features
        )[:, contour_component]
        raw_contour = (
            contour_probability
            >= parameters.contour_probability_threshold
        )

        triangulation = build_robust_delaunay(downsampled_points)
        indptr, indices = triangulation.vertex_neighbor_vertices
        final_contour = core.seal_contour_gaps_pure_topology(
            indptr=indptr,
            indices=indices,
            is_contour=raw_contour,
            ratio_thresh=parameters.contour_neighbor_ratio,
            iterations=parameters.contour_iterations,
        )

        initial_labels = run_region_growing(
            points=downsampled_points,
            normals=normals,
            is_contour=final_contour,
            indptr=indptr,
            indices=indices,
            parameters=parameters,
        )

        if not np.any(initial_labels >= 0):
            raise RuntimeError(
                "MC-DBRG 区域生长没有形成任何有效簇"
            )

        merged_labels = core.secondary_merge_clusters_by_geometry(
            points_np=downsampled_points,
            labels=initial_labels,
            angle_thresh_deg=parameters.merge_angle_degrees,
            max_proj_dist=parameters.maximum_projection_distance,
        )

        assigned_count = int(np.count_nonzero(merged_labels >= 0))

        if assigned_count == 0:
            raise RuntimeError("几何合并后没有有效簇")

        refill_neighbors = min(
            parameters.refill_neighbors,
            assigned_count,
        )
        refilled_labels = core.reassign_unsegmented_points(
            points_np=downsampled_points,
            point_labels=merged_labels,
            k_neighbors=refill_neighbors,
        )
        compact_labels = repair_and_compact_point_labels(
            downsampled_points,
            refilled_labels,
        )

        if compact_labels is None:
            raise RuntimeError("轮廓回填后没有有效簇")

        instance_volume = upsample_point_labels_to_volume(
            raw_coordinates=raw_points,
            downsampled_points=downsampled_points,
            downsampled_labels=compact_labels,
            shape=parameters.volume_shape,
            chunk_size=parameters.query_chunk_size,
        )
        number_of_instances = validate_instance_volume(
            instance_volume,
            binary_volume,
        )

        return SegmentationResult(
            instance_volume=instance_volume,
            foreground_points=foreground_count,
            downsampled_points=int(len(downsampled_points)),
            number_of_instances=number_of_instances,
            used_fallback=False,
            fallback_reason=None,
        )

    except Exception as error:
        fallback_reason = (
            f"{type(error).__name__}: {error}"
        )

        if not allow_fallback:
            raise RuntimeError(
                "MC-DBRG 未完成，已拒绝用连通域冒充伪标签B："
                f"{fallback_reason}"
            ) from error

        fallback_volume = connected_component_fallback(binary_volume)
        number_of_instances = validate_instance_volume(
            fallback_volume,
            binary_volume,
        )

        return SegmentationResult(
            instance_volume=fallback_volume,
            foreground_points=foreground_count,
            downsampled_points=0,
            number_of_instances=number_of_instances,
            used_fallback=True,
            fallback_reason=fallback_reason,
        )


def process_one_file(
    input_path: Path,
    output_directory: Path,
    log_directory: Path,
    core: ModuleType,
    parameters: MCDBRGParameters,
    overwrite: bool,
    verbose_core: bool,
    allow_fallback: bool,
) -> Dict[str, Any]:
    """处理单文件，输出文件名与输入完全一致。"""
    started = time.time()
    output_path = output_directory / input_path.name
    binary_volume = read_binary_volume(
        input_path,
        parameters.volume_shape,
    )

    if output_path.exists() and not overwrite:
        number_of_instances = read_existing_instance_volume(
            output_path,
            binary_volume,
        )
        return {
            "sample_id": input_path.stem,
            "input_path": str(input_path),
            "output_path": str(output_path),
            "status": "skipped_valid_existing",
            "foreground_points": int(np.count_nonzero(binary_volume)),
            "downsampled_points": None,
            "number_of_instances": number_of_instances,
            "used_fallback": None,
            "fallback_reason": None,
            "elapsed_seconds": round(time.time() - started, 3),
        }

    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / f"{input_path.stem}.log"

    if verbose_core:
        result = segment_binary_volume(
            binary_volume,
            core,
            parameters,
            allow_fallback,
        )
    else:
        with log_path.open("w", encoding="utf-8") as log_file:
            with contextlib.redirect_stdout(log_file):
                with contextlib.redirect_stderr(log_file):
                    result = segment_binary_volume(
                        binary_volume,
                        core,
                        parameters,
                        allow_fallback,
                    )

    validate_instance_volume(
        result.instance_volume,
        binary_volume,
    )
    atomic_write_float32_volume(
        output_path,
        result.instance_volume,
        overwrite=overwrite,
    )

    return {
        "sample_id": input_path.stem,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "log_path": str(log_path),
        "status": "written",
        "foreground_points": result.foreground_points,
        "downsampled_points": result.downsampled_points,
        "number_of_instances": result.number_of_instances,
        "used_fallback": result.used_fallback,
        "fallback_reason": result.fallback_reason,
        "elapsed_seconds": round(time.time() - started, 3),
    }


def select_input_files(
    files: Iterable[Path],
    start_index: Optional[int],
    end_index: Optional[int],
    limit: Optional[int],
) -> List[Path]:
    selected = []

    for path in files:
        index = sample_index(path)

        if start_index is not None and index < start_index:
            continue

        if end_index is not None and index > end_index:
            continue

        selected.append(path)

    if limit is not None:
        if limit < 1:
            raise ValueError("limit 必须大于0")
        selected = selected[:limit]

    return selected


def preflight_binary_directory(
    input_directory: Path,
    shape: Sequence[int],
) -> Dict[str, Any]:
    """逐个读取全部 binary，防止运行数小时后才遇到坏文件。"""
    files = discover_binary_files(input_directory)

    if not files:
        raise RuntimeError(f"binary 目录中没有 .dat：{input_directory}")

    foreground_counts = []

    for position, path in enumerate(files, start=1):
        volume = read_binary_volume(path, shape)
        foreground_counts.append(int(np.count_nonzero(volume)))

        if position % 25 == 0 or position == len(files):
            print(f"[preflight {position:03d}/{len(files):03d}] {path.name}")

    indices = [sample_index(path) for path in files]
    missing_between = sorted(
        set(range(min(indices), max(indices) + 1)) - set(indices)
    )

    return {
        "number_of_files": len(files),
        "first_sample": files[0].stem,
        "last_sample": files[-1].stem,
        "missing_indices_between_first_and_last": missing_between,
        "minimum_foreground_points": min(foreground_counts),
        "maximum_foreground_points": max(foreground_counts),
        "mean_foreground_points": float(np.mean(foreground_counts)),
    }


def run_batch(
    input_files: Sequence[Path],
    output_directory: Path,
    report_path: Path,
    core: ModuleType,
    core_path: Path,
    parameters: MCDBRGParameters,
    overwrite: bool,
    stop_on_error: bool,
    verbose_core: bool,
    allow_fallback: bool,
) -> Dict[str, Any]:
    output_directory.mkdir(parents=True, exist_ok=True)
    log_directory = output_directory / "mc_dbrg_logs"
    records: List[Dict[str, Any]] = []
    batch_started = time.time()

    report: Dict[str, Any] = {
        "method": "MC-DBRG",
        "core_path": str(Path(core_path).resolve()),
        "input_files": len(input_files),
        "allow_fallback": allow_fallback,
        "parameters": asdict(parameters),
        "records": records,
    }

    for position, input_path in enumerate(input_files, start=1):
        print(
            f"\n[MC-DBRG {position:03d}/{len(input_files):03d}] "
            f"{input_path.name}"
        )

        try:
            record = process_one_file(
                input_path=input_path,
                output_directory=output_directory,
                log_directory=log_directory,
                core=core,
                parameters=parameters,
                overwrite=overwrite,
                verbose_core=verbose_core,
                allow_fallback=allow_fallback,
            )
            records.append(record)
            print(
                f"  status={record['status']} "
                f"instances={record['number_of_instances']} "
                f"fallback={record['used_fallback']} "
                f"time={record['elapsed_seconds']}s"
            )

        except Exception as error:
            records.append(
                {
                    "sample_id": input_path.stem,
                    "input_path": str(input_path),
                    "output_path": str(
                        output_directory / input_path.name
                    ),
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                }
            )
            print(
                f"  FAILED: {type(error).__name__}: {error}"
            )

            report["elapsed_seconds"] = round(
                time.time() - batch_started,
                3,
            )
            atomic_write_json(report_path, report)

            if stop_on_error:
                raise

        report["elapsed_seconds"] = round(
            time.time() - batch_started,
            3,
        )
        atomic_write_json(report_path, report)

    status_counts: Dict[str, int] = {}

    for record in records:
        status = record["status"]
        status_counts[status] = status_counts.get(status, 0) + 1

    report["status_counts"] = status_counts
    report["fallback_count"] = sum(
        record.get("used_fallback") is True
        for record in records
    )
    report["elapsed_seconds"] = round(
        time.time() - batch_started,
        3,
    )
    atomic_write_json(report_path, report)
    return report


def check_outputs(
    input_directory: Path,
    output_directory: Path,
    shape: Sequence[int],
    allow_partial: bool,
) -> Dict[str, Any]:
    input_files = discover_binary_files(input_directory)
    records = []
    missing = []

    for input_path in input_files:
        output_path = output_directory / input_path.name

        if not output_path.is_file():
            missing.append(input_path.name)
            continue

        binary = read_binary_volume(input_path, shape)
        instances = read_existing_instance_volume(
            output_path,
            binary,
        )
        records.append(
            {
                "sample_id": input_path.stem,
                "number_of_instances": instances,
            }
        )

    if missing and not allow_partial:
        raise RuntimeError(
            f"pseudo_b 缺少 {len(missing)} 个文件，"
            f"例如：{missing[:20]}"
        )

    return {
        "expected_outputs": len(input_files),
        "valid_outputs": len(records),
        "missing_outputs": missing,
        "records": records,
    }


def run_self_test(core_path: Path) -> None:
    """快速测试命名、DAT读写、实例约束和核心加载。"""
    core = load_mc_dbrg_core(core_path)

    with tempfile.TemporaryDirectory(
        prefix="dsr_mc_dbrg_test_"
    ) as temporary_directory:
        root = Path(temporary_directory)
        input_directory = root / "binary"
        output_directory = root / "pseudo_b"
        input_directory.mkdir(parents=True)

        shape = (8, 8, 8)
        binary = np.zeros(shape, dtype=np.float32)
        binary[1:3, 1:4, 1:4] = 1.0
        binary[5:7, 4:7, 4:7] = 1.0
        binary.tofile(input_directory / "syn_0000.dat")
        binary.tofile(input_directory / "syn_0001.dat")

        discovered = discover_binary_files(input_directory)

        if [path.name for path in discovered] != [
            "syn_0000.dat",
            "syn_0001.dat",
        ]:
            raise AssertionError("样本发现或排序错误")

        loaded = read_binary_volume(
            input_directory / "syn_0000.dat",
            shape,
        )

        instances = np.zeros(shape, dtype=np.float32)
        instances[1:3, 1:4, 1:4] = 1.0
        instances[5:7, 4:7, 4:7] = 2.0
        number_of_instances = validate_instance_volume(
            instances,
            loaded,
        )

        if number_of_instances != 2:
            raise AssertionError("实例计数错误")

        output_path = output_directory / "syn_0000.dat"
        atomic_write_float32_volume(
            output_path,
            instances,
            overwrite=False,
        )
        restored_instances = read_existing_instance_volume(
            output_path,
            loaded,
        )

        if restored_instances != 2:
            raise AssertionError("DAT输出恢复错误")

        fallback = connected_component_fallback(loaded)
        fallback_instances = validate_instance_volume(
            fallback,
            loaded,
        )

        if fallback_instances != 2:
            raise AssertionError("连通域降级路径错误")

        print("MC-DBRG pseudo_b generator self-test passed.")
        print("core loaded           :", core_path.resolve())
        print("discovered inputs      :", len(discovered))
        print("float32 DAT restored   :", True)
        print("background label       :", 0)
        print("instance labels        :", [1, 2])
        print("foreground preserved   :", True)
        print("GUI required           :", False)


def make_parameters(arguments: argparse.Namespace) -> MCDBRGParameters:
    return MCDBRGParameters(
        volume_shape=tuple(arguments.volume_shape),
        neighborhood_sizes=tuple(arguments.neighborhood_sizes),
        voxel_size=arguments.voxel_size,
        contour_probability_threshold=(
            arguments.contour_probability_threshold
        ),
        contour_neighbor_ratio=arguments.contour_neighbor_ratio,
        contour_iterations=arguments.contour_iterations,
        area_ratio_threshold=arguments.area_ratio_threshold,
        density_distance_threshold=arguments.density_distance_threshold,
        growth_angle_degrees=arguments.growth_angle_degrees,
        minimum_cluster_points=arguments.minimum_cluster_points,
        merge_angle_degrees=arguments.merge_angle_degrees,
        maximum_projection_distance=(
            arguments.maximum_projection_distance
        ),
        refill_neighbors=arguments.refill_neighbors,
        random_seed=arguments.random_seed,
        query_chunk_size=arguments.query_chunk_size,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="批量生成DSR-FIS的MC-DBRG伪标签B"
    )
    parser.add_argument(
        "action",
        choices=(
            "self-test",
            "preflight",
            "single",
            "run",
            "check",
        ),
    )
    parser.add_argument(
        "--core-path",
        type=Path,
        default=DEFAULT_CORE_PATH,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=CFG.binary_dir,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CFG.pseudo_b_dir,
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--sample-id",
        type=str,
        default="syn_0000",
        help="single 时要处理的样本，不带.dat也可以",
    )
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--verbose-core", action="store_true")
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help=(
            "MC-DBRG失败时允许用26邻域连通域降级；"
            "默认关闭，防止混入非MC-DBRG标签"
        ),
    )
    parser.add_argument("--allow-partial", action="store_true")

    parser.add_argument(
        "--volume-shape",
        nargs=3,
        type=int,
        default=list(CFG.volume_shape),
    )
    parser.add_argument(
        "--neighborhood-sizes",
        nargs="+",
        type=int,
        default=[15, 35, 50],
    )
    parser.add_argument("--voxel-size", type=float, default=3.0)
    parser.add_argument(
        "--contour-probability-threshold",
        type=float,
        default=0.75,
    )
    parser.add_argument(
        "--contour-neighbor-ratio",
        type=float,
        default=0.75,
    )
    parser.add_argument("--contour-iterations", type=int, default=5)
    parser.add_argument(
        "--area-ratio-threshold",
        type=float,
        default=2.5,
    )
    parser.add_argument(
        "--density-distance-threshold",
        type=float,
        default=1.2,
    )
    parser.add_argument(
        "--growth-angle-degrees",
        type=float,
        default=15.0,
    )
    parser.add_argument(
        "--minimum-cluster-points",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--merge-angle-degrees",
        type=float,
        default=15.0,
    )
    parser.add_argument(
        "--maximum-projection-distance",
        type=float,
        default=5.0,
    )
    parser.add_argument("--refill-neighbors", type=int, default=30)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument(
        "--query-chunk-size",
        type=int,
        default=250_000,
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    arguments = parser.parse_args()

    if arguments.action == "self-test":
        run_self_test(arguments.core_path)
        return

    parameters = make_parameters(arguments)
    parameters.validate()
    input_directory = arguments.input_dir.resolve()
    output_directory = arguments.output_dir.resolve()

    if arguments.action == "preflight":
        core = load_mc_dbrg_core(arguments.core_path)
        summary = preflight_binary_directory(
            input_directory,
            parameters.volume_shape,
        )
        print("MC-DBRG preflight passed.")
        print("core path               :", arguments.core_path.resolve())
        print("Open3D version          :", core.o3d.__version__)
        print("number of binary files  :", summary["number_of_files"])
        print("first sample            :", summary["first_sample"])
        print("last sample             :", summary["last_sample"])
        print("missing middle indices  :", summary["missing_indices_between_first_and_last"])
        print("foreground point range  :", (
            summary["minimum_foreground_points"],
            summary["maximum_foreground_points"],
        ))
        print("mean foreground points  :", summary["mean_foreground_points"])
        return

    if arguments.action == "check":
        summary = check_outputs(
            input_directory=input_directory,
            output_directory=output_directory,
            shape=parameters.volume_shape,
            allow_partial=arguments.allow_partial,
        )
        print("MC-DBRG pseudo_b output check passed.")
        print("expected outputs :", summary["expected_outputs"])
        print("valid outputs    :", summary["valid_outputs"])
        print("missing outputs  :", len(summary["missing_outputs"]))
        return

    core = load_mc_dbrg_core(arguments.core_path)
    files = discover_binary_files(input_directory)

    if arguments.action == "single":
        sample_name = arguments.sample_id
        if not sample_name.endswith(".dat"):
            sample_name += ".dat"

        input_path = input_directory / sample_name

        if not input_path.is_file():
            parser.error(f"样本不存在：{input_path}")

        selected_files = [input_path]
    else:
        selected_files = select_input_files(
            files,
            start_index=arguments.start_index,
            end_index=arguments.end_index,
            limit=arguments.limit,
        )

    if not selected_files:
        raise RuntimeError("没有选中任何 binary 样本")

    report_path = (
        arguments.report_path.resolve()
        if arguments.report_path is not None
        else output_directory / "mc_dbrg_report.json"
    )
    report = run_batch(
        input_files=selected_files,
        output_directory=output_directory,
        report_path=report_path,
        core=core,
        core_path=arguments.core_path,
        parameters=parameters,
        overwrite=arguments.overwrite,
        stop_on_error=arguments.stop_on_error,
        verbose_core=arguments.verbose_core,
        allow_fallback=arguments.allow_fallback,
    )

    print("\nMC-DBRG batch finished.")
    print("status counts :", report["status_counts"])
    print("fallback count:", report["fallback_count"])
    print("elapsed seconds:", report["elapsed_seconds"])
    print("report path   :", report_path)

    failed = report["status_counts"].get("failed", 0)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np

from c2r_config import CFG, C2RConfig


# 128³坐标可由uint8无损表达；当前A/B最大实例号均为14，uint16保留
# 足够余量。每个前景点固定占8 bytes。
POINT_DTYPE = np.dtype(
    [
        ("d", "u1"),
        ("h", "u1"),
        ("w", "u1"),
        ("binary", "u1"),
        ("pseudo_a", "<u2"),
        ("pseudo_b", "<u2"),
    ],
    align=False,
)

# 验证/测试只需要binary和人工clean标签，每个前景点固定占6 bytes。
CLEAN_POINT_DTYPE = np.dtype(
    [
        ("d", "u1"),
        ("h", "u1"),
        ("w", "u1"),
        ("binary", "u1"),
        ("clean", "<u2"),
    ],
    align=False,
)


def _validate_binary(binary: np.ndarray) -> None:
    if binary.ndim != 3:
        raise ValueError("合并数据必须是三维体")
    if max(binary.shape) > 256:
        raise ValueError("当前uint8坐标格式只支持每个空间轴不超过256")
    if not np.isfinite(binary).all():
        raise ValueError("binary包含NaN或Inf")
    if not np.all(
        np.isclose(binary, 0.0, atol=1e-6)
        | np.isclose(binary, 1.0, atol=1e-6)
    ):
        raise ValueError("binary不是严格0-1数据")


def _validate_instance_labels(
    name: str,
    labels: np.ndarray,
    binary: np.ndarray,
) -> None:
    if labels.shape != binary.shape:
        raise ValueError(f"binary和{name}形状不一致")
    if not np.isfinite(labels).all():
        raise ValueError(f"{name}包含NaN或Inf")
    rounded = np.rint(labels)
    if np.max(np.abs(labels - rounded)) > 1e-4:
        raise ValueError(f"{name}包含非整数标签")
    if np.min(rounded) < 0 or np.max(rounded) > np.iinfo(np.uint16).max:
        raise ValueError(f"{name}超出uint16实例编号范围")
    if np.any(rounded[binary <= 0.5] != 0):
        raise ValueError(
            f"{name}在binary背景中含非零标签；稀疏合并会丢失这些值，请先修正数据"
        )


def _validate_dense_inputs(
    binary: np.ndarray,
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
) -> None:
    if binary.shape != pseudo_a.shape or binary.shape != pseudo_b.shape:
        raise ValueError("binary、pseudo_a、pseudo_b形状不一致")
    _validate_binary(binary)
    for name, labels in (("pseudo_a", pseudo_a), ("pseudo_b", pseudo_b)):
        _validate_instance_labels(name, labels, binary)


def pack_dense_volumes(
    binary: np.ndarray,
    pseudo_a: np.ndarray,
    pseudo_b: np.ndarray,
) -> np.ndarray:
    """把三个稠密体无损转换为只保存binary前景点的结构化记录。"""
    _validate_dense_inputs(binary, pseudo_a, pseudo_b)
    foreground = binary > 0.5
    coordinates = np.nonzero(foreground)
    points = np.empty(int(foreground.sum()), dtype=POINT_DTYPE)
    points["d"] = coordinates[0]
    points["h"] = coordinates[1]
    points["w"] = coordinates[2]
    points["binary"] = np.rint(binary[foreground]).astype(np.uint8, copy=False)
    points["pseudo_a"] = np.rint(pseudo_a[foreground]).astype(np.uint16, copy=False)
    points["pseudo_b"] = np.rint(pseudo_b[foreground]).astype(np.uint16, copy=False)
    return points


def pack_clean_volume(binary: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """把验证/测试的binary和人工clean标签合并为单个稀疏点文件。"""
    _validate_binary(binary)
    _validate_instance_labels("clean", clean, binary)
    foreground = binary > 0.5
    coordinates = np.nonzero(foreground)
    points = np.empty(int(foreground.sum()), dtype=CLEAN_POINT_DTYPE)
    points["d"] = coordinates[0]
    points["h"] = coordinates[1]
    points["w"] = coordinates[2]
    points["binary"] = np.rint(binary[foreground]).astype(np.uint8, copy=False)
    points["clean"] = np.rint(clean[foreground]).astype(np.uint16, copy=False)
    return points


def unpack_point_records(
    points: np.ndarray,
    volume_shape: Tuple[int, int, int],
    validate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """恢复与旧DSRVolumeDataset完全相同的稠密网络输入和标签。"""
    if points.dtype != POINT_DTYPE:
        raise ValueError(f"合并文件dtype错误：{points.dtype} != {POINT_DTYPE}")
    depth, height, width = volume_shape
    d = np.asarray(points["d"], dtype=np.int64)
    h = np.asarray(points["h"], dtype=np.int64)
    w = np.asarray(points["w"], dtype=np.int64)
    if (
        np.any(d >= depth) or np.any(h >= height) or np.any(w >= width)
        or np.any(points["binary"] != 1)
    ):
        raise ValueError("合并文件包含越界坐标或非1前景记录")
    linear = d * height * width + h * width + w
    if validate and np.unique(linear).size != linear.size:
        raise ValueError("合并文件包含重复坐标")
    voxel_count = int(np.prod(volume_shape))
    binary = np.zeros(voxel_count, dtype=np.float32)
    pseudo_a = np.zeros(voxel_count, dtype=np.int64)
    pseudo_b = np.zeros(voxel_count, dtype=np.int64)
    binary[linear] = points["binary"].astype(np.float32, copy=False)
    pseudo_a[linear] = points["pseudo_a"].astype(np.int64, copy=False)
    pseudo_b[linear] = points["pseudo_b"].astype(np.int64, copy=False)
    return (
        binary.reshape(volume_shape),
        pseudo_a.reshape(volume_shape),
        pseudo_b.reshape(volume_shape),
    )


def unpack_clean_point_records(
    points: np.ndarray,
    volume_shape: Tuple[int, int, int],
    validate: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """恢复验证/测试所需的稠密binary与clean标签体。"""
    if points.dtype != CLEAN_POINT_DTYPE:
        raise ValueError(
            f"clean合并文件dtype错误：{points.dtype} != {CLEAN_POINT_DTYPE}"
        )
    depth, height, width = volume_shape
    d = np.asarray(points["d"], dtype=np.int64)
    h = np.asarray(points["h"], dtype=np.int64)
    w = np.asarray(points["w"], dtype=np.int64)
    if (
        np.any(d >= depth) or np.any(h >= height) or np.any(w >= width)
        or np.any(points["binary"] != 1)
    ):
        raise ValueError("clean合并文件包含越界坐标或非1前景记录")
    linear = d * height * width + h * width + w
    if validate and np.unique(linear).size != linear.size:
        raise ValueError("clean合并文件包含重复坐标")
    voxel_count = int(np.prod(volume_shape))
    binary = np.zeros(voxel_count, dtype=np.float32)
    clean = np.zeros(voxel_count, dtype=np.int64)
    binary[linear] = points["binary"].astype(np.float32, copy=False)
    clean[linear] = points["clean"].astype(np.int64, copy=False)
    return binary.reshape(volume_shape), clean.reshape(volume_shape)


def load_packed_sample(
    path: Path,
    volume_shape: Tuple[int, int, int],
    validate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.load(path, allow_pickle=False, mmap_mode="r")
    return unpack_point_records(points, volume_shape, validate=validate)


def load_packed_clean_sample(
    path: Path,
    volume_shape: Tuple[int, int, int],
    validate: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    points = np.load(path, allow_pickle=False, mmap_mode="r")
    return unpack_clean_point_records(points, volume_shape, validate=validate)


def _read_dense_dat(path: Path, shape: Tuple[int, int, int]) -> np.ndarray:
    volume = np.fromfile(path, dtype=np.float32)
    expected = int(np.prod(shape))
    if volume.size != expected:
        raise ValueError(f"{path}体素数错误：{volume.size} != {expected}")
    return volume.reshape(shape)


def _write_points_atomic(path: Path, points: np.ndarray, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, points, allow_pickle=False)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def training_sample_ids(config: C2RConfig = CFG) -> Iterable[str]:
    return (f"syn_{index:04d}" for index in range(config.train_size))


def evaluation_sample_ids(
    split: str,
    config: C2RConfig = CFG,
) -> Iterable[str]:
    if split == "val":
        start, count = config.train_size, config.val_size
    elif split == "test":
        start = config.train_size + config.val_size
        count = config.test_size
    else:
        raise ValueError("evaluation split必须是val或test")
    return (f"syn_{index:04d}" for index in range(start, start + count))


def packed_directory(config: C2RConfig = CFG, split: str = "train") -> Path:
    names = {
        "train": config.packed_train_dir_name,
        "val": config.packed_val_dir_name,
        "test": config.packed_test_dir_name,
    }
    if split not in names:
        raise ValueError("split必须是train、val或test")
    return config.data_root / names[split]


def build_packed_training_data(
    config: C2RConfig = CFG,
    overwrite: bool = False,
) -> Dict[str, object]:
    output_directory = packed_directory(config)
    output_directory.mkdir(parents=True, exist_ok=True)
    source_bytes = 0
    packed_bytes = 0
    total_points = 0
    samples = []
    for sample_number, sample_id in enumerate(training_sample_ids(config), start=1):
        paths = {
            name: config.data_root / name / f"{sample_id}.dat"
            for name in ("binary", "pseudo_a", "pseudo_b")
        }
        if not all(path.is_file() for path in paths.values()):
            missing = [str(path) for path in paths.values() if not path.is_file()]
            raise FileNotFoundError(f"{sample_id}缺少源文件：{missing}")
        binary = _read_dense_dat(paths["binary"], config.volume_shape)
        pseudo_a = _read_dense_dat(paths["pseudo_a"], config.volume_shape)
        pseudo_b = _read_dense_dat(paths["pseudo_b"], config.volume_shape)
        points = pack_dense_volumes(binary, pseudo_a, pseudo_b)
        target = output_directory / f"{sample_id}.npy"
        _write_points_atomic(target, points, overwrite=overwrite)
        # 无论文件是否已存在都执行一次完整恢复校验，防止旧文件静默混用。
        restored = load_packed_sample(target, config.volume_shape, validate=True)
        foreground = binary > 0.5
        if not np.array_equal(restored[0], (binary > 0.5).astype(np.float32)):
            raise AssertionError(f"{sample_id} binary恢复不一致")
        if not np.array_equal(restored[1][foreground], np.rint(pseudo_a[foreground])):
            raise AssertionError(f"{sample_id} pseudo_a恢复不一致")
        if not np.array_equal(restored[2][foreground], np.rint(pseudo_b[foreground])):
            raise AssertionError(f"{sample_id} pseudo_b恢复不一致")
        source_bytes += sum(path.stat().st_size for path in paths.values())
        packed_bytes += target.stat().st_size
        total_points += int(points.size)
        samples.append({
            "sample_id": sample_id,
            "foreground_points": int(points.size),
            "packed_bytes": target.stat().st_size,
        })
        if sample_number % 20 == 0 or sample_number == config.train_size:
            print(f"packed {sample_number}/{config.train_size}: {sample_id}", flush=True)
    manifest = {
        "format": "c2r_sparse_point_records",
        "format_version": config.packed_format_version,
        "volume_shape": list(config.volume_shape),
        "point_dtype": POINT_DTYPE.descr,
        "sample_count": len(samples),
        "total_foreground_points": total_points,
        "source_bytes": source_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio": packed_bytes / max(source_bytes, 1),
        "samples": samples,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def build_packed_evaluation_data(
    split: str,
    config: C2RConfig = CFG,
    overwrite: bool = False,
) -> Dict[str, object]:
    """构建val或test的binary+clean单文件稀疏数据并逐样本校验。"""
    sample_ids = list(evaluation_sample_ids(split, config))
    output_directory = packed_directory(config, split)
    output_directory.mkdir(parents=True, exist_ok=True)
    source_bytes = 0
    packed_bytes = 0
    total_points = 0
    samples = []
    for sample_number, sample_id in enumerate(sample_ids, start=1):
        binary_path = config.data_root / "binary" / f"{sample_id}.dat"
        clean_path = config.data_root / "clean" / f"{sample_id}.dat"
        missing = [str(path) for path in (binary_path, clean_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{split}/{sample_id}缺少源文件：{missing}")
        binary = _read_dense_dat(binary_path, config.volume_shape)
        clean = _read_dense_dat(clean_path, config.volume_shape)
        points = pack_clean_volume(binary, clean)
        target = output_directory / f"{sample_id}.npy"
        _write_points_atomic(target, points, overwrite=overwrite)
        restored_binary, restored_clean = load_packed_clean_sample(
            target, config.volume_shape, validate=True
        )
        expected_binary = (binary > 0.5).astype(np.float32)
        if not np.array_equal(restored_binary, expected_binary):
            raise AssertionError(f"{split}/{sample_id} binary恢复不一致")
        if not np.array_equal(restored_clean, np.rint(clean).astype(np.int64)):
            raise AssertionError(f"{split}/{sample_id} clean恢复不一致")
        source_bytes += binary_path.stat().st_size + clean_path.stat().st_size
        packed_bytes += target.stat().st_size
        total_points += int(points.size)
        samples.append({
            "sample_id": sample_id,
            "foreground_points": int(points.size),
            "packed_bytes": target.stat().st_size,
        })
        print(
            f"packed {split} {sample_number}/{len(sample_ids)}: {sample_id}",
            flush=True,
        )
    manifest = {
        "format": "c2r_sparse_clean_point_records",
        "format_version": config.packed_format_version,
        "split": split,
        "volume_shape": list(config.volume_shape),
        "point_dtype": CLEAN_POINT_DTYPE.descr,
        "sample_count": len(samples),
        "total_foreground_points": total_points,
        "source_bytes": source_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio": packed_bytes / max(source_bytes, 1),
        "samples": samples,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def validate_packed_training_data(config: C2RConfig = CFG) -> Dict[str, object]:
    root = packed_directory(config)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"缺少{manifest_path}；请先运行 python c2r_packed_data.py build"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != config.packed_format_version:
        raise RuntimeError("合并数据格式版本与当前配置不一致")
    if tuple(manifest.get("volume_shape", ())) != config.volume_shape:
        raise RuntimeError("合并数据空间尺寸与当前配置不一致")
    expected_ids = list(training_sample_ids(config))
    missing = [sample_id for sample_id in expected_ids if not (root / f"{sample_id}.npy").is_file()]
    if missing:
        raise RuntimeError(f"合并训练数据缺少{len(missing)}个样本：{missing[:10]}")
    if int(manifest.get("sample_count", 0)) != config.train_size:
        raise RuntimeError("manifest样本数与训练配置不一致")
    return manifest


def validate_packed_evaluation_data(
    split: str,
    config: C2RConfig = CFG,
) -> Dict[str, object]:
    root = packed_directory(config, split)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"缺少{manifest_path}；请先运行 python c2r_packed_data.py build-eval"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "c2r_sparse_clean_point_records":
        raise RuntimeError(f"{split}合并数据格式名称错误")
    if manifest.get("format_version") != config.packed_format_version:
        raise RuntimeError(f"{split}合并数据格式版本与当前配置不一致")
    if manifest.get("split") != split:
        raise RuntimeError(f"{split} manifest中的split字段错误")
    if tuple(manifest.get("volume_shape", ())) != config.volume_shape:
        raise RuntimeError(f"{split}合并数据空间尺寸与当前配置不一致")
    expected_ids = list(evaluation_sample_ids(split, config))
    missing = [
        sample_id for sample_id in expected_ids
        if not (root / f"{sample_id}.npy").is_file()
    ]
    if missing:
        raise RuntimeError(f"合并{split}数据缺少{len(missing)}个样本：{missing[:10]}")
    if int(manifest.get("sample_count", 0)) != len(expected_ids):
        raise RuntimeError(f"{split} manifest样本数与配置不一致")
    return manifest


def benchmark_reading(config: C2RConfig = CFG) -> Dict[str, float]:
    """比较两种格式生成相同训练数组和有效掩码所需的时间。

    不能只比较 ``np.fromfile`` 和稀疏恢复：旧读取器还会检查/转换三个
    float32 体并建立掩码。这里把这些实际开销都纳入，结果才代表
    ``Dataset.__getitem__`` 的真实差异。
    """
    validate_packed_training_data(config)
    start = time.perf_counter()
    for sample_id in training_sample_ids(config):
        binary, pseudo_a, pseudo_b = load_packed_sample(
            packed_directory(config) / f"{sample_id}.npy", config.volume_shape
        )
        foreground = binary > 0.5
        _ = foreground & (pseudo_a > 0)
        _ = foreground & (pseudo_b > 0)
    packed_seconds = time.perf_counter() - start

    start = time.perf_counter()
    for sample_id in training_sample_ids(config):
        binary_raw = _read_dense_dat(
            config.data_root / "binary" / f"{sample_id}.dat", config.volume_shape
        )
        if not np.all(
            np.isclose(binary_raw, 0.0, atol=1e-6)
            | np.isclose(binary_raw, 1.0, atol=1e-6)
        ):
            raise ValueError(f"{sample_id} binary不是严格0-1数据")
        binary = (binary_raw > 0.5).astype(np.float32)
        labels = []
        for name in ("pseudo_a", "pseudo_b"):
            raw = _read_dense_dat(
                config.data_root / name / f"{sample_id}.dat", config.volume_shape
            )
            rounded = np.rint(raw)
            if np.max(np.abs(raw - rounded)) > 1e-4 or np.any(rounded < 0):
                raise ValueError(f"{sample_id}/{name}不是有效实例标签")
            labels.append(rounded.astype(np.int64))
        foreground = binary > 0.5
        _ = foreground & (labels[0] > 0)
        _ = foreground & (labels[1] > 0)
    dense_seconds = time.perf_counter() - start
    return {
        "packed_seconds": packed_seconds,
        "three_dat_full_pipeline_seconds": dense_seconds,
        "speedup": dense_seconds / max(packed_seconds, 1e-9),
        "seconds_saved_per_epoch": dense_seconds - packed_seconds,
    }


def run_self_test() -> None:
    shape = (8, 8, 8)
    binary = np.zeros(shape, dtype=np.float32)
    binary[1:7, 2:6, 3:5] = 1.0
    pseudo_a = np.zeros(shape, dtype=np.float32)
    pseudo_b = np.zeros(shape, dtype=np.float32)
    pseudo_a[1:4, 2:6, 3:5] = 1
    pseudo_a[4:7, 2:6, 3:5] = 2
    pseudo_b[1:4, 2:6, 3:5] = 11
    pseudo_b[4:7, 2:6, 3:5] = 14
    points = pack_dense_volumes(binary, pseudo_a, pseudo_b)
    restored = unpack_point_records(points, shape, validate=True)
    assert points.dtype == POINT_DTYPE and POINT_DTYPE.itemsize == 8
    assert points.size == int(binary.sum())
    assert np.array_equal(restored[0], binary)
    assert np.array_equal(restored[1], pseudo_a.astype(np.int64))
    assert np.array_equal(restored[2], pseudo_b.astype(np.int64))
    clean_points = pack_clean_volume(binary, pseudo_b)
    clean_restored = unpack_clean_point_records(clean_points, shape, validate=True)
    assert clean_points.dtype == CLEAN_POINT_DTYPE and CLEAN_POINT_DTYPE.itemsize == 6
    assert np.array_equal(clean_restored[0], binary)
    assert np.array_equal(clean_restored[1], pseudo_b.astype(np.int64))
    invalid = pseudo_a.copy()
    invalid[0, 0, 0] = 1
    try:
        pack_dense_volumes(binary, invalid, pseudo_b)
    except ValueError as error:
        assert "binary背景" in str(error)
    else:
        raise AssertionError("应拒绝binary背景中的非零伪标签")
    with tempfile.TemporaryDirectory(prefix="c2r_pack_test_") as temporary:
        path = Path(temporary) / "syn.npy"
        _write_points_atomic(path, points, overwrite=True)
        loaded = load_packed_sample(path, shape, validate=True)
        assert all(np.array_equal(left, right) for left, right in zip(restored, loaded))
    print("C2R packed data self-test passed.")
    print("train point record bytes:", POINT_DTYPE.itemsize)
    print("clean point record bytes:", CLEAN_POINT_DTYPE.itemsize)
    print("foreground records :", points.size)


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="构建C2R单文件稀疏数据")
    parser.add_argument(
        "command",
        choices=(
            "build", "build-eval", "build-all",
            "verify", "verify-eval", "verify-all",
            "benchmark", "self-test",
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.command == "self-test":
        run_self_test()
    elif args.command == "build":
        result = build_packed_training_data(CFG, overwrite=args.overwrite)
        print(json.dumps({
            "sample_count": result["sample_count"],
            "source_gib": result["source_bytes"] / 1024**3,
            "packed_gib": result["packed_bytes"] / 1024**3,
            "size_ratio": result["compression_ratio"],
        }, ensure_ascii=False, indent=2))
    elif args.command in ("build-eval", "build-all"):
        results = {}
        if args.command == "build-all":
            results["train"] = build_packed_training_data(
                CFG, overwrite=args.overwrite
            )
        for split in ("val", "test"):
            results[split] = build_packed_evaluation_data(
                split, CFG, overwrite=args.overwrite
            )
        print(json.dumps({
            split: {
                "sample_count": result["sample_count"],
                "source_gib": result["source_bytes"] / 1024**3,
                "packed_gib": result["packed_bytes"] / 1024**3,
                "size_ratio": result["compression_ratio"],
            }
            for split, result in results.items()
        }, ensure_ascii=False, indent=2))
    elif args.command == "verify":
        result = validate_packed_training_data(CFG)
        print(json.dumps({
            "sample_count": result["sample_count"],
            "packed_gib": result["packed_bytes"] / 1024**3,
            "size_ratio": result["compression_ratio"],
        }, ensure_ascii=False, indent=2))
    elif args.command in ("verify-eval", "verify-all"):
        results = {}
        if args.command == "verify-all":
            results["train"] = validate_packed_training_data(CFG)
        for split in ("val", "test"):
            results[split] = validate_packed_evaluation_data(split, CFG)
        print(json.dumps({
            split: {
                "sample_count": result["sample_count"],
                "packed_gib": result["packed_bytes"] / 1024**3,
                "size_ratio": result["compression_ratio"],
            }
            for split, result in results.items()
        }, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(benchmark_reading(CFG), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_cli()

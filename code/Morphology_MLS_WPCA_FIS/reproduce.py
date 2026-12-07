"""Paper-guided morphology -> linear MLS -> boundary WPCA -> MLS baseline.

No clean labels enter segmentation. See README.md for undisclosed assumptions.
"""
import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


@dataclass
class Parameters:
    slice_axis: int = 0
    dilation_width: int = 5
    connectivity: int = 3
    min_segment: int = 8
    mls_neighbors: int = 120
    support_spacing: float = 2.0
    surface_spacing: float = 1.0
    interpolation_radius: float = 3.0
    wpca_radius: float = 10.0
    merge_distance: float = 6.0
    merge_angle: float = 20.0
    compatible_fraction: float = 0.6
    min_merge_pairs: int = 8
    assignment_radius: float = 0.0  # 0: project all original foreground.


def skeletonize(image):
    """Zhang-Suen 2D thinning; use skimage's implementation when available."""
    try:
        from skimage.morphology import skeletonize as implementation
        return implementation(image, method="zhang")
    except ImportError:
        pass
    a = np.pad(image.astype(bool), 1)
    while True:
        removed = 0
        for step in (0, 1):
            p = [a[:-2, 1:-1], a[:-2, 2:], a[1:-1, 2:], a[2:, 2:],
                 a[2:, 1:-1], a[2:, :-2], a[1:-1, :-2], a[:-2, :-2]]
            neighbors = sum(x.astype(np.uint8) for x in p)
            transitions = sum((~p[k] & p[(k + 1) % 8]).astype(np.uint8)
                              for k in range(8))
            if step == 0:
                protected = (p[0] & p[2] & p[4]) | (p[2] & p[4] & p[6])
            else:
                protected = (p[0] & p[2] & p[6]) | (p[0] & p[4] & p[6])
            erase = (a[1:-1, 1:-1] & (neighbors >= 2) & (neighbors <= 6)
                     & (transitions == 1) & ~protected)
            removed += int(erase.sum())
            a[1:-1, 1:-1][erase] = False
        if removed == 0:
            return a[1:-1, 1:-1]


def split_volume(binary, cfg):
    slices = np.moveaxis(binary, cfg.slice_axis, 0)
    pivots = np.zeros_like(slices)
    for k, section in enumerate(slices):
        thin = skeletonize(section)
        count = ndi.convolve(thin.astype(np.uint8), np.ones((3, 3), np.uint8),
                             mode="constant") - thin
        pivots[k] = thin & (count > 3)
    pivots = np.moveaxis(pivots, 0, cfg.slice_axis)
    cut = ndi.binary_dilation(pivots, structure=np.ones((cfg.dilation_width,) * 3))
    labels, _ = ndi.label(binary & ~cut,
                         structure=ndi.generate_binary_structure(3, cfg.connectivity))
    sizes = np.bincount(labels.ravel())
    keep = np.flatnonzero(sizes >= cfg.min_segment)
    keep = keep[keep > 0]
    return labels, keep, {"pivot_voxels": int(pivots.sum()),
                          "removed_foreground": int((binary & cut).sum()),
                          "retained_segments": int(len(keep))}


def spatial_support(points, spacing):
    cells = np.floor(points / spacing).astype(np.int64)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    return np.column_stack([np.bincount(inverse, weights=points[:, k]) / counts
                            for k in range(3)])


def mls_surface(points, cfg):
    """Linear local graph z=a0+a1*x+a2*y in a segment PCA tangent frame.

    Occupied tangent cells define the footprint; only bounded nearby holes are
    interpolated. A single chart is an explicit limitation for folded surfaces.
    """
    center = points.mean(axis=0)
    eigenvalues, basis = np.linalg.eigh(np.cov(points - center, rowvar=False))
    if eigenvalues[1] <= 1e-8:
        return points.copy(), np.ones(len(points), dtype=bool)
    # Tangent axes are the largest two eigenvectors, normal is the smallest.
    frame = basis[:, [2, 1, 0]]
    local = (points - center) @ frame
    support = spatial_support(points, cfg.support_spacing)
    support_local = (support - center) @ frame
    low = np.floor(local[:, :2].min(axis=0) / cfg.surface_spacing).astype(int)
    cells = np.rint(local[:, :2] / cfg.surface_spacing).astype(int) - low
    footprint = np.zeros(tuple(cells.max(axis=0) + 1), bool)
    footprint[tuple(cells.T)] = True
    # Close only short in-plane gaps; do not extrapolate an entire convex hull.
    radius = max(1, int(np.ceil(cfg.interpolation_radius / cfg.surface_spacing)))
    dx, dy = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = dx * dx + dy * dy <= radius * radius
    padded = np.pad(footprint, radius)
    closed = ndi.binary_closing(padded, structure=disk)
    closed = closed[radius:-radius, radius:-radius]
    filled = ndi.binary_fill_holes(footprint | closed)
    grid = np.argwhere(filled)
    uv = (grid + low) * cfg.surface_spacing
    tree = cKDTree(support_local[:, :2])
    nearest, _ = tree.query(uv, k=1)
    valid = nearest <= cfg.interpolation_radius
    grid, uv = grid[valid], uv[valid]
    mask = np.zeros_like(footprint)
    mask[tuple(grid.T)] = True
    boundary = mask & ~ndi.binary_erosion(mask, structure=np.ones((3, 3)))
    edge = boundary[tuple(grid.T)]
    result = []
    count = min(cfg.mls_neighbors, len(support))
    for begin in range(0, len(uv), 1024):
        query = uv[begin:begin + 1024]
        distance, indices = tree.query(query, k=count, workers=-1)
        if count == 1:
            distance, indices = distance[:, None], indices[:, None]
        neighbor = support_local[indices]
        relative = neighbor[:, :, :2] - query[:, None, :]
        design = np.concatenate((np.ones((*relative.shape[:2], 1)), relative), axis=2)
        bandwidth = np.maximum(distance[:, -1], cfg.surface_spacing)
        weights = np.exp(-((distance / bandwidth[:, None]) ** 2))
        matrix = np.einsum("bki,bk,bkj->bij", design, weights, design)
        rhs = np.einsum("bki,bk,bk->bi", design, weights, neighbor[:, :, 2])
        # Numerical stabilization, not a quadratic polynomial basis.
        matrix += np.eye(3)[None] * 1e-8
        height = np.linalg.solve(matrix, rhs[..., None])[..., 0][:, 0]
        xyz = np.column_stack((query, height)) @ frame.T + center
        result.append(xyz)
    return np.concatenate(result), edge


def wpca_normals(surface, edge, radius):
    points = surface[edge]
    tree = cKDTree(surface)
    neighborhoods = tree.query_ball_point(points, radius, workers=-1)
    normals = np.zeros_like(points)
    valid = np.zeros(len(points), bool)
    for k, ids in enumerate(neighborhoods):
        if len(ids) < 3:
            continue
        near = surface[ids]
        weights = np.exp(-np.sum((near - points[k]) ** 2, axis=1) / radius ** 2)
        mean = np.average(near, axis=0, weights=weights)
        centered = near - mean
        covariance = (centered * weights[:, None]).T @ centered / weights.sum()
        values, vectors = np.linalg.eigh(covariance)
        if values[1] > 1e-8:
            normals[k], valid[k] = vectors[:, 0], True
    return points[valid], normals[valid]


def segment(binary, cfg):
    start = time.perf_counter()
    labels, ids, stats = split_volume(binary, cfg)
    stats["morphology_seconds"] = time.perf_counter() - start
    originals, surfaces, margins = {}, {}, {}
    locations = ndi.find_objects(labels)
    for label in ids:
        box = locations[label - 1]
        offset = np.array([s.start for s in box])
        points = np.argwhere(labels[box] == label).astype(float) + offset
        originals[int(label)] = points
        surface, edge = mls_surface(points, cfg)
        surfaces[int(label)] = surface
        margins[int(label)] = wpca_normals(surface, edge, cfg.wpca_radius)
    stats["first_mls_wpca_seconds"] = time.perf_counter() - start - stats["morphology_seconds"]
    parent = {int(i): int(i) for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    audit = []
    # All neighboring margin pairs, not only the single closest pair.
    ordered = sorted(originals)
    for index, a in enumerate(ordered):
        pa, na = margins[a]
        if not len(pa):
            continue
        tree = cKDTree(pa)
        for b in ordered[index + 1:]:
            if root(a) == root(b):
                continue
            pb, nb = margins[b]
            if not len(pb):
                continue
            lists = tree.query_ball_point(pb, cfg.merge_distance, workers=-1)
            bj = np.repeat(np.arange(len(pb)), [len(x) for x in lists])
            if not len(bj):
                continue
            ai = np.concatenate([np.asarray(x, dtype=int) for x in lists if x])
            cosine = np.abs(np.sum(na[ai] * nb[bj], axis=1))
            compatible = cosine >= np.cos(np.deg2rad(cfg.merge_angle))
            fraction = float(compatible.mean())
            # Require several distinct margin points, not duplicated votes.
            support = min(len(np.unique(ai[compatible])), len(np.unique(bj[compatible])))
            accept = fraction >= cfg.compatible_fraction and support >= cfg.min_merge_pairs
            audit.append({"a": a, "b": b, "margin_pairs": int(len(ai)),
                          "compatible_fraction": fraction, "distinct_support": support,
                          "accepted": bool(accept)})
            if accept:
                ra, rb = root(a), root(b)
                parent[max(ra, rb)] = min(ra, rb)
    stats["merge_seconds"] = time.perf_counter() - start - sum(
        stats[k] for k in ("morphology_seconds", "first_mls_wpca_seconds"))
    groups = {}
    for label in ordered:
        groups.setdefault(root(label), []).append(originals[label])
    final_points, final_labels = [], []
    for instance, key in enumerate(sorted(groups), 1):
        # Paper performs MLS again after merging; recompute rather than reuse.
        surface, _ = mls_surface(np.concatenate(groups[key]), cfg)
        final_points.append(surface)
        final_labels.append(np.full(len(surface), instance, dtype=np.int32))
    prediction = np.zeros(binary.shape, np.int32)
    if final_points:
        points, point_labels = np.concatenate(final_points), np.concatenate(final_labels)
        foreground = np.argwhere(binary)
        distance, nearest = cKDTree(points).query(foreground, workers=-1)
        assigned = point_labels[nearest].copy()
        if cfg.assignment_radius > 0:
            assigned[distance > cfg.assignment_radius] = 0
        prediction[tuple(foreground.T)] = assigned
        stats["projection_distance_p95"] = float(np.quantile(distance, .95))
        stats["projection_distance_max"] = float(distance.max())
    else:
        points, point_labels = np.empty((0, 3)), np.empty(0, np.int32)
    stats.update(final_instances=len(groups), foreground_voxels=int(binary.sum()),
                 unassigned_foreground=int((binary & (prediction == 0)).sum()),
                 total_seconds=time.perf_counter() - start)
    return prediction, points, point_labels, stats, audit


def read_volume(path, shape, binary=False):
    if path.stat().st_size != int(np.prod(shape)) * 4:
        raise ValueError(f"{path}: expected float32 volume of shape {shape}")
    data = np.fromfile(path, dtype=np.float32).reshape(shape)
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: non-finite values")
    if binary:
        if not np.isin(data, [0, 1]).all():
            raise ValueError(f"{path}: binary values must be 0/1")
        return data.astype(bool)
    if (data < 0).any() or not np.allclose(data, np.rint(data), atol=1e-4, rtol=0):
        raise ValueError(f"{path}: labels must be nonnegative integers")
    return data.astype(np.int32)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def self_test():
    thick = np.zeros((19, 19), bool)
    thick[3:16, 8:11] = True
    thin = skeletonize(thick)
    assert thin.sum() < thick.sum() and ndi.label(thin)[1] == 1
    cfg = Parameters(support_spacing=1, min_merge_pairs=3)
    x, y = np.meshgrid(np.arange(4, 20), np.arange(4, 20), indexing="ij")
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 8)))
    surface, edge = mls_surface(points, cfg)
    margin, normals = wpca_normals(surface, edge, cfg.wpca_radius)
    assert len(margin) and np.abs(normals[:, 2]).min() > .999
    assert np.abs(surface[:, 2] - 8).max() < 1e-5
    volume = np.zeros((24, 24, 24), bool)
    volume[4:20, 4:20, 8] = True
    prediction, _, _, stats, _ = segment(volume, cfg)
    assert (prediction[volume] > 0).all() and not prediction[~volume].any()
    assert stats["final_instances"] == 1
    fragments = np.zeros_like(volume)
    fragments[4:10, 4:20, 8] = True
    fragments[14:20, 4:20, 8] = True
    _, joined_points, _, joined, audit = segment(fragments, cfg)
    assert joined["retained_segments"] == 2 and joined["final_instances"] == 1
    assert any(item["accepted"] for item in audit)
    assert ((joined_points[:, 0] > 10) & (joined_points[:, 0] < 14)).any()
    parallel = np.zeros_like(volume)
    parallel[4:20, 4:20, 8] = True
    parallel[4:20, 4:20, 16] = True
    _, _, _, separated, _ = segment(parallel, cfg)
    assert separated["final_instances"] == 2
    empty, xyz, _, _, _ = segment(np.zeros_like(volume), cfg)
    assert not empty.any() and len(xyz) == 0
    print("Self-test passed: thinning, linear MLS, WPCA, foreground projection.")


def main():
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--data-root", type=Path, default=project / "data/dsr_fis")
    parser.add_argument("--output", type=Path, default=project / "net_result/Morphology_MLS_WPCA/test_default")
    parser.add_argument("--start", type=int, default=200)
    parser.add_argument("--end", type=int, default=219)
    parser.add_argument("--shape", type=int, nargs=3, default=(128, 128, 128))
    parser.add_argument("--skip-evaluation", action="store_true")
    for name, default in asdict(Parameters()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    cfg = Parameters(**{key: getattr(args, key) for key in asdict(Parameters())})
    if not (0 <= cfg.slice_axis <= 2 and cfg.connectivity in (1, 2, 3)
            and cfg.dilation_width >= 1 and cfg.dilation_width % 2 == 1
            and cfg.min_segment >= 3 and cfg.mls_neighbors >= 3
            and 0 < cfg.merge_angle < 90 and 0 <= cfg.compatible_fraction <= 1
            and cfg.min_merge_pairs >= 1 and cfg.assignment_radius >= 0
            and min(cfg.support_spacing, cfg.surface_spacing, cfg.interpolation_radius,
                    cfg.wpca_radius, cfg.merge_distance) > 0):
        parser.error("Invalid geometric parameters; widths must be odd and scales positive.")
    if args.end < args.start or min(args.shape) < 1:
        parser.error("Invalid sample range or shape")
    files = [f"syn_{index:04d}" for index in range(args.start, args.end + 1)]
    for sample in files:
        for folder in (["binary"] if args.skip_evaluation else ["binary", "clean"]):
            path = args.data_root / folder / (sample + ".dat")
            if not path.is_file():
                raise FileNotFoundError(path)
    # Refuse overwrite, including partially completed runs.
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output is not empty: {args.output}; choose another --output")
    args.output.mkdir(parents=True, exist_ok=True)
    for folder in ("predictions", "surfaces", "diagnostics"):
        (args.output / folder).mkdir()
    import importlib.util
    import scipy
    save_json(args.output / "parameters.json", {"geometry": asdict(cfg), "samples": files,
              "shape": args.shape, "data_root": str(args.data_root.resolve()),
              "runtime": {"python": sys.version, "numpy": np.__version__,
                          "scipy": scipy.__version__, "skeleton_backend":
                          "skimage-zhang" if importlib.util.find_spec("skimage") else "numpy-zhang-suen"},
              "evaluation": not args.skip_evaluation,
              "method": "paper-guided geometric-stage reimplementation, not official code"})
    if not args.skip_evaluation:
        sys.path.insert(0, str(project / "code/3D_single_net"))
        from dsr_metrics import InstanceMetricEvaluator, macro_average_metrics, METRIC_KEYS
        evaluator = InstanceMetricEvaluator()
    rows = []
    for sample in files:
        print(f"[{sample}] morphology -> MLS -> WPCA merging -> MLS", flush=True)
        binary = read_volume(args.data_root / "binary" / (sample + ".dat"), args.shape, True)
        prediction, points, labels, stats, audit = segment(binary, cfg)
        prediction.astype(np.float32).tofile(args.output / "predictions" / (sample + ".dat"))
        np.savez_compressed(args.output / "surfaces" / (sample + ".npz"),
                            points=points.astype(np.float32), labels=labels)
        row = {"sample_id": sample}
        if not args.skip_evaluation:
            clean = read_volume(args.data_root / "clean" / (sample + ".dat"), args.shape)
            mask = binary & (clean > 0)
            if not mask.any():
                raise ValueError(f"{sample}: no clean foreground for evaluation")
            metrics = evaluator.evaluate(prediction=prediction, ground_truth=clean,
                                         foreground_mask=mask)
            row.update({key: float(metrics[key]) for key in METRIC_KEYS})
        save_json(args.output / "diagnostics" / (sample + ".json"),
                  {"statistics": stats, "merge_audit": audit, "metrics": row})
        rows.append(row)
        print(f"[{sample}] instances={stats['final_instances']} time={stats['total_seconds']:.1f}s "
              + (f"ARI={row['ari']:.6f} mIoU={row['hungarian_miou']:.6f}" if 'ari' in row else ""),
              flush=True)
    if not args.skip_evaluation:
        with (args.output / "per_volume_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", *METRIC_KEYS])
            writer.writeheader()
            writer.writerows(rows)
        save_json(args.output / "metrics.json", macro_average_metrics(rows))
    save_json(args.output / "run_summary.json", {"completed": True, "samples": len(rows),
              "output": str(args.output.resolve()), "per_volume": rows})
    print(f"Completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()

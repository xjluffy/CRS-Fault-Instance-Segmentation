"""Dong et al. 2025 geometric-stage reimplementation: seeds/RANSAC/merge/MLS.

Clean labels are read only by the evaluation runner, never by geometry routines.
"""
import argparse
import csv
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/Morphology_MLS_WPCA_FIS"))
from reproduce import read_volume, save_json, spatial_support
from tune_and_visualize import visualize
sys.path.insert(0, str(ROOT / "code/3D_single_net"))
from dsr_metrics import InstanceMetricEvaluator, METRIC_KEYS, macro_average_metrics


@dataclass
class Config:
    seed_spacing: float = 6.0
    window_halfwidth: int = 4
    plane_distance: float = 0.8
    local_consistency: float = 0.5
    audit_neighbors: int = 12
    ransac_trials: int = 128
    early_stop_fraction: float = 0.6
    min_patch_points: int = 12
    adjacency_distance: float = 2.0
    merge_angle: float = 5.0
    max_projection_overlap: float = 0.1
    min_surface_points: int = 512
    mls_neighbors: int = 64
    support_spacing: float = 1.5
    surface_spacing: float = 1.0
    interpolation_radius: float = 3.0
    random_seed: int = 2025


def normal_of(points):
    if len(points) < 3:
        return None
    values, vectors = np.linalg.eigh(np.cov(points, rowvar=False))
    if values[1] < 1e-8:
        return None
    normal = vectors[:, 0]
    if normal[np.argmax(np.abs(normal))] < 0:
        normal = -normal
    return normal


def select_seeds(points, tree, spacing, rng):
    available = np.ones(len(points), bool)
    chosen = []
    # All input binary values tie; deterministic random order avoids axis bias.
    for index in rng.permutation(len(points)):
        if available[index]:
            chosen.append(int(index))
            available[tree.query_ball_point(points[index], spacing)] = False
    return np.asarray(chosen, dtype=np.int64)


def fit_patch(points, neighborhood_ids, seed_id, nearby, cfg, rng):
    if len(neighborhood_ids) < cfg.min_patch_points:
        return None
    seed = points[seed_id]
    relative = points[neighborhood_ids] - seed
    # Every hypothesis passes through the control seed and two random points.
    pair = rng.choice(neighborhood_ids, size=(cfg.ransac_trials, 2), replace=True)
    normals = np.cross(points[pair[:, 0]] - seed, points[pair[:, 1]] - seed)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-8
    pair, normals = pair[valid], normals[valid] / lengths[valid, None]
    if not len(normals):
        return None
    distances = np.abs(np.einsum("ni,ti->nt", relative, normals))
    inliers = distances <= cfg.plane_distance
    triplets = np.column_stack((np.full(len(pair), seed_id), pair))
    # Count neighbor occurrences, preserving the k1+k2+k3 denominator in Eq.5.
    audit_points = points[nearby[triplets]] - seed
    audit_distance = np.abs(np.einsum("taki,ti->tak", audit_points, normals))
    audit_fraction = (audit_distance <= cfg.plane_distance).mean(axis=(1, 2))
    eligible = audit_fraction > cfg.local_consistency
    counts = inliers.sum(axis=0)
    eligible &= counts >= cfg.min_patch_points
    if not eligible.any():
        return None
    stop = np.flatnonzero(eligible & (counts / len(relative) >= cfg.early_stop_fraction))
    # Paper stops on M or max N. Select the best eligible hypothesis up to stop.
    limit = int(stop[0] + 1) if len(stop) else len(normals)
    score = np.where(eligible[:limit], counts[:limit], -1)
    best = int(np.argmax(score))
    ids = neighborhood_ids[inliers[:, best]]
    # Refit normal by TLS, retaining the seed constraint; this is an explicit
    # numerical refinement assumption rather than the paper's published code.
    normal = normal_of(points[ids])
    if normal is None:
        return None
    ids = neighborhood_ids[np.abs(relative @ normal) <= cfg.plane_distance]
    if len(ids) < cfg.min_patch_points:
        return None
    return dict(ids=ids, normal=normal, center=seed, seed_id=int(seed_id))


def prepare(binary, cfg, number):
    began = time.perf_counter()
    points = np.argwhere(binary).astype(np.float64)
    if not len(points):
        return points, [], {"seeds": 0, "patches": 0, "prepare_seconds": 0.0}
    tree = cKDTree(points)
    rng = np.random.default_rng(cfg.random_seed + number)
    seeds = select_seeds(points, tree, cfg.seed_spacing, rng)
    k = min(cfg.audit_neighbors, len(points))
    _, nearby = tree.query(points, k=k, workers=-1)
    if k == 1:
        nearby = nearby[:, None]
    boxes = tree.query_ball_point(points[seeds], cfg.window_halfwidth, p=np.inf, workers=-1)
    patches = []
    for seed, ids in zip(seeds, boxes):
        patch = fit_patch(points, np.asarray(ids, dtype=int), seed, nearby, cfg, rng)
        if patch is not None:
            patches.append(patch)
    return points, patches, {"seeds": len(seeds), "patches": len(patches),
                            "prepare_seconds": time.perf_counter() - began}


def projection_axes(normal):
    # Paper: YOZ if |nx/ny|>1, otherwise XOZ. A horizontal plane needs XY:
    # both published projections become degenerate when nx=ny=0.
    if max(abs(normal[0]), abs(normal[1])) < 1e-6:
        axes = (0, 1)
    else:
        axes = (1, 2) if abs(normal[0]) > abs(normal[1]) else (0, 2)
    return axes


def projected_cells(points, normal):
    return set(map(tuple, np.rint(points[:, projection_axes(normal)]).astype(np.int32)))


def projection_overlap(a, b, normal):
    sa, sb = projected_cells(a, normal), projected_cells(b, normal)
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


def same_inclination(a, b):
    products = a[1:] * b[1:]
    # Products implement the ratio-sign rule without division by zero.
    return bool(np.all(products >= -1e-8) or np.all(products <= 1e-8))


def merge_patches(points, patches, cfg, distance_cache=None):
    if not patches:
        return [], {"merge_checks": 0, "accepted_merges": [], "groups": 0}
    centers = np.array([p["center"] for p in patches])
    graph = cKDTree(centers).query_ball_point(centers,
                  2 * np.sqrt(3) * cfg.window_halfwidth + cfg.adjacency_distance)
    graph = [set(neighbors) for neighbors in graph]
    trees = [cKDTree(points[p["ids"]]) for p in patches]
    distance_cache = {} if distance_cache is None else distance_cache
    patch_projections = {}
    assigned = np.zeros(len(patches), bool)
    groups, audit, discarded = [], [], 0
    rejected = {"angle": 0, "inclination": 0, "not_adjacent": 0, "overlap": 0}
    checks = 0
    for start in range(len(patches)):
        if assigned[start]:
            continue
        assigned[start] = True
        members = [start]
        ids = patches[start]["ids"]
        normal = patches[start]["normal"]
        group_projections = {}
        candidates = set(graph[start])
        while True:
            changed = False
            for other in sorted(candidates):
                if assigned[other]:
                    continue
                checks += 1
                patch = patches[other]
                angle = np.degrees(np.arccos(np.clip(abs(normal @ patch["normal"]), 0, 1)))
                if angle >= cfg.merge_angle:
                    rejected["angle"] += 1
                    continue
                if not same_inclination(normal, patch["normal"]):
                    rejected["inclination"] += 1
                    continue
                # Near patches must touch in actual 3D, not just projected space.
                distances = []
                for member in members:
                    if other not in graph[member]:
                        continue
                    key = tuple(sorted((member, other)))
                    if key not in distance_cache:
                        distance_cache[key] = float(trees[member].query(points[patch["ids"]], k=1)[0].min())
                    distances.append(distance_cache[key])
                nearest = min(distances)
                if nearest > cfg.adjacency_distance:
                    rejected["not_adjacent"] += 1
                    continue
                axes = projection_axes(normal)
                if axes not in group_projections:
                    group_projections[axes] = set(map(tuple, np.rint(points[ids][:, axes]).astype(np.int32)))
                key = (other, axes)
                if key not in patch_projections:
                    patch_projections[key] = set(map(tuple, np.rint(points[patch["ids"]][:, axes]).astype(np.int32)))
                sa, sb = group_projections[axes], patch_projections[key]
                overlap = len(sa & sb) / max(1, min(len(sa), len(sb)))
                if overlap >= cfg.max_projection_overlap:
                    rejected["overlap"] += 1
                    continue
                ids = np.union1d(ids, patch["ids"])
                group_projections.clear()
                members.append(other)
                assigned[other] = True
                updated = normal_of(points[ids])
                if updated is not None:
                    normal = updated
                candidates.update(graph[other])
                audit.append(dict(start_patch=start, added_patch=other, angle=float(angle),
                                  projection_overlap=float(overlap), distance=nearest))
                changed = True
                break  # Audit the updated analyzed surface on each next decision.
            if not changed:
                break
        if len(ids) >= cfg.min_surface_points:
            groups.append(ids)
        else:
            discarded += 1
    return groups, dict(merge_checks=checks, accepted_merges=audit, groups=len(groups),
                        rejection_counts=rejected, discarded_small_groups=discarded)


def quadratic_mls(points, cfg):
    center = points.mean(axis=0)
    values, basis = np.linalg.eigh(np.cov(points, rowvar=False))
    if values[1] < 1e-8:
        return points.copy()
    frame = basis[:, [2, 1, 0]]
    local = (points - center) @ frame
    support = (spatial_support(points, cfg.support_spacing) - center) @ frame
    low = np.floor(local[:, :2].min(axis=0) / cfg.surface_spacing).astype(int)
    cells = np.rint(local[:, :2] / cfg.surface_spacing).astype(int) - low
    mask = np.zeros(tuple(cells.max(axis=0) + 1), bool)
    mask[tuple(cells.T)] = True
    radius = max(1, int(np.ceil(cfg.interpolation_radius / cfg.surface_spacing)))
    x, y = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    closed = ndi.binary_closing(np.pad(mask, radius), structure=x*x + y*y <= radius*radius)
    footprint = ndi.binary_fill_holes(mask | closed[radius:-radius, radius:-radius])
    uv = (np.argwhere(footprint) + low) * cfg.surface_spacing
    tree = cKDTree(support[:, :2])
    uv = uv[tree.query(uv)[0] <= cfg.interpolation_radius]
    result = []
    k = min(cfg.mls_neighbors, len(support))
    for begin in range(0, len(uv), 512):
        query = uv[begin:begin + 512]
        distance, ids = tree.query(query, k=k, workers=-1)
        if k == 1:
            distance, ids = distance[:, None], ids[:, None]
        h = np.maximum(distance[:, -1] / 1.8, cfg.surface_spacing)
        relative = (support[ids, :2] - query[:, None]) / h[:, None, None]
        a, b = relative[..., 0], relative[..., 1]
        design = np.stack((np.ones_like(a), a, b, a*a, a*b, b*b), axis=-1)
        ratio = distance / h[:, None]
        weights = np.where(ratio < 1, .5*ratio**3 - ratio**2 + 2/3,
                           np.where(ratio < 2, (2-ratio)**3 / 6, 0))
        matrix = np.einsum("bki,bk,bkj->bij", design, weights, design)
        rhs = np.einsum("bki,bk,bk->bi", design, weights, support[ids, 2])
        matrix += np.eye(6)[None] * 1e-8
        heights = np.linalg.solve(matrix, rhs[..., None])[:, 0, 0]
        result.append(np.column_stack((query, heights)) @ frame.T + center)
    return np.concatenate(result)


def predict(binary, points, patches, cfg, distance_cache=None):
    begin = time.perf_counter()
    groups, audit = merge_patches(points, patches, cfg, distance_cache)
    merge_seconds = time.perf_counter() - begin
    surfaces, labels = [], []
    for number, ids in enumerate(groups, 1):
        surface = quadratic_mls(points[ids], cfg)
        surfaces.append(surface)
        labels.append(np.full(len(surface), number, np.int32))
    prediction = np.zeros(binary.shape, np.int32)
    diagnostics = dict(final_instances=len(groups), merge_seconds=merge_seconds)
    if surfaces:
        xyz, ids = np.concatenate(surfaces), np.concatenate(labels)
        distance, nearest = cKDTree(xyz).query(points, workers=-1)
        prediction[tuple(points.astype(int).T)] = ids[nearest]
        diagnostics.update(projection_distance_p95=float(np.quantile(distance, .95)),
                           projection_distance_max=float(distance.max()))
    else:
        xyz, ids = np.empty((0, 3)), np.empty(0, np.int32)
    diagnostics.update(foreground_points=int(binary.sum()),
                       unassigned_foreground=int((binary & (prediction == 0)).sum()),
                       predict_seconds=time.perf_counter() - begin)
    return prediction, xyz, ids, diagnostics, audit


def self_test():
    cfg = Config(window_halfwidth=3, min_surface_points=12)
    binary = np.zeros((24, 24, 24), bool)
    binary[3:21, 3:21, 10] = True
    points, patches, _ = prepare(binary, cfg, 0)
    assert len(patches) and all(abs(p["normal"][2]) > .999 for p in patches)
    seeds = np.array([p["center"] for p in patches])
    assert cKDTree(seeds).query(seeds, k=2)[0][:, 1].min() > cfg.seed_spacing
    prediction, xyz, _, _, _ = predict(binary, points, patches, cfg)
    assert (prediction[binary] > 0).all() and not prediction[~binary].any()
    assert abs(xyz[:, 2] - 10).max() < 1e-5
    assert projection_overlap(points[:20], points[:20], np.array([0, 0, 1])) == 1
    u, v = np.meshgrid(np.arange(-5, 6), np.arange(-5, 6))
    curved = np.column_stack((u.ravel(), v.ravel(), .03*(u*u+v*v).ravel()))
    fitted = quadratic_mls(curved, replace(cfg, support_spacing=.5))
    error = abs(fitted[:, 2] - .03*(fitted[:, 0]**2 + fitted[:, 1]**2))
    assert np.quantile(error, .95) < .02
    print("Self-test passed: seed spacing, seed-constrained RANSAC, quadratic MLS, projection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--retune", action="store_true", help="Four merge-only candidates targeting oversegmentation; Homogeneity >= 0.85")
    parser.add_argument("--visualize-only", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / "net_result/Seed_RANSAC_MLS" / (
            "retune_oversegmentation" if args.retune else "conservative_test_tuning_filtered")
    if args.self_test:
        self_test()
        return
    if args.visualize_only:
        chosen = json.loads((args.output / "best_selection.json").read_text(encoding="utf-8"))
        visualize(Path(chosen["run_directory"]), ROOT / "data/dsr_fis", args.output / "best_visualizations",
                  0, "Seeds + RANSAC + merging + quadratic MLS")
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output not empty; use a new --output: {args.output}")
    candidates = ((10., .2), (15., .3), (20., .3), (20., .5)) if args.retune else (
        (5., .1), (10., .1), (5., .2), (10., .2))
    configs = [replace(Config(), merge_angle=a, max_projection_overlap=o) for a, o in candidates]
    sample_ids = [f"syn_{n:04d}" for n in range(200, 220)]
    for folder in ("binary", "clean"):
        for sample in sample_ids:
            path = ROOT / "data/dsr_fis" / folder / f"{sample}.dat"
            if not path.is_file():
                raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=True)
    directories, rows = [], [[] for _ in configs]
    for cfg in configs:
        run = args.output / f"angle{cfg.merge_angle:g}_overlap{cfg.max_projection_overlap:g}"
        directories.append(run)
        for folder in ("predictions", "surfaces", "diagnostics"):
            (run / folder).mkdir(parents=True)
        save_json(run / "parameters.json", dict(geometry=asdict(cfg), samples=sample_ids,
                  input="binary only; no attribute scanning or nonmaximum suppression",
                  method="paper-guided geometric-stage reimplementation",
                  evaluation_status="TEST-SET CALIBRATION; NOT INDEPENDENT TEST"))
    evaluator = InstanceMetricEvaluator()
    for number, sample in zip(range(200, 220), sample_ids):
        binary = read_volume(ROOT / "data/dsr_fis/binary" / f"{sample}.dat", (128,) * 3, True)
        clean = read_volume(ROOT / "data/dsr_fis/clean" / f"{sample}.dat", (128,) * 3)
        mask = binary & (clean > 0)
        if not mask.any():
            raise ValueError(f"No evaluation foreground: {sample}")
        points, patches, prepared = prepare(binary, configs[0], number)
        distance_cache = {}
        print(f"[{sample}] seeds={prepared['seeds']} patches={prepared['patches']} prepare={prepared['prepare_seconds']:.1f}s", flush=True)
        for index, (cfg, run) in enumerate(zip(configs, directories)):
            prediction, xyz, ids, stats, audit = predict(binary, points, patches, cfg, distance_cache)
            prediction.astype(np.float32).tofile(run / "predictions" / f"{sample}.dat")
            np.savez_compressed(run / "surfaces" / f"{sample}.npz", points=xyz.astype(np.float32), labels=ids)
            metrics = evaluator.evaluate(prediction=prediction, ground_truth=clean, foreground_mask=mask)
            row = dict(sample_id=sample, **{k: float(metrics[k]) for k in METRIC_KEYS})
            rows[index].append(row)
            save_json(run / "diagnostics" / f"{sample}.json", dict(preparation=prepared, statistics=stats, merging=audit, metrics=row))
            print(f"  {run.name}: instances={stats['final_instances']} ARI={row['ari']:.5f} mIoU={row['hungarian_miou']:.5f} time={stats['predict_seconds']:.1f}s", flush=True)
    comparison = []
    for cfg, run, per_volume in zip(configs, directories, rows):
        metrics = macro_average_metrics(per_volume)
        save_json(run / "metrics.json", metrics)
        with (run / "per_volume_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", *METRIC_KEYS])
            writer.writeheader()
            writer.writerows(per_volume)
        save_json(run / "run_summary.json", dict(completed=True, samples=20, per_volume=per_volume))
        comparison.append(dict(candidate=run.name, merge_angle=cfg.merge_angle,
            max_projection_overlap=cfg.max_projection_overlap,
            score=(metrics['ari'] + metrics['hungarian_miou']) / 2,
            **{k: metrics[k] for k in METRIC_KEYS}, run_directory=str(run.resolve())))
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    eligible = [r for r in comparison if r['homogeneity'] >= .85] if args.retune else comparison
    if not eligible:
        raise RuntimeError("No candidate meets Homogeneity >= 0.85; see comparison.csv. No best selected.")
    chosen = max(eligible, key=lambda r: (r['score'], -r['merge_angle'], -r['max_projection_overlap']))
    chosen.update(number_of_candidates=4, evaluation_status="TEST-SET CALIBRATION; NOT INDEPENDENT TEST",
                  selection_rule="max macro (ARI+Hungarian mIoU)/2; ties prefer stricter settings",
                  homogeneity_floor=.85 if args.retune else None)
    save_json(args.output / "best_selection.json", chosen)
    print(f"[best] {chosen}", flush=True)
    visualize(Path(chosen['run_directory']), ROOT / "data/dsr_fis", args.output / "best_visualizations",
              0, "Seeds + RANSAC + merging + quadratic MLS")
    save_json(args.output / "run_summary.json", dict(completed=True, samples=20, candidates=4,
              best=chosen, visualization="best_visualizations/index.html"))
    print(f"Completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()

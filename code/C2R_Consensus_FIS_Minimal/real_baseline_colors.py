"""Load saved geometric baseline display colors on the original foreground.

RGB values in these PCD files are visualization classes, not recoverable
instance IDs. This module preserves their RGB values and does not infer new
instances or fill missing assignments by proximity.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


UNASSIGNED_RGB = (0.65, 0.65, 0.65)
CENTROID_ATOL = 1e-4


def _read_binary_xyz_rgb(path: Path):
    header = {}
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PCD DATA header is missing: {path}")
            try:
                parts = line.decode("ascii").strip().split()
            except UnicodeDecodeError as error:
                raise ValueError(f"PCD header is not ASCII: {path}") from error
            if not parts or parts[0].startswith("#"):
                continue
            header[parts[0]] = parts[1:]
            if parts[0] == "DATA":
                break

        expected = {
            "FIELDS": ["x", "y", "z", "rgb"],
            "SIZE": ["4", "4", "4", "4"],
            "TYPE": ["F", "F", "F", "F"],
            "COUNT": ["1", "1", "1", "1"],
            "DATA": ["binary"],
        }
        if any(header.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Expected binary float32 x y z rgb PCD: {path}")
        count = int(header["POINTS"][0])
        payload = stream.read()
    if count <= 0 or len(payload) != count * 16:
        raise ValueError(f"PCD payload size does not match POINTS: {path}")
    points = np.frombuffer(payload, dtype="<f4").reshape(count, 4)
    xyz = points[:, :3].astype(np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError(f"PCD contains non-finite coordinates: {path}")
    # PCD stores packed RGB bits in a float32 slot; numerical float conversion
    # would corrupt the saved colors. Alpha bits are not display color identity.
    packed_rgb = points[:, 3].copy().view("<u4") & np.uint32(0xFFFFFF)
    return xyz, packed_rgb, header


def _palette_from_packed_rgb(packed_rgb):
    colors, inverse = np.unique(packed_rgb, return_inverse=True)
    if len(colors) > np.iinfo(np.uint16).max:
        raise ValueError("More source display colors than uint16 can represent")
    palette = {0: UNASSIGNED_RGB}
    for index, value in enumerate(colors, 1):
        rgb = int(value)
        palette[index] = ((rgb >> 16 & 255) / 255.0,
                          (rgb >> 8 & 255) / 255.0,
                          (rgb & 255) / 255.0)
    return inverse.astype(np.uint16) + np.uint16(1), palette, colors


def load_baseline_colored(path, binary):
    """Return ``(display_codes, palette, metadata)`` for a saved baseline PCD.

    ``binary`` is the full original ZYX foreground volume in the PCD's XYZ
    coordinate frame. Positive display codes index preserved source RGB colors
    only. Zero denotes original foreground absent from the source assignment.

    Integer source points are mapped to their exact original grid positions.
    Non-integer representative points are accepted only when they reproduce
    every original 2-voxel group's centroid under ``floor((xyz + 1) / 2)``.
    """
    path = Path(path)
    binary = np.asarray(binary)
    if binary.ndim != 3 or not binary.size:
        raise ValueError("Original binary foreground must be a nonempty ZYX volume")
    foreground = binary > 0
    foreground_zyx = np.column_stack(np.nonzero(foreground))
    if not len(foreground_zyx):
        raise ValueError("Original binary volume contains no foreground")
    original_xyz = foreground_zyx[:, ::-1]
    xyz, packed_rgb, header = _read_binary_xyz_rgb(path)
    source_codes, palette, colors = _palette_from_packed_rgb(packed_rgb)
    display_codes = np.zeros(binary.shape, dtype=np.uint16)
    rounding_error = float(np.abs(xyz - np.rint(xyz)).max())
    centroid_error = None
    mapping_group_count = None

    if rounding_error <= 1e-6:
        source_xyz = np.rint(xyz).astype(np.int64)
        shape_xyz = np.asarray(binary.shape[::-1])
        inside = ((source_xyz >= 0) & (source_xyz < shape_xyz)).all(axis=1)
        if not inside.all():
            raise ValueError(f"Integer source coordinates leave the original volume: {path}")
        source_zyx = source_xyz[:, ::-1]
        source_flat = np.ravel_multi_index(source_zyx.T, binary.shape)
        if not foreground.ravel()[source_flat].all():
            raise ValueError(f"Integer source points are not original foreground: {path}")
        # Multiple rows at a grid point are harmless only if their colors agree.
        order = np.argsort(source_flat, kind="stable")
        ordered_flat = source_flat[order]
        ordered_codes = source_codes[order]
        duplicated = np.diff(ordered_flat) == 0
        if np.any(duplicated & (np.diff(ordered_codes.astype(np.int64)) != 0)):
            raise ValueError(f"Conflicting source colors occupy the same grid point: {path}")
        display_codes.ravel()[source_flat] = source_codes
        mapping_method = "exact_integer_coordinate_assignment"
        unique_source_points = int(len(np.unique(source_flat)))
    else:
        original_groups = (original_xyz + 1) // 2
        group_keys, original_inverse, counts = np.unique(
            original_groups, axis=0, return_inverse=True, return_counts=True)
        source_groups = np.floor((xyz + 1.0) / 2.0).astype(np.int64)
        source_keys, source_order = np.unique(source_groups, axis=0, return_index=True)
        if len(source_keys) != len(xyz):
            raise ValueError(f"Source representatives do not have unique 2-voxel groups: {path}")
        if not np.array_equal(source_keys, group_keys):
            raise ValueError(f"Source group keys differ from the complete original foreground: {path}")
        original_centroids = np.column_stack([
            np.bincount(original_inverse, weights=original_xyz[:, axis]) / counts
            for axis in range(3)
        ])
        ordered_source_xyz = xyz[source_order]
        centroid_error = float(np.abs(ordered_source_xyz - original_centroids).max())
        if not np.allclose(ordered_source_xyz, original_centroids,
                           atol=CENTROID_ATOL, rtol=0):
            raise ValueError(f"Source positions are not original group centroids: {path}")
        original_codes = source_codes[source_order][original_inverse]
        display_codes[tuple(foreground_zyx.T)] = original_codes
        mapping_method = "exact_2_voxel_group_centroid_color_backprojection"
        mapping_group_count = int(len(group_keys))
        unique_source_points = int(len(xyz))

    assigned = int(np.count_nonzero(display_codes[foreground]))
    metadata = {
        "source_pcd": str(path.resolve()),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_header": header,
        "source_point_count": int(len(xyz)),
        "source_unique_coordinate_count": unique_source_points,
        "source_coordinate_min_xyz": xyz.min(axis=0).tolist(),
        "source_coordinate_max_xyz": xyz.max(axis=0).tolist(),
        "source_max_grid_rounding_error": rounding_error,
        "source_display_color_count": int(len(colors)),
        "source_rgb_hex_by_display_code": {
            str(index): f"#{int(value):06X}" for index, value in enumerate(colors, 1)
        },
        "display_code_semantics": "Preserved source RGB color classes; not recovered instance IDs",
        "instance_count_recoverable_from_pcd": False,
        "mapping_method": mapping_method,
        "mapping_group_rule": "floor((xyz + 1) / 2)" if mapping_group_count is not None else None,
        "mapping_group_count": mapping_group_count,
        "maximum_centroid_coordinate_error": centroid_error,
        "centroid_absolute_tolerance": CENTROID_ATOL if mapping_group_count is not None else None,
        "original_foreground_voxels": int(len(foreground_zyx)),
        "assigned_original_foreground_voxels": assigned,
        "unassigned_original_foreground_voxels": int(len(foreground_zyx) - assigned),
        "unassigned_rgb": list(UNASSIGNED_RGB),
        "original_shape_zyx": list(binary.shape),
        "nearest_neighbor_assignment_used": False,
        "source_colors_preserved": True,
    }
    return display_codes, palette, metadata

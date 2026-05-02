from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def read_bbox(dataset_dir: Path) -> dict:
    bbox_path = dataset_dir / "bounding_box.json"
    if not bbox_path.exists():
        raise FileNotFoundError(f"Bounding box file not found: {bbox_path}")
    return json.loads(bbox_path.read_text(encoding="utf-8"))


def compute_mesh_aabb(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    obj_dir = dataset_dir / "textured_objs"
    if not obj_dir.exists():
        raise FileNotFoundError(f"Mesh directory not found: {obj_dir}")

    mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    vertex_count = 0

    for obj_path in sorted(obj_dir.glob("*.obj")):
        with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.startswith("v "):
                    continue
                _, x, y, z, *_ = line.split()
                vertex = np.array([float(x), float(y), float(z)], dtype=np.float64)
                mins = np.minimum(mins, vertex)
                maxs = np.maximum(maxs, vertex)
                vertex_count += 1

    if vertex_count == 0:
        raise RuntimeError(f"No vertices found under {obj_dir}")
    return mins, maxs, vertex_count


def bbox_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [lo[0], lo[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], hi[1], hi[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], lo[2]],
            [hi[0], hi[1], hi[2]],
        ],
        dtype=np.float64,
    )


def axis_order_to_indices(axis_order: str) -> tuple[int, int, int]:
    if len(axis_order) != 3 or sorted(axis_order) != ["x", "y", "z"]:
        raise ValueError(f"Invalid axis order: {axis_order}. Expected a permutation of xyz.")
    axis_to_index = {"x": 0, "y": 1, "z": 2}
    return tuple(axis_to_index[axis] for axis in axis_order)


def transform_bbox(
    bbox: dict,
    axis_order: str = "xyz",
    axis_signs: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array(bbox["min"], dtype=np.float64)
    hi = np.array(bbox["max"], dtype=np.float64)
    corners = bbox_corners(lo, hi)
    order = axis_order_to_indices(axis_order)
    signs = np.array(axis_signs, dtype=np.float64)
    transformed = corners[:, order] * signs[None, :]
    return transformed.min(axis=0), transformed.max(axis=0)


def bbox_fit_error(
    bbox: dict,
    mesh_min: np.ndarray,
    mesh_max: np.ndarray,
    axis_order: str,
    axis_signs: tuple[float, float, float],
) -> dict:
    bbox_min, bbox_max = transform_bbox(bbox, axis_order=axis_order, axis_signs=axis_signs)
    min_err = np.abs(bbox_min - mesh_min)
    max_err = np.abs(bbox_max - mesh_max)
    extent_err = np.abs((bbox_max - bbox_min) - (mesh_max - mesh_min))
    total_err = float(min_err.sum() + max_err.sum())
    return {
        "axis_order": axis_order,
        "axis_signs": axis_signs,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "min_err": min_err,
        "max_err": max_err,
        "extent_err": extent_err,
        "total_err": total_err,
    }


def format_vec(vec: np.ndarray) -> str:
    return "[" + ", ".join(f"{x:.6f}" for x in vec.tolist()) + "]"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose whether bounding_box.json is aligned with the mesh / URDF local frame."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Dataset instance directory, e.g. dataset/26525",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=6,
        help="How many candidate axis mappings to print.",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    bbox = read_bbox(dataset_dir)
    mesh_min, mesh_max, vertex_count = compute_mesh_aabb(dataset_dir)

    print(f"Dataset dir: {dataset_dir}")
    print(f"Mesh vertices scanned: {vertex_count}")
    print()
    print("Raw bounding_box.json")
    print(f"  min: {format_vec(np.array(bbox['min'], dtype=np.float64))}")
    print(f"  max: {format_vec(np.array(bbox['max'], dtype=np.float64))}")
    print(
        f"  extent: {format_vec(np.array(bbox['max'], dtype=np.float64) - np.array(bbox['min'], dtype=np.float64))}"
    )
    print()
    print("Mesh AABB from OBJ vertices")
    print(f"  min: {format_vec(mesh_min)}")
    print(f"  max: {format_vec(mesh_max)}")
    print(f"  extent: {format_vec(mesh_max - mesh_min)}")
    print()

    candidates = []
    for perm in itertools.permutations("xyz"):
        axis_order = "".join(perm)
        for axis_signs in itertools.product((-1.0, 1.0), repeat=3):
            candidates.append(
                bbox_fit_error(
                    bbox=bbox,
                    mesh_min=mesh_min,
                    mesh_max=mesh_max,
                    axis_order=axis_order,
                    axis_signs=axis_signs,
                )
            )

    candidates.sort(key=lambda item: item["total_err"])
    best = candidates[0]

    print("Best alignment candidate")
    print(f"  axis_order: {best['axis_order']}")
    print(f"  axis_signs: {best['axis_signs']}")
    print(f"  transformed bbox min: {format_vec(best['bbox_min'])}")
    print(f"  transformed bbox max: {format_vec(best['bbox_max'])}")
    print(f"  min error: {format_vec(best['min_err'])}")
    print(f"  max error: {format_vec(best['max_err'])}")
    print(f"  extent error: {format_vec(best['extent_err'])}")
    print(f"  total error: {best['total_err']:.6f}")
    print()

    print(f"Top {min(args.top_k, len(candidates))} candidates")
    for item in candidates[: args.top_k]:
        print(
            f"  order={item['axis_order']} signs={item['axis_signs']} total_err={item['total_err']:.6f} "
            f"extent_err={format_vec(item['extent_err'])}"
        )

    if best["total_err"] < 1e-6:
        print()
        print("Conclusion: bounding_box.json is already aligned with the mesh local coordinates.")
    else:
        print()
        print(
            "Conclusion: bounding_box.json does not match the mesh local frame directly. "
            "Try the best candidate above in the renderer via --bbox_axis_order and --bbox_axis_signs."
        )


if __name__ == "__main__":
    main()

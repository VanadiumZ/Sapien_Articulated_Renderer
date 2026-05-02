#!/usr/bin/env python3
"""Organize manually filtered renders into the training cache layout."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_RENDER_DIR = ROOT / "outputs" / "top5_render"
DEFAULT_DATASET_DIR = ROOT / "filtered_dataset"
DEFAULT_CACHE_DIR = ROOT / "data_cache" / "partnet_mobility"
LABEL_FILE = "manual_filter_labels.json"
ADJUST_FILE = "adjust_object_ids.json"
DELETE_FILE = "delete_object_ids.json"
MANIFEST_FILE = "manifest.json"


SOURCE_FILES = [
    "meta.json",
    "mobility_v2.json",
    "mobility.urdf",
    "result.json",
    "result_original.json",
    "semantics.txt",
    "bounding_box.json",
]


def read_json(path: Path, fallback):
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return fallback
    except json.JSONDecodeError:
        return fallback


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def base_object_id(render_key: str) -> str:
    match = re.match(r"^(\d+)", render_key)
    return match.group(1) if match else render_key


def safe_category(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned or "Unknown"


def ensure_inside(path: Path, parent: Path) -> Path:
    resolved = path.resolve()
    parent_resolved = parent.resolve()
    try:
        resolved.relative_to(parent_resolved)
    except ValueError as exc:
        raise RuntimeError(f"Refusing path outside {parent_resolved}: {resolved}") from exc
    return resolved


def decision_groups(labels: dict) -> dict[str, list[str]]:
    groups = {"keep": [], "delete": [], "adjust": []}
    for key, payload in labels.items():
        decision = payload.get("decision") if isinstance(payload, dict) else payload
        if decision in groups:
            groups[decision].append(key)
    for values in groups.values():
        values.sort()
    return groups


def joint_type_from_partnet(joint_name: str) -> str:
    joint = (joint_name or "").lower()
    if joint in {"hinge", "revolute", "continuous"}:
        return "revolute"
    if joint in {"slider", "prismatic"}:
        return "prismatic"
    if joint in {"fixed"}:
        return "fixed"
    return joint or "unknown"


def selected_joint(render_meta: dict, mobility: list[dict]) -> dict:
    joint_id = render_meta.get("joint_id")
    joint_name = render_meta.get("joint_name")

    for joint in mobility:
        if joint.get("id") == joint_id:
            return joint

    for joint in mobility:
        if joint.get("name") == joint_name:
            return joint

    return {}


def build_gt_joint(render_key: str, render_meta: dict, dataset_meta: dict, mobility: list[dict]) -> dict:
    joint = selected_joint(render_meta, mobility)
    joint_data = joint.get("jointData", {}) if isinstance(joint, dict) else {}
    axis = joint_data.get("axis", {}) if isinstance(joint_data, dict) else {}
    parts = joint.get("parts", []) if isinstance(joint, dict) else []
    moving_part_id = parts[0].get("id") if parts and isinstance(parts[0], dict) else None

    return {
        "object_id": base_object_id(render_key),
        "render_key": render_key,
        "category": dataset_meta.get("model_cat") or dataset_meta.get("category") or "Unknown",
        "joint_id": render_meta.get("joint_id"),
        "joint_name": render_meta.get("joint_name"),
        "joint_type": joint_type_from_partnet(joint.get("joint") if isinstance(joint, dict) else ""),
        "joint_axis": axis.get("direction"),
        "joint_pivot": axis.get("origin"),
        "joint_limit": joint_data.get("limit") if isinstance(joint_data, dict) else None,
        "moving_part_id": moving_part_id,
        "static_parent_id": joint.get("parent") if isinstance(joint, dict) else None,
        "render": {
            "init": render_meta.get("init"),
            "target": render_meta.get("target"),
            "simulation_steps": render_meta.get("simulation_steps"),
            "fps": render_meta.get("fps"),
            "camera_eye": render_meta.get("camera_eye"),
            "camera_target": render_meta.get("camera_target"),
            "object_xyz": render_meta.get("object_xyz"),
            "object_quat_wxyz": render_meta.get("object_quat_wxyz"),
        },
        "source_joint": joint,
    }


def copytree_replace(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def copy_source_dataset(dataset_object_dir: Path, sample_dir: Path) -> None:
    source_dir = sample_dir / "partnet_source"
    source_dir.mkdir(parents=True, exist_ok=True)
    for filename in SOURCE_FILES:
        src = dataset_object_dir / filename
        if src.exists():
            shutil.copy2(src, source_dir / filename)
    copytree_replace(dataset_object_dir / "textured_objs", source_dir / "textured_objs")
    copytree_replace(dataset_object_dir / "images", source_dir / "images")
    copytree_replace(dataset_object_dir / "parts_render", source_dir / "parts_render")


def write_cameras_npz(render_object_dir: Path, sample_dir: Path) -> None:
    intrinsics = render_object_dir / "view_0" / "intrinsics.npy"
    camera_pose = render_object_dir / "view_0" / "camera_pose.npy"
    try:
        import numpy as np

        arrays = {}
        if intrinsics.exists():
            arrays["camera_intrinsics"] = np.load(intrinsics)
        if camera_pose.exists():
            pose = np.load(camera_pose)
            arrays["camera_extrinsics"] = pose
        if arrays:
            np.savez(sample_dir / "cameras.npz", **arrays)
            return
    except Exception:
        pass

    camera_dir = sample_dir / "cameras"
    camera_dir.mkdir(parents=True, exist_ok=True)
    if intrinsics.exists():
        shutil.copy2(intrinsics, camera_dir / "intrinsics.npy")
    if camera_pose.exists():
        shutil.copy2(camera_pose, camera_dir / "camera_pose.npy")


def organize_keep_sample(render_key: str, render_dir: Path, dataset_dir: Path, cache_dir: Path) -> dict | None:
    object_id = base_object_id(render_key)
    render_object_dir = render_dir / render_key
    dataset_object_dir = dataset_dir / object_id
    video = render_object_dir / "view_0" / "video.mp4"
    if not video.exists() or not dataset_object_dir.exists():
        return None

    dataset_meta = read_json(dataset_object_dir / "meta.json", {})
    category = safe_category(dataset_meta.get("model_cat") or dataset_meta.get("category") or "Unknown")
    sample_dir = cache_dir / category / render_key
    sample_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(video, sample_dir / "frames.mp4")
    copytree_replace(render_object_dir / "view_0" / "rgb", sample_dir / "frames")

    render_meta = read_json(render_object_dir / "meta.json", {})
    mobility = read_json(dataset_object_dir / "mobility_v2.json", [])
    if not isinstance(mobility, list):
        mobility = []
    write_json(sample_dir / "gt_joint.json", build_gt_joint(render_key, render_meta, dataset_meta, mobility))
    write_cameras_npz(render_object_dir, sample_dir)

    if (render_object_dir / "qpos.npy").exists():
        shutil.copy2(render_object_dir / "qpos.npy", sample_dir / "joint_state.npy")
    if (render_object_dir / "actor_pose.pkl").exists():
        shutil.copy2(render_object_dir / "actor_pose.pkl", sample_dir / "actor_pose.pkl")
    if (render_object_dir / "meta.json").exists():
        shutil.copy2(render_object_dir / "meta.json", sample_dir / "render_meta.json")

    copy_source_dataset(dataset_object_dir, sample_dir)
    for optional_dir in ["omnipart", "wan", "motion"]:
        (sample_dir / optional_dir).mkdir(exist_ok=True)

    return {
        "render_key": render_key,
        "object_id": object_id,
        "category": category,
        "sample_dir": str(sample_dir.relative_to(ROOT)),
        "frames_mp4": str((sample_dir / "frames.mp4").relative_to(ROOT)),
        "gt_joint": str((sample_dir / "gt_joint.json").relative_to(ROOT)),
    }


def delete_render_dirs(delete_keys: list[str], render_dir: Path, dry_run: bool) -> list[str]:
    deleted: list[str] = []
    render_root = render_dir.resolve()

    def make_writable_and_retry(function, path, exc_info):
        target = ensure_inside(Path(path), render_root)
        os.chmod(target, stat.S_IWRITE)
        function(path)

    for key in delete_keys:
        target = ensure_inside(render_dir / key, render_root)
        if not target.exists():
            continue
        if not target.is_dir():
            raise RuntimeError(f"Refusing to delete non-directory target: {target}")
        if not dry_run:
            shutil.rmtree(target, onerror=make_writable_and_retry)
        deleted.append(key)
    return deleted


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply manual labels and build the training cache.")
    parser.add_argument("--render-dir", type=Path, default=DEFAULT_RENDER_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-delete", action="store_true")
    parser.add_argument(
        "--include-decisions",
        nargs="+",
        choices=["keep", "adjust"],
        default=["keep"],
        help="Label decisions to organize into the cache.",
    )
    args = parser.parse_args()

    render_dir = args.render_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
    cache_dir = args.cache_dir.resolve()
    labels_payload = read_json(render_dir / LABEL_FILE, {})
    labels = labels_payload.get("labels", labels_payload) if isinstance(labels_payload, dict) else {}
    groups = decision_groups(labels)

    adjust_records = [
        {
            "render_key": key,
            "object_id": base_object_id(key),
            "render_dir": str((render_dir / key).relative_to(ROOT)) if (render_dir / key).exists() else None,
            "updated_at": labels[key].get("updated_at") if isinstance(labels.get(key), dict) else None,
        }
        for key in groups["adjust"]
    ]

    if not args.dry_run:
        write_json(render_dir / ADJUST_FILE, {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "count": len(adjust_records),
            "items": adjust_records,
        })
        write_json(render_dir / DELETE_FILE, {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "count": len(groups["delete"]),
            "items": [
                {
                    "render_key": key,
                    "object_id": base_object_id(key),
                    "render_dir": str((render_dir / key).relative_to(ROOT)) if (render_dir / key).exists() else None,
                    "updated_at": labels[key].get("updated_at") if isinstance(labels.get(key), dict) else None,
                }
                for key in groups["delete"]
            ],
        })

    deleted = [] if args.skip_delete else delete_render_dirs(groups["delete"], render_dir, args.dry_run)

    selected_keys = []
    for decision in args.include_decisions:
        selected_keys.extend(groups[decision])
    selected_keys = sorted(set(selected_keys))

    samples = []
    missing = []
    for key in selected_keys:
        record = organize_keep_sample(key, render_dir, dataset_dir, cache_dir) if not args.dry_run else {"render_key": key}
        if record is None:
            missing.append(key)
        else:
            if isinstance(record, dict):
                record["decision"] = labels[key].get("decision") if isinstance(labels.get(key), dict) else None
            samples.append(record)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_render_dir": str(render_dir),
        "source_dataset_dir": str(dataset_dir),
        "cache_dir": str(cache_dir),
        "counts": dict(Counter(labels[key]["decision"] for key in labels if isinstance(labels[key], dict))),
        "deleted_render_dirs": deleted,
        "delete_file": str((render_dir / DELETE_FILE).relative_to(ROOT)),
        "adjust_file": str((render_dir / ADJUST_FILE).relative_to(ROOT)),
        "included_decisions": args.include_decisions,
        "samples": samples,
        "missing_keep_samples": missing,
    }
    if not args.dry_run:
        write_json(cache_dir / MANIFEST_FILE, manifest)

    print(json.dumps({
        "dry_run": args.dry_run,
        "delete_count": len(deleted),
        "adjust_count": len(adjust_records),
        "keep_samples": len(samples),
        "missing_keep_samples": missing,
        "cache_dir": str(cache_dir),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

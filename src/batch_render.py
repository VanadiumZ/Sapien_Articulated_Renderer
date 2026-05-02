from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from render_basic_object_motion import compute_camera_params, render_video


def load_selected_objects(selection_file: str) -> tuple[dict[str, str], str | None]:
    selection_path = Path(selection_file)
    if not selection_path.exists():
        return {}, None

    with open(selection_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    selected_map: dict[str, str] = {}
    for category, object_ids in payload.get("selected_ids", {}).items():
        for object_id in object_ids:
            selected_map[str(object_id)] = category

    dataset_root = payload.get("dataset_root")
    if dataset_root:
        dataset_root = str((selection_path.parent / dataset_root).resolve())
    return selected_map, dataset_root


def parse_semantics(semantics_path: str) -> list[tuple[str, str, str]]:
    """Parse semantics.txt → [(link_name, joint_type, part_name), ...]"""
    entries = []
    with open(semantics_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                entries.append((parts[0], parts[1], parts[2]))
    return entries


def parse_urdf_active_joints(urdf_path: str) -> list[dict]:
    """Parse URDF XML to get ordered active (non-fixed) joints with child link info."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    joints = []
    for joint_elem in root.findall("joint"):
        jtype = joint_elem.get("type")
        if jtype in ("revolute", "prismatic", "continuous"):
            joints.append({
                "name": joint_elem.get("name"),
                "type": jtype,
                "child_link": joint_elem.find("child").get("link"),
            })
    return joints


def find_missing_meshes(urdf_path: str) -> list[str]:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = Path(urdf_path).parent
    missing: list[str] = []

    for mesh_elem in root.findall(".//mesh"):
        filename = mesh_elem.get("filename")
        if not filename:
            continue
        mesh_path = urdf_dir / filename
        if not mesh_path.exists():
            missing.append(filename)

    return sorted(set(missing))


def joint_has_finite_limits(urdf_path: str, joint_name: str) -> bool:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    for joint_elem in root.findall("joint"):
        if joint_elem.get("name") != joint_name:
            continue

        if joint_elem.get("type") == "continuous":
            return False

        limit_elem = joint_elem.find("limit")
        if limit_elem is None:
            return False

        lower = limit_elem.get("lower")
        upper = limit_elem.get("upper")
        if lower is None or upper is None:
            return False

        try:
            low_f = float(lower)
            high_f = float(upper)
        except ValueError:
            return False
        return np.isfinite(low_f) and np.isfinite(high_f)

    return False


def is_continuous_joint(active_joints: list[dict], joint_index: int) -> bool:
    if joint_index < 0 or joint_index >= len(active_joints):
        return False
    return active_joints[joint_index]["type"] == "continuous"


def find_joint_index_for_link(
    active_joints: list[dict], link_name: str
) -> int | None:
    for i, j in enumerate(active_joints):
        if j["child_link"] == link_name:
            return i
    return None


def is_render_output_complete(output_dir: str, num_frames: int) -> bool:
    output_path = Path(output_dir)
    metadata_path = output_path / "meta.json"
    video_path = output_path / "view_0" / "video.mp4"
    frame_dir = output_path / "view_0" / "rgb"

    if not metadata_path.exists() or not video_path.exists() or not frame_dir.exists():
        return False

    frame_count = len(list(frame_dir.glob("*.jpg")))
    return frame_count >= num_frames


def batch_render(
    dataset_dir: str,
    output_dir: str,
    selection_file: str,
    num_frames: int,
    fps: int,
    width: int,
    height: int,
    fovy_deg: float,
    near: float,
    far: float,
    object_xyz: np.ndarray,
    object_quat_wxyz: np.ndarray,
    fallback_camera_eye: np.ndarray,
    fallback_camera_target: np.ndarray,
) -> None:
    selected_objects, json_dataset_root = load_selected_objects(selection_file)
    dataset = Path(json_dataset_root if json_dataset_root else dataset_dir)
    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    skipped: list[dict] = []
    multi_joint: list[dict] = []
    rendered: list[dict] = []

    obj_dirs = sorted((d for d in dataset.iterdir() if d.is_dir()), key=lambda d: d.name)
    if selected_objects:
        obj_dirs = [d for d in obj_dirs if d.name in selected_objects]
    total = len(obj_dirs)
    obj_iter = enumerate(obj_dirs, 1)
    progress = None
    if tqdm is not None:
        progress = tqdm(obj_iter, total=total, desc="Batch render", unit="obj")
        obj_iter = progress

    for idx, obj_dir in obj_iter:
        object_id = obj_dir.name
        object_category = selected_objects.get(object_id)
        semantics_path = obj_dir / "semantics.txt"
        urdf_path = obj_dir / "mobility.urdf"
        prefix = f"[{idx}/{total}] {object_id}"

        if progress is not None:
            progress.set_postfix_str(object_id)
        try:
            if not semantics_path.exists() or not urdf_path.exists():
                print(f"{prefix}  SKIP (missing semantics.txt or mobility.urdf)")
                if progress is not None:
                    progress.set_postfix_str(f"{object_id} skip:missing_files")
                skipped.append({"id": object_id, "reason": "missing_files"})
                continue

            missing_meshes = find_missing_meshes(str(urdf_path))
            if missing_meshes:
                print(f"{prefix}  SKIP (missing mesh files: {missing_meshes[0]})")
                if progress is not None:
                    progress.set_postfix_str(f"{object_id} skip:missing_mesh")
                skipped.append({
                    "id": object_id,
                    "reason": "missing_mesh_files",
                    "missing_meshes": missing_meshes,
                })
                continue

            entries = parse_semantics(str(semantics_path))
            filtered = [
                (name, jtype, pname)
                for name, jtype, pname in entries
                if pname != "button"
            ]

            if len(filtered) < 2:
                print(f"{prefix}  SKIP (non-button links={len(filtered)} < 2)")
                if progress is not None:
                    progress.set_postfix_str(f"{object_id} skip:too_few_links")
                skipped.append({
                    "id": object_id,
                    "reason": "too_few_links",
                    "non_button_count": len(filtered),
                })
                continue

            movable = [
                (name, jtype, pname)
                for name, jtype, pname in filtered
                if jtype in ("slider", "hinge")
            ]

            if len(movable) == 0:
                print(f"{prefix}  SKIP (no movable joint after filtering)")
                if progress is not None:
                    progress.set_postfix_str(f"{object_id} skip:no_movable")
                skipped.append({"id": object_id, "reason": "no_movable_joint"})
                continue

            active_joints = parse_urdf_active_joints(str(urdf_path))

            cam = compute_camera_params(str(urdf_path), category_name=object_category)
            if cam is not None:
                camera_eye, camera_target = cam
            else:
                camera_eye, camera_target = fallback_camera_eye, fallback_camera_target

            if len(filtered) == 2:
                link_name, _, pname = movable[0]
                joint_idx = find_joint_index_for_link(active_joints, link_name)
                if joint_idx is None:
                    print(f"{prefix}  SKIP (link {link_name} has no matching active joint)")
                    if progress is not None:
                        progress.set_postfix_str(f"{object_id} skip:joint_not_found")
                    skipped.append({
                        "id": object_id,
                        "reason": "joint_not_found",
                        "link": link_name,
                    })
                    continue

                out_dir = str(output_base / object_id)
                joint_name = active_joints[joint_idx]["name"]
                if is_continuous_joint(active_joints, joint_idx):
                    print(f"{prefix}  SKIP (joint {joint_name} is continuous)")
                    if progress is not None:
                        progress.set_postfix_str(f"{object_id} skip:continuous")
                    skipped.append({
                        "id": object_id,
                        "reason": "continuous_joint",
                        "joint_name": joint_name,
                    })
                    continue
                if is_render_output_complete(out_dir, num_frames):
                    print(f"{prefix}  SKIP (already rendered: {joint_name})")
                    if progress is not None:
                        progress.set_postfix_str(f"{object_id} skip:already_rendered")
                    skipped.append({
                        "id": object_id,
                        "reason": "already_rendered",
                        "joint_name": joint_name,
                    })
                    continue
                if not joint_has_finite_limits(str(urdf_path), joint_name):
                    print(f"{prefix}  SKIP (joint {joint_name} has no finite lower/upper limits)")
                    if progress is not None:
                        progress.set_postfix_str(f"{object_id} skip:invalid_limits")
                    skipped.append({
                        "id": object_id,
                        "reason": "non_finite_joint_limits",
                        "joint_name": joint_name,
                    })
                    continue
                print(f"{prefix}  RENDER joint={joint_name} ({pname})")
                if progress is not None:
                    progress.set_postfix_str(f"{object_id} render:{joint_name}")
                try:
                    render_video(
                        urdf_path=str(urdf_path),
                        output_dir=out_dir,
                        fps=fps,
                        num_frames=num_frames,
                        width=width,
                        height=height,
                        fovy_deg=fovy_deg,
                        near=near,
                        far=far,
                        camera_eye=camera_eye,
                        camera_target=camera_target,
                        object_xyz=object_xyz,
                        object_quat_wxyz=object_quat_wxyz,
                        joint_index=joint_idx,
                        category_name=object_category,
                    )
                    rendered.append({
                        "id": object_id,
                        "category": object_category,
                        "joint_name": joint_name,
                        "part_name": pname,
                    })
                    if progress is not None:
                        progress.set_postfix_str(f"{object_id} done:{joint_name}")
                except Exception as e:
                    print(f"{prefix}  ERROR {e}")
                    if progress is not None:
                        progress.set_postfix_str(f"{object_id} error:{joint_name}")
                    skipped.append({
                        "id": object_id,
                        "reason": "render_error",
                        "joint_name": joint_name,
                        "error": str(e),
                    })
            else:
                joint_names_rendered = []
                multi_joint.append({
                    "id": object_id,
                    "movable_count": len(movable),
                    "joints": [],
                })

                for link_name, _, pname in movable:
                    joint_idx = find_joint_index_for_link(active_joints, link_name)
                    if joint_idx is None:
                        print(f"{prefix}  WARN link {link_name} has no matching active joint, skipping")
                        continue

                    joint_name = active_joints[joint_idx]["name"]
                    if is_continuous_joint(active_joints, joint_idx):
                        print(f"{prefix}  WARN joint {joint_name} is continuous, skipping")
                        continue
                    if not joint_has_finite_limits(str(urdf_path), joint_name):
                        print(f"{prefix}  WARN joint {joint_name} has no finite lower/upper limits, skipping")
                        continue
                    video_label = f"{object_id}_{joint_name}"
                    out_dir = str(output_base / video_label)
                    if is_render_output_complete(out_dir, num_frames):
                        print(f"{prefix}  SKIP (already rendered: {joint_name})")
                        if progress is not None:
                            progress.set_postfix_str(f"{object_id} skip:already_rendered")
                        continue
                    print(f"{prefix}  RENDER joint={joint_name} ({pname}) -> {video_label}")
                    if progress is not None:
                        progress.set_postfix_str(f"{object_id} render:{joint_name}")
                    try:
                        render_video(
                            urdf_path=str(urdf_path),
                            output_dir=out_dir,
                            fps=fps,
                            num_frames=num_frames,
                            width=width,
                            height=height,
                            fovy_deg=fovy_deg,
                            near=near,
                            far=far,
                            camera_eye=camera_eye,
                            camera_target=camera_target,
                            object_xyz=object_xyz,
                            object_quat_wxyz=object_quat_wxyz,
                            joint_index=joint_idx,
                            category_name=object_category,
                        )
                        joint_names_rendered.append(joint_name)
                        if progress is not None:
                            progress.set_postfix_str(f"{object_id} done:{joint_name}")
                    except Exception as e:
                        print(f"{prefix}  ERROR {joint_name}: {e}")
                        if progress is not None:
                            progress.set_postfix_str(f"{object_id} error:{joint_name}")
                        skipped.append({
                            "id": object_id,
                            "reason": "render_error",
                            "joint_name": joint_name,
                            "error": str(e),
                        })

                multi_joint[-1]["joints"] = joint_names_rendered
        except Exception as e:
            print(f"{prefix}  SKIP (unexpected error: {e})")
            if progress is not None:
                progress.set_postfix_str(f"{object_id} skip:unexpected")
            skipped.append({
                "id": object_id,
                "reason": "unexpected_error",
                "error": str(e),
            })
            continue

    if progress is not None:
        progress.close()

    report = {
        "skipped": skipped,
        "multi_joint": multi_joint,
        "rendered_single": rendered,
        "summary": {
            "total_objects": total,
            "skipped_count": len(skipped),
            "single_joint_count": len(rendered),
            "multi_joint_count": len(multi_joint),
        },
    }
    report_path = output_base / "batch_report.json"
    skipped_path = output_base / "skipped.json"
    multi_joint_path = output_base / "multi_joint.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    skipped_path.write_text(json.dumps(skipped, indent=2, ensure_ascii=False), encoding="utf-8")
    multi_joint_path.write_text(json.dumps(multi_joint, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== BATCH SUMMARY =====")
    print(f"Total objects scanned: {total}")
    print(f"Skipped:              {len(skipped)}")
    print(f"Single-joint rendered: {len(rendered)}")
    print(f"Multi-joint rendered:  {len(multi_joint)}")
    print(f"Report saved to: {report_path}")
    print(f"Skipped list saved to: {skipped_path}")
    print(f"Multi-joint list saved to: {multi_joint_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch render articulated objects with joint filtering via semantics.txt."
    )
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Root directory containing object subdirectories.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Root directory for rendered outputs.")
    parser.add_argument("--selection_file", type=str, default="selected_object_ids.json",
                        help="JSON file listing the selected object ids to render.")
    parser.add_argument("--num_frames", type=int, default=101)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fovy_deg", type=float, default=35.0)
    parser.add_argument("--near", type=float, default=0.1)
    parser.add_argument("--far", type=float, default=100.0)
    parser.add_argument("--fallback_camera_eye", type=float, nargs=3, default=[2.0, -2.0, 1.5],
                        help="Camera eye used when bounding_box.json is missing.")
    parser.add_argument("--fallback_camera_target", type=float, nargs=3, default=[0.0, 0.0, 0.7],
                        help="Camera target used when bounding_box.json is missing.")
    parser.add_argument("--object_xyz", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--object_quat_wxyz", type=float, nargs=4, default=[1.0, 0.0, 0.0, 0.0])
    args = parser.parse_args()

    batch_render(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        selection_file=args.selection_file,
        num_frames=args.num_frames,
        fps=args.fps,
        width=args.width,
        height=args.height,
        fovy_deg=args.fovy_deg,
        near=args.near,
        far=args.far,
        object_xyz=np.asarray(args.object_xyz, dtype=np.float32),
        object_quat_wxyz=np.asarray(args.object_quat_wxyz, dtype=np.float32),
        fallback_camera_eye=np.asarray(args.fallback_camera_eye, dtype=np.float32),
        fallback_camera_target=np.asarray(args.fallback_camera_target, dtype=np.float32),
    )


if __name__ == "__main__":
    main()

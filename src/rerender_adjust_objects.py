#!/usr/bin/env python3
"""Re-render only the samples marked as adjust."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from render_basic_object_motion import compute_camera_params, render_video


ROOT = Path(__file__).resolve().parent
DEFAULT_RENDER_DIR = ROOT / "outputs" / "top5_render"
DEFAULT_ADJUST_FILE = DEFAULT_RENDER_DIR / "adjust_object_ids.json"
DEFAULT_DATASET_DIR = ROOT / "filtered_dataset"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "top5_adjust_rerender"


def read_json(path: Path, fallback):
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return fallback
    except json.JSONDecodeError:
        return fallback


def category_for_object(dataset_dir: Path, object_id: str) -> str | None:
    meta = read_json(dataset_dir / object_id / "meta.json", {})
    return meta.get("model_cat") or meta.get("category") or meta.get("cat")


def vector_from_meta(meta: dict, name: str, fallback: list[float]) -> np.ndarray:
    value = meta.get(name, fallback)
    return np.asarray(value, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-render render folders labeled adjust.")
    parser.add_argument("--adjust-file", type=Path, default=DEFAULT_ADJUST_FILE)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--old-render-dir", type=Path, default=DEFAULT_RENDER_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-frames", "--num_frames", dest="num_frames", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fovy-deg", "--fovy_deg", dest="fovy_deg", type=float, default=35.0)
    parser.add_argument("--near", type=float, default=0.1)
    parser.add_argument("--far", type=float, default=100.0)
    parser.add_argument(
        "--fallback-camera-eye",
        "--fallback_camera_eye",
        dest="fallback_camera_eye",
        type=float,
        nargs=3,
        default=[2.0, -2.0, 1.5],
    )
    parser.add_argument(
        "--fallback-camera-target",
        "--fallback_camera_target",
        dest="fallback_camera_target",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.7],
    )
    parser.add_argument(
        "--object-xyz",
        "--object_xyz",
        dest="object_xyz",
        type=float,
        nargs=3,
        default=None,
    )
    parser.add_argument(
        "--object-quat-wxyz",
        "--object_quat_wxyz",
        dest="object_quat_wxyz",
        type=float,
        nargs=4,
        default=None,
    )
    parser.add_argument(
        "--auto-camera",
        action="store_true",
        help="Recompute camera from bounding_box.json instead of reusing old render meta camera.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output sample directories.",
    )
    args = parser.parse_args()

    adjust_payload = read_json(args.adjust_file, {})
    items = adjust_payload.get("items", [])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rendered = []
    skipped = []
    for idx, item in enumerate(items, 1):
        render_key = item["render_key"]
        object_id = item["object_id"]
        urdf_path = args.dataset_dir / object_id / "mobility.urdf"
        old_meta_path = args.old_render_dir / render_key / "meta.json"
        old_meta = read_json(old_meta_path, {})

        if not urdf_path.exists():
            skipped.append({"render_key": render_key, "reason": "missing_urdf"})
            continue
        if "joint_id" not in old_meta:
            skipped.append({"render_key": render_key, "reason": "missing_old_meta_joint_id"})
            continue

        output_sample_dir = args.output_dir / render_key
        if output_sample_dir.exists():
            if args.overwrite:
                shutil.rmtree(output_sample_dir)
            else:
                skipped.append({"render_key": render_key, "reason": "already_exists"})
                continue

        category = category_for_object(args.dataset_dir, object_id)
        if args.auto_camera:
            camera = compute_camera_params(str(urdf_path), category_name=category)
            if camera is None:
                camera_eye = np.asarray(args.fallback_camera_eye, dtype=np.float32)
                camera_target = np.asarray(args.fallback_camera_target, dtype=np.float32)
            else:
                camera_eye, camera_target = camera
        else:
            camera_eye = vector_from_meta(old_meta, "camera_eye", [2.0, -2.0, 1.5])
            camera_target = vector_from_meta(old_meta, "camera_target", [0.0, 0.0, 0.7])

        num_frames = args.num_frames or int(old_meta.get("simulation_steps", 81))
        fps = args.fps or int(old_meta.get("fps", 30))
        print(f"[{idx}/{len(items)}] render {render_key} joint_id={old_meta['joint_id']} -> {output_sample_dir}")
        render_video(
            urdf_path=str(urdf_path),
            output_dir=str(output_sample_dir),
            fps=fps,
            num_frames=num_frames,
            width=args.width,
            height=args.height,
            fovy_deg=args.fovy_deg,
            near=args.near,
            far=args.far,
            camera_eye=camera_eye,
            camera_target=camera_target,
            object_xyz=(
                np.asarray(args.object_xyz, dtype=np.float32)
                if args.object_xyz is not None
                else vector_from_meta(old_meta, "object_xyz", [0.0, 0.0, 0.0])
            ),
            object_quat_wxyz=(
                np.asarray(args.object_quat_wxyz, dtype=np.float32)
                if args.object_quat_wxyz is not None
                else vector_from_meta(old_meta, "object_quat_wxyz", [1.0, 0.0, 0.0, 0.0])
            ),
            joint_index=int(old_meta["joint_id"]),
            category_name=category,
        )
        rendered.append(render_key)

    report = {
        "adjust_file": str(args.adjust_file),
        "dataset_dir": str(args.dataset_dir),
        "output_dir": str(args.output_dir),
        "rendered_count": len(rendered),
        "skipped_count": len(skipped),
        "rendered": rendered,
        "skipped": skipped,
    }
    with (args.output_dir / "rerender_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(json.dumps({
        "rendered_count": len(rendered),
        "skipped_count": len(skipped),
        "report": str(args.output_dir / "rerender_report.json"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

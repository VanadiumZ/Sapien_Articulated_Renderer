from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
import sapien.core as sapien

try:
    import moviepy.video.io.ImageSequenceClip as moviepy_image_sequence
except ImportError:
    moviepy_image_sequence = None

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None

Z_SCALE_CATEGORIES = {"Scissors", "USB", "Pliers", "Knife","Eyeglasses"}


def rotation_matrix_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    m = np.asarray(rotation, dtype=np.float64)
    trace = np.trace(m)

    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    quat = np.array([w, x, y, z], dtype=np.float64)
    return quat / np.linalg.norm(quat)


def create_box(
    scene: sapien.Scene,
    pose: sapien.Pose,
    half_size: np.ndarray,
    render_material: sapien.RenderMaterial,
    name: str = "",
) -> sapien.Actor:
    half_size = np.asarray(half_size, dtype=np.float64)
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=half_size)
    builder.add_box_visual(half_size=half_size, material=render_material)
    box = builder.build_static(name=name)
    box.set_pose(pose)
    return box


def build_scene(
    width: int,
    height: int,
    fovy_deg: float,
    near: float,
    far: float,
) -> tuple[sapien.Scene, sapien.CameraEntity]:
    try:
        scene = sapien.Scene()
        renderer = getattr(sapien, "render", None)
    except AttributeError:
        engine = sapien.Engine()
        renderer = sapien.SapienRenderer(offscreen_only=True)
        engine.set_renderer(renderer)
        scene = engine.create_scene()

    scene.set_timestep(1 / 100.0)
    scene.set_ambient_light([0.65, 0.65, 0.65])
    scene.add_directional_light([0, 1, -1], [0.25, 0.25, 0.25], shadow=False)
    scene.add_point_light([1.5, 2.0, 2.2], [0.35, 0.35, 0.35], shadow=False)
    scene.add_point_light([1.5, -2.0, 2.2], [0.35, 0.35, 0.35], shadow=False)
    scene.add_point_light([-1.5, 0.0, 1.8], [0.30, 0.30, 0.30], shadow=False)
    scene.add_point_light([0.0, 0.0, 3.0], [0.20, 0.20, 0.20], shadow=False)

    if renderer is None or not hasattr(renderer, "create_material"):
        ground_material = sapien.render.RenderMaterial()
        ground_material.set_base_color([202 / 256, 164 / 256, 114 / 256, 1.0])
        wall_material = sapien.render.RenderMaterial()
        wall_material.set_base_color([0.85, 0.85, 0.85, 1.0])
    else:
        ground_material = renderer.create_material()
        ground_material.base_color = np.array([202, 164, 114, 256]) / 256
        ground_material.specular = 0.5
        ground_texture = Path(__file__).resolve().parent / "ground.png"
        if ground_texture.exists():
            ground_material.set_diffuse_texture_from_file(str(ground_texture))

        wall_material = renderer.create_material()
        wall_texture = Path(__file__).resolve().parent / "wall.jpg"
        if wall_texture.exists():
            wall_material.set_diffuse_texture_from_file(str(wall_texture))

    scene.add_ground(
        altitude=0.0,
        render_material=ground_material,
        render_half_size=np.array([10, 10]),
    )
    create_box(scene, sapien.Pose(p=[10, 0, 0]), np.array([0.5, 10, 10]), wall_material, name="wall_front")
    create_box(scene, sapien.Pose(p=[-10, 0, 0]), np.array([0.5, 10, 10]), wall_material, name="wall_back")
    create_box(scene, sapien.Pose(p=[0, 10, 0]), np.array([10, 0.5, 10]), wall_material, name="wall_left")
    create_box(scene, sapien.Pose(p=[0, -10, 0]), np.array([10, 0.5, 10]), wall_material, name="wall_right")

    camera = scene.add_camera(
        name="main_camera",
        width=width,
        height=height,
        fovy=np.deg2rad(fovy_deg),
        near=near,
        far=far,
    )
    return scene, camera


def look_at(eye: np.ndarray, target: np.ndarray, world_up: np.ndarray | None = None) -> sapien.Pose:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if world_up is None:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        world_up = np.asarray(world_up, dtype=np.float64)

    forward = target - eye
    forward = forward / np.linalg.norm(forward)

    left = np.cross(world_up, forward)
    if np.linalg.norm(left) < 1e-8:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        left = np.cross(world_up, forward)
    left = left / np.linalg.norm(left)

    up = np.cross(forward, left)
    up = up / np.linalg.norm(up)

    rotation = np.stack([forward, left, up], axis=1)
    return sapien.Pose(p=eye, q=rotation_matrix_to_wxyz(rotation))


def _read_bbox(urdf_path: str) -> dict | None:
    """Read bounding_box.json alongside the URDF file."""
    bbox_path = Path(urdf_path).parent / "bounding_box.json"
    if not bbox_path.exists():
        return None
    with open(bbox_path, "r") as f:
        return json.load(f)


def get_category_name(urdf_path: str) -> str | None:
    semantics_path = Path(urdf_path).parent / "meta.json"
    if not semantics_path.exists():
        return None
    try:
        with open(semantics_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    category = meta.get("model_cat") or meta.get("category") or meta.get("cat")
    return str(category) if category else None


def compute_camera_params(
    urdf_path: str,
    category_name: str | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Auto-compute camera_eye and camera_target from bounding_box.json.

    Returns (camera_eye, camera_target) or None if bbox is unavailable.
    """
    bbox = _read_bbox(urdf_path)
    if bbox is None:
        return None

    bmin, bmax = bbox["min"], bbox["max"]
    height = bmax[1] - bmin[1]

    category = category_name or get_category_name(urdf_path)
    if category in Z_SCALE_CATEGORIES:
        eye_x = -(max(abs(bmin[0]), abs(bmax[0]))) * 3.5
        eye_y = max(abs(bmin[2]), abs(bmax[2])) * 3.5
        camera_eye = np.array([eye_x, eye_y, 4.2], dtype=np.float32)
    # elif category == "Eyeglasses":
    else:
        eye_x = -(max(abs(bmin[0]), abs(bmax[0]))) * 8
        eye_y = max(abs(bmin[2]), abs(bmax[2])) * 8
        eye_z = height * 3
        camera_eye = np.array([eye_x, eye_y, eye_z], dtype=np.float32)
    camera_target = np.array([0.0, 0.0, height * 0.6], dtype=np.float32)
    return camera_eye, camera_target


def load_articulation(
    scene: sapien.Scene,
    urdf_path: str,
    object_pose: sapien.Pose,
    ground_altitude: float = 0.0,
) -> sapien.Articulation:
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    articulation = loader.load(urdf_path)
    if articulation is None:
        raise RuntimeError(f"Failed to load URDF: {urdf_path}")

    bbox = _read_bbox(urdf_path)
    if bbox is None:
        articulation.set_pose(object_pose)
        return articulation

    p = np.array(object_pose.p, dtype=np.float64)
    p[2] = ground_altitude - float(bbox["min"][1])
    articulation.set_pose(sapien.Pose(p=p, q=object_pose.q))
    return articulation


def get_joint_motion_plan(
    articulation: sapien.Articulation,
    joint_index: int,
    num_frames: int,
) -> tuple[np.ndarray, int | None, str | None]:
    active_joints = articulation.get_active_joints()
    if len(active_joints) == 0:
        return np.zeros((num_frames, 0), dtype=np.float32), None, None

    if joint_index < 0 or joint_index >= len(active_joints):
        raise IndexError(
            f"joint_index={joint_index} out of range, active joint count is {len(active_joints)}"
        )

    qlimits = np.asarray(articulation.get_qlimits(), dtype=np.float64)
    initial_qpos = np.asarray(articulation.get_qpos(), dtype=np.float64)

    low, high = qlimits[joint_index]
    if not np.isfinite(low) or not np.isfinite(high):
        joint_name = active_joints[joint_index].name
        raise ValueError(
            f"Joint {joint_name} has unsupported non-finite limits: {low}, {high}. "
            "This usually means a continuous joint with no maximum range."
        )

    start_q = float(np.clip(initial_qpos[joint_index], low, high))
    target_q = float(high)
    if target_q < start_q:
        start_q, target_q = target_q, start_q

    # Use cosine easing so the joint starts and ends each half-cycle with zero velocity.
    if num_frames <= 1:
        q_series = np.array([start_q], dtype=np.float32)
    else:
        phase = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
        q_series = np.empty(num_frames, dtype=np.float32)

        forward_mask = phase <= 0.5
        if np.any(forward_mask):
            t = phase[forward_mask] / 0.5
            eased = 0.5 - 0.5 * np.cos(np.pi * t)
            q_series[forward_mask] = (start_q + (target_q - start_q) * eased).astype(np.float32)

        backward_mask = ~forward_mask
        if np.any(backward_mask):
            t = (phase[backward_mask] - 0.5) / 0.5
            eased = 0.5 - 0.5 * np.cos(np.pi * t)
            q_series[backward_mask] = (target_q + (start_q - target_q) * eased).astype(np.float32)

        q_series[0] = np.float32(start_q)
        q_series[-1] = np.float32(start_q)

    plan = np.repeat(initial_qpos.astype(np.float32)[None, :], num_frames, axis=0)
    plan[:, joint_index] = q_series
    return plan, joint_index, active_joints[joint_index].name


def render_rgba(camera: sapien.CameraEntity) -> np.ndarray:
    if hasattr(camera, "get_picture"):
        rgba = camera.get_picture("Color")
    else:
        rgba = camera.get_float_texture("Color")
    return (rgba * 255).clip(0, 255).astype(np.uint8)


def write_video_from_frames(frame_dir: str, video_path: str, fps: int) -> None:
    frame_dir_path = Path(frame_dir)
    frame_paths = sorted(str(path) for path in frame_dir_path.glob("*.jpg"))
    if not frame_paths:
        frame_paths = sorted(str(path) for path in frame_dir_path.glob("*.png"))
    if not frame_paths:
        raise RuntimeError("No rendered frames were found, video was not created.")

    if moviepy_image_sequence is not None:
        clip = moviepy_image_sequence.ImageSequenceClip(frame_paths, fps=fps)
        clip.write_videofile(video_path, codec="libx264")
        return

    if imageio is not None:
        with imageio.get_writer(video_path, fps=fps) as writer:
            for frame_path in frame_paths:
                writer.append_data(imageio.imread(frame_path))
        return

    raise RuntimeError("Neither moviepy nor imageio is available, video was not created.")


def get_link_storage_key(link: object, link_index: int) -> str:
    if hasattr(link, "get_id"):
        return f"actor_{link.get_id()}"

    entity = getattr(link, "entity", None)
    if entity is not None:
        per_scene_id = getattr(entity, "per_scene_id", None)
        if per_scene_id is not None:
            return f"actor_{per_scene_id}"

        entity_name = getattr(entity, "name", None)
        if entity_name:
            return f"actor_{entity_name}"

    link_name = getattr(link, "name", None)
    if link_name:
        return f"actor_{link_name}"

    return f"actor_link_{link_index}"


def render_video(
    urdf_path: str,
    output_dir: str,
    fps: int,
    num_frames: int,
    width: int,
    height: int,
    fovy_deg: float,
    near: float,
    far: float,
    camera_eye: np.ndarray,
    camera_target: np.ndarray,
    object_xyz: np.ndarray,
    object_quat_wxyz: np.ndarray,
    joint_index: int,
    category_name: str | None = None,
) -> None:
    scene, camera = build_scene(width, height, fovy_deg, near, far)

    object_pose = sapien.Pose(p=object_xyz, q=object_quat_wxyz)
    articulation = load_articulation(scene, urdf_path, object_pose)

    motion_plan, controlled_joint_index, controlled_joint_name = get_joint_motion_plan(
        articulation=articulation,
        joint_index=joint_index,
        num_frames=num_frames,
    )

    camera_pose = look_at(camera_eye, camera_target)
    if hasattr(camera, "set_entity_pose"):
        camera.set_entity_pose(camera_pose)
    else:
        camera.set_pose(camera_pose)

    output_path = Path(output_dir)
    view_dir = output_path / "view_0"
    frame_dir = view_dir / "rgb"
    frame_dir.mkdir(parents=True, exist_ok=True)

    if motion_plan.shape[1] == 0:
        motion_plan = np.zeros((num_frames, 0), dtype=np.float32)

    qpos_list: list[np.ndarray] = []
    camera_pose_list: list[np.ndarray] = []
    actor_pose_dict: dict[str, list[np.ndarray]] = {}
    links = list(articulation.get_links())
    link_keys = [get_link_storage_key(link, idx) for idx, link in enumerate(links)]
    for link_key in link_keys:
        actor_pose_dict[link_key] = []

    for frame_id in range(num_frames):
        if motion_plan.shape[1] > 0:
            articulation.set_qpos(motion_plan[frame_id])
            if hasattr(articulation, "set_qvel"):
                articulation.set_qvel(np.zeros(motion_plan.shape[1], dtype=np.float32))

        scene.step()
        if motion_plan.shape[1] > 0:
            articulation.set_qpos(motion_plan[frame_id])
            if hasattr(articulation, "set_qvel"):
                articulation.set_qvel(np.zeros(motion_plan.shape[1], dtype=np.float32))
        scene.update_render()
        camera.take_picture()

        rgba = render_rgba(camera)
        rgb = Image.fromarray(rgba).convert("RGB")
        rgb.save(frame_dir / f"{frame_id:06d}.jpg")

        current_pose = camera.get_pose()
        camera_pose_list.append(np.concatenate([current_pose.p, current_pose.q]).astype(np.float32))
        qpos_list.append(np.asarray(articulation.get_qpos(), dtype=np.float32).copy())
        for actor, link_key in zip(links, link_keys):
            actor_pose = actor.get_pose()
            actor_pose_dict[link_key].append(
                np.concatenate([actor_pose.p, actor_pose.q]).astype(np.float32)
            )

    meta_data = {
        "joint_id": int(controlled_joint_index) if controlled_joint_index is not None else -1,
        "joint_name": controlled_joint_name,
        "init": float(motion_plan[0, controlled_joint_index]) if controlled_joint_index is not None else 0.0,
        "target": float(np.max(motion_plan[:, controlled_joint_index])) if controlled_joint_index is not None else 0.0,
        "simulation_steps": int(num_frames),
        "fps": int(fps),
        "urdf_path": urdf_path,
        "camera_eye": camera_eye.tolist(),
        "camera_target": camera_target.tolist(),
        "object_xyz": object_xyz.tolist(),
        "object_quat_wxyz": object_quat_wxyz.tolist(),
    }
    with open(output_path / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2)

    np.save(output_path / "qpos.npy", np.stack(qpos_list, axis=0))
    with open(output_path / "actor_pose.pkl", "wb") as f:
        pickle.dump(actor_pose_dict, f)
    np.save(view_dir / "camera_pose.npy", np.stack(camera_pose_list, axis=0))
    np.save(view_dir / "intrinsics.npy", camera.get_intrinsic_matrix())

    write_video_from_frames(str(frame_dir), str(view_dir / "video.mp4"), fps)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal SAPIEN offscreen renderer for one articulated object."
    )
    parser.add_argument("--urdf_path", type=str, required=True, help="Path to the object's URDF.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for frames and video.")
    parser.add_argument("--joint_index", type=int, default=0, help="Active joint index to animate.")
    parser.add_argument("--num_frames", type=int, default=101, help="Number of rendered frames.")
    parser.add_argument("--fps", type=int, default=60, help="Output video fps.")
    parser.add_argument("--width", type=int, default=640, help="Render width.")
    parser.add_argument("--height", type=int, default=480, help="Render height.")
    parser.add_argument("--fovy_deg", type=float, default=35.0, help="Camera vertical FoV in degrees.")
    parser.add_argument("--near", type=float, default=0.1, help="Camera near plane.")
    parser.add_argument("--far", type=float, default=100.0, help="Camera far plane.")
    parser.add_argument(
        "--camera_eye",
        type=float,
        nargs=3,
        default=None,
        help="Camera position in world coordinates. Auto-computed from bbox if omitted.",
    )
    parser.add_argument(
        "--camera_target",
        type=float,
        nargs=3,
        default=None,
        help="Camera look-at target in world coordinates. Auto-computed from bbox if omitted.",
    )
    parser.add_argument(
        "--object_xyz",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="Object base translation in world coordinates.",
    )
    parser.add_argument(
        "--object_quat_wxyz",
        type=float,
        nargs=4,
        default=[1.0, 0.0, 0.0, 0.0],
        help="Object base quaternion in scalar-first format [w, x, y, z].",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.camera_eye is not None:
        camera_eye = np.asarray(args.camera_eye, dtype=np.float32)
    else:
        camera_eye = None

    if args.camera_target is not None:
        camera_target = np.asarray(args.camera_target, dtype=np.float32)
    else:
        camera_target = None

    if camera_eye is None or camera_target is None:
        cam = compute_camera_params(args.urdf_path)
        if cam is not None:
            if camera_eye is None:
                camera_eye = cam[0]
            if camera_target is None:
                camera_target = cam[1]
        else:
            if camera_eye is None:
                camera_eye = np.array([2.0, -2.0, 1.5], dtype=np.float32)
            if camera_target is None:
                camera_target = np.array([0.0, 0.0, 0.7], dtype=np.float32)

    render_video(
        urdf_path=args.urdf_path,
        output_dir=args.output_dir,
        fps=args.fps,
        num_frames=args.num_frames,
        width=args.width,
        height=args.height,
        fovy_deg=args.fovy_deg,
        near=args.near,
        far=args.far,
        camera_eye=camera_eye,
        camera_target=camera_target,
        object_xyz=np.asarray(args.object_xyz, dtype=np.float32),
        object_quat_wxyz=np.asarray(args.object_quat_wxyz, dtype=np.float32),
        joint_index=args.joint_index,
    )


if __name__ == "__main__":
    main()

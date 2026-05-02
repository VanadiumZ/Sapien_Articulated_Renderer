# Data Layout

This repository intentionally does not include datasets, rendered frames, videos, or cache files.

Download data files from:

```text
https://modelscope.cn/datasets/VanadiumZ/articulate/files
```

For the rendering pipeline, you need:

- `filtered_dataset/`: the filtered PartNet-Mobility style object dataset.
- `test_case/`: a small copied subset used by the quick top-5 render command.
- `selected_object_ids.json`: selected IDs for larger batch rendering.
- `selected_object_ids_top5.json`: selected IDs used by the high-resolution top-5 example.

If the ModelScope files are provided as an archive, extract the archive into the repository root.
After extraction, `filtered_dataset/`, `test_case/`, and the selection JSON files should sit next
to `README.md`.

Place a PartNet-Mobility style dataset under `filtered_dataset/` or pass a custom path with CLI
arguments.

Expected object directory:

```text
filtered_dataset/<object_id>/
  meta.json
  mobility.urdf
  mobility_v2.json
  semantics.txt
  result.json
  result_original.json
  bounding_box.json
  images/
  textured_objs/
  parts_render/              optional
```

Rendered outputs use this layout:

```text
outputs/top5_render/<render_key>/
  meta.json
  qpos.npy
  actor_pose.pkl
  view_0/
    video.mp4
    camera_pose.npy
    intrinsics.npy
    rgb/
      000000.jpg
      ...
```

Final training cache layout:

```text
data_cache/partnet_mobility_final/<category>/<render_key>/
  frames/
  frames.mp4
  actor_pose.pkl
  joint_state.npy
  cameras.npz
  gt_joint.json
  render_meta.json
  partnet_source/
```

# Workflow

## Download Data

Before running the pipeline, download the data files from ModelScope:

```text
https://modelscope.cn/datasets/VanadiumZ/articulate/files
```

Required local files/directories:

- `filtered_dataset/`: full filtered object dataset used by normal batch rendering.
- `test_case/`: small subset used by the high-resolution top-5 command below.
- `selected_object_ids.json`: object selection file for a regular batch.
- `selected_object_ids_top5.json`: object selection file for the top-5 test-case render.

Extract the downloaded archive into the repository root so the layout is:

```text
sapien-articulation-renderer/
  README.md
  src/
  filtered_dataset/
  test_case/
  selected_object_ids.json
  selected_object_ids_top5.json
```

The generated folders `outputs/` and `data_cache/` are created by the scripts and should not be
downloaded unless you specifically want pre-rendered results.

1. Select a small balanced subset:

```bash
python src/select_objects.py \
  --dataset-root filtered_dataset \
  --num-per-category 5 \
  --output selected_object_ids.json
```

2. Render selected articulated objects:

```bash
python src/batch_render.py \
  --dataset_dir filtered_dataset \
  --output_dir outputs/top5_render \
  --selection_file selected_object_ids.json \
  --num_frames 81 \
  --fps 30 \
  --width 640 \
  --height 480
```

For a high-resolution top-5 test-case render, run this from the repository root:

```bash
python src/batch_render.py \
  --dataset_dir ./test_case \
  --output_dir outputs/top5_render \
  --selection_file ./selected_object_ids_top5.json \
  --num_frames 81 \
  --fps 30 \
  --width 1920 \
  --height 1440 \
  --fovy_deg 28.0 \
  --near 0.1 \
  --far 100.0 \
  --fallback_camera_eye 2.0 -2.0 1.5 \
  --fallback_camera_target 0.0 0.0 0.7 \
  --object_xyz 0.0 0.0 0.0 \
  --object_quat_wxyz 1.0 0.0 0.0 0.0
```

If you run scripts from inside `src/` instead of the repository root, use `python batch_render.py`
and adjust the relative paths accordingly.

## `batch_render.py` Usage

`batch_render.py` renders a batch of articulated objects by reading a PartNet-Mobility style
dataset directory, selecting object IDs from a JSON file, validating each object, and calling
`render_basic_object_motion.py` for each valid joint.

Basic form:

```bash
python src/batch_render.py \
  --dataset_dir <dataset_root> \
  --output_dir <render_output_root> \
  --selection_file <selected_object_ids.json>
```

Important arguments:

- `--dataset_dir`: Root directory containing object folders. Each object folder should include
  `mobility.urdf`, `semantics.txt`, `meta.json`, `mobility_v2.json`, mesh files, and related
  PartNet-Mobility metadata.
- `--output_dir`: Root directory for rendered samples. Each rendered object or joint gets its own
  subdirectory containing `meta.json`, `qpos.npy`, `actor_pose.pkl`, and `view_0/`.
- `--selection_file`: JSON file listing which object IDs to render. If the JSON contains
  `dataset_root`, that path is resolved relative to the selection file and overrides
  `--dataset_dir`.
- `--num_frames`: Number of frames to render per motion sequence. Your top-5 command uses `81`.
- `--fps`: Output video frame rate. Your top-5 command uses `30`.
- `--width` / `--height`: Render resolution. Your high-resolution setting is `1920 x 1440`.
- `--fovy_deg`: Camera vertical field of view in degrees. Smaller values zoom in; larger values
  show more scene context. Your command uses `28.0`.
- `--near` / `--far`: Camera clipping planes.
- `--fallback_camera_eye`: Camera position used when `bounding_box.json` is missing or automatic
  camera computation fails.
- `--fallback_camera_target`: Look-at target used with the fallback camera.
- `--object_xyz`: World-space translation applied to the object base.
- `--object_quat_wxyz`: World-space object base rotation as a scalar-first quaternion
  `[w, x, y, z]`.

The script skips invalid samples and records why in:

```text
<output_dir>/batch_report.json
<output_dir>/skipped.json
<output_dir>/multi_joint.json
```

Common skip reasons include missing `mobility.urdf` or `semantics.txt`, missing mesh files,
continuous joints without finite limits, and render errors.

3. Review videos in the local browser tool:

```bash
python src/render_filter_tool.py \
  --render-dir outputs/top5_render \
  --dataset-dir filtered_dataset
```

4. Build a training cache from accepted samples:

```bash
python src/organize_filtered_training_data.py \
  --render-dir outputs/top5_render \
  --dataset-dir filtered_dataset \
  --cache-dir data_cache/partnet_mobility
```

5. Optionally re-render samples marked as `adjust`, then merge them into a final cache:

```bash
python src/rerender_adjust_objects.py \
  --adjust-file outputs/top5_render/adjust_object_ids.json \
  --dataset-dir filtered_dataset \
  --old-render-dir outputs/top5_render \
  --output-dir outputs/top5_adjust_rerender

python src/merge_rerendered_adjust_training_data.py \
  --original-render-dir outputs/top5_render \
  --adjust-render-dir outputs/top5_adjust_rerender \
  --dataset-dir filtered_dataset \
  --output-cache-dir data_cache/partnet_mobility_final
```

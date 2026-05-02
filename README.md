# SAPIEN Articulation Renderer

Clean utilities for rendering, reviewing, and packaging articulated-object motion data from
PartNet-Mobility style assets with [SAPIEN](https://sapien.ucsd.edu/).

This repo contains code only. Datasets, rendered videos, mesh files, and generated training caches
are intentionally excluded from Git.

## What is included

- Single-object SAPIEN rendering: `src/render_basic_object_motion.py`
- Batch rendering with joint and mesh validation: `src/batch_render.py`
- Browser-based manual review tool: `src/render_filter_tool.py`
- Training-cache organization and ground-truth joint export:
  `src/organize_filtered_training_data.py`
- Re-render and merge helpers for samples marked `adjust`
- Dataset selection, statistics, and diagnostic utilities

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS, use `source .venv/bin/activate` instead of the Windows activation command.

## Dataset

Download the required data files from ModelScope:

https://modelscope.cn/datasets/VanadiumZ/articulate/files

At minimum, download the data archive that contains the PartNet-Mobility style object folders and
selection JSON files, then extract it into the repository root. After extraction, the repository
should contain:

```text
filtered_dataset/                 full filtered object dataset
test_case/                        small subset for quick tests and top-5 rendering
selected_object_ids.json          selected object IDs for batch rendering
selected_object_ids_top5.json     top-5 per-category selection used by the example command
```

Put your local PartNet-Mobility style data under `filtered_dataset/`, or pass another path with
`--dataset_dir` / `--dataset-root`. Use `test_case/` when you only want to run the lightweight
example pipeline.

See [docs/data_layout.md](docs/data_layout.md) for the expected object and output layouts.

## Manual Review Frontend

This project includes a lightweight browser-based frontend for manually reviewing rendered
articulation videos:

```bash
python src/render_filter_tool.py --render-dir outputs/top5_render --dataset-dir filtered_dataset
```

The tool starts a local web UI where you can inspect each rendered object motion and label it as
`keep`, `delete`, or `adjust`. Labels are saved as `manual_filter_labels.json` under the render
directory. The organization scripts then use those labels to decide which renders enter the final
training cache, which ones are discarded, and which ones should be re-rendered.

## Quick Start

Render a small selected subset:

```bash
python src/batch_render.py ^
  --dataset_dir filtered_dataset ^
  --output_dir outputs/top5_render ^
  --selection_file configs/selected_object_ids.example.json ^
  --num_frames 81 ^
  --fps 30
```

Open the review UI:

```bash
python src/render_filter_tool.py --render-dir outputs/top5_render --dataset-dir filtered_dataset
```

Build a training cache:

```bash
python src/organize_filtered_training_data.py ^
  --render-dir outputs/top5_render ^
  --dataset-dir filtered_dataset ^
  --cache-dir data_cache/partnet_mobility
```

For the full pipeline, see [docs/workflow.md](docs/workflow.md).

## Repository Hygiene

The `.gitignore` excludes:

- `filtered_dataset/`, `dataset/`, `test_case/`
- `outputs/`, `data_cache/`
- archives such as `.tar.gz` and `.zip`
- rendered videos, frame arrays, pickle files, and mesh assets

This prevents large or license-sensitive dataset artifacts from being committed accidentally.

## License

Add a license before publishing. If you want a permissive default, MIT or Apache-2.0 are common
choices for research tooling.

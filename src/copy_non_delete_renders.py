#!/usr/bin/env python3
"""Copy render folders that are not labeled delete into a clean side directory."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_RENDER_DIR = ROOT / "outputs" / "top5_render"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "top5_render_non_delete"
LABEL_FILE = "manual_filter_labels.json"


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def ensure_inside(path: Path, parent: Path) -> Path:
    resolved = path.resolve()
    parent_resolved = parent.resolve()
    try:
        resolved.relative_to(parent_resolved)
    except ValueError as exc:
        raise RuntimeError(f"Refusing path outside {parent_resolved}: {resolved}") from exc
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy keep/adjust render folders to a separate directory.")
    parser.add_argument("--render-dir", type=Path, default=DEFAULT_RENDER_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    render_dir = args.render_dir.resolve()
    output_dir = args.output_dir.resolve()
    labels_payload = read_json(render_dir / LABEL_FILE)
    labels = labels_payload.get("labels", labels_payload)

    copied = []
    skipped_missing = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for key, payload in sorted(labels.items()):
        decision = payload.get("decision") if isinstance(payload, dict) else payload
        if decision == "delete":
            continue

        source = ensure_inside(render_dir / key, render_dir)
        target = ensure_inside(output_dir / key, output_dir)
        if not source.exists():
            skipped_missing.append(key)
            continue
        shutil.copytree(source, target, dirs_exist_ok=True)
        copied.append({
            "render_key": key,
            "decision": decision,
            "source": str(source.relative_to(ROOT)),
            "target": str(target.relative_to(ROOT)),
        })

    for name in [
        LABEL_FILE,
        "adjust_object_ids.json",
        "delete_object_ids.json",
        "batch_report.json",
        "multi_joint.json",
        "skipped.json",
    ]:
        src = render_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)

    write_json(output_dir / "copy_manifest.json", {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_render_dir": str(render_dir),
        "output_dir": str(output_dir),
        "copied_count": len(copied),
        "skipped_missing": skipped_missing,
        "items": copied,
    })

    print(json.dumps({
        "output_dir": str(output_dir),
        "copied_count": len(copied),
        "skipped_missing": skipped_missing,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

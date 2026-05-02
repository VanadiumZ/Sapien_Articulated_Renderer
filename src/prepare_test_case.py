from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Trim selected_object_ids.json to non-empty categories with at most "
            "5 object ids per category, save to a new JSON, and copy matched "
            "object folders from filtered_dataset into test_case."
        )
    )
    parser.add_argument(
        "--input_json",
        type=Path,
        default=Path("selected_object_ids.json"),
        help="Input selection JSON path.",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=Path("selected_object_ids_top5.json"),
        help="Output JSON path (will not overwrite input unless explicitly same path).",
    )
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=Path("filtered_dataset"),
        help="Source dataset root containing object folders.",
    )
    parser.add_argument(
        "--target_dir",
        type=Path,
        default=Path("test_case"),
        help="Directory to store copied object folders.",
    )
    parser.add_argument(
        "--max_per_category",
        type=int,
        default=5,
        help="Maximum number of object ids to keep per non-empty category.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_trimmed_payload(payload: dict, max_per_category: int) -> tuple[dict, list[str]]:
    selected_ids = payload.get("selected_ids", {})

    trimmed_selected_ids: dict[str, list[str]] = {}
    copied_object_ids: list[str] = []
    seen_ids: set[str] = set()

    for category, object_ids in selected_ids.items():
        if not isinstance(object_ids, list):
            continue
        keep_ids = [str(obj_id) for obj_id in object_ids][:max_per_category]
        if len(keep_ids) == 0:
            continue
        trimmed_selected_ids[category] = keep_ids
        for obj_id in keep_ids:
            if obj_id not in seen_ids:
                seen_ids.add(obj_id)
                copied_object_ids.append(obj_id)

    categories = [c for c in payload.get("categories", []) if c in trimmed_selected_ids]
    selected_counts = {c: len(ids) for c, ids in trimmed_selected_ids.items()}
    total_available_counts = payload.get("total_available_counts", {})
    insufficient_categories = {
        c: total_available_counts.get(c, 0)
        for c in categories
        if total_available_counts.get(c, 0) < max_per_category
    }

    trimmed_payload = {
        **payload,
        "num_per_category": max_per_category,
        "categories": categories,
        "selected_ids": trimmed_selected_ids,
        "selected_counts": selected_counts,
        "insufficient_categories": insufficient_categories,
    }
    return trimmed_payload, copied_object_ids


def copy_object_dirs(dataset_root: Path, target_dir: Path, object_ids: list[str]) -> tuple[int, list[str]]:
    target_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing: list[str] = []

    for object_id in object_ids:
        src = dataset_root / object_id
        dst = target_dir / object_id
        if not src.exists():
            missing.append(object_id)
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        copied += 1

    return copied, missing


def main() -> None:
    args = parse_args()

    if args.input_json.resolve() == args.output_json.resolve():
        raise ValueError("output_json must be different from input_json to avoid modifying original file.")

    payload = load_json(args.input_json)
    trimmed_payload, object_ids = build_trimmed_payload(payload, args.max_per_category)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(trimmed_payload, f, indent=2, ensure_ascii=False)

    copied_count, missing_ids = copy_object_dirs(args.dataset_root, args.target_dir, object_ids)

    print(f"Input JSON:  {args.input_json}")
    print(f"Output JSON: {args.output_json}")
    print(f"Categories kept: {len(trimmed_payload['selected_ids'])}")
    print(f"Unique object ids selected: {len(object_ids)}")
    print(f"Copied folders: {copied_count}")
    print(f"Target dir: {args.target_dir}")
    if missing_ids:
        print(f"Missing object folders: {len(missing_ids)}")
        print(", ".join(missing_ids))


if __name__ == "__main__":
    main()

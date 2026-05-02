import argparse
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_CATEGORIES = [
    "StorageFurniture",
    "Table",
    "Faucet",
    "Chair",
    "Switch",
    "TrashCan",
    "Toilet",
    "Eyeglasses",
    "Globe",
    "Window",
    "Laptop",
    "USB",
    "Dishwasher",
    "Scissors",
    "Lamp",
    "Refrigerator",
    "Display",
    "Bucket",
    "Door",
    "Safe",
    "Oven",
    "Kettle",
    "Box",
    "Lighter",
    "FoldingChair",
    "Pliers",
    "Suitcase",
    "Stapler",
    "Phone",
    "WashingMachine",
    "Microwave",
    "Knife",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select a fixed number of object ids for each target category."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("filtered_dataset"),
        help="Root directory of the dataset.",
    )
    parser.add_argument(
        "--categories-file",
        type=Path,
        default=Path("slct_obj.json"),
        help="Optional file containing target categories, one per line or as a JSON list.",
    )
    parser.add_argument(
        "--num-per-category",
        type=int,
        default=10,
        help="How many object ids to keep for each category.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("selected_object_ids.json"),
        help="Path to the output JSON file.",
    )
    return parser.parse_args()


def load_categories(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return DEFAULT_CATEGORIES.copy()

    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return DEFAULT_CATEGORIES.copy()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        categories = []
        for line in raw_text.splitlines():
            category = line.strip().split()[0] if line.strip() else ""
            if category:
                categories.append(category)
        return categories or DEFAULT_CATEGORIES.copy()

    if isinstance(data, list):
        return [str(item).strip() for item in data if str(item).strip()]

    return DEFAULT_CATEGORIES.copy()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def object_id_sort_key(object_id: str) -> tuple[int, str]:
    return (0, int(object_id)) if object_id.isdigit() else (1, object_id)


def select_object_ids(
    dataset_root: Path,
    categories: list[str],
    num_per_category: int,
) -> tuple[dict[str, list[str]], dict[str, int], dict[str, int]]:
    category_to_ids: dict[str, list[str]] = defaultdict(list)
    total_counts: dict[str, int] = defaultdict(int)

    for object_dir in sorted(
        (p for p in dataset_root.iterdir() if p.is_dir()),
        key=lambda p: object_id_sort_key(p.name),
    ):
        meta_path = object_dir / "meta.json"
        if not meta_path.exists():
            continue

        try:
            meta = load_json(meta_path)
        except (OSError, json.JSONDecodeError):
            continue

        category = str(meta.get("model_cat") or meta.get("class") or "").strip()
        if not category or category not in categories:
            continue

        total_counts[category] += 1
        if len(category_to_ids[category]) < num_per_category:
            category_to_ids[category].append(object_dir.name)

    selected = {category: category_to_ids.get(category, []) for category in categories}
    selected_counts = {category: len(category_to_ids.get(category, [])) for category in categories}
    all_counts = {category: total_counts.get(category, 0) for category in categories}
    return selected, selected_counts, all_counts


def main() -> None:
    args = parse_args()
    categories = load_categories(args.categories_file)
    selected, selected_counts, total_counts = select_object_ids(
        dataset_root=args.dataset_root,
        categories=categories,
        num_per_category=args.num_per_category,
    )
    insufficient_categories = {
        category: total_counts[category]
        for category in categories
        if total_counts[category] < args.num_per_category
    }

    result = {
        "dataset_root": str(args.dataset_root),
        "num_per_category": args.num_per_category,
        "categories": categories,
        "selected_ids": selected,
        "selected_counts": selected_counts,
        "total_available_counts": total_counts,
        "insufficient_categories": insufficient_categories,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved selected object ids to: {args.output}")
    for category in categories:
        print(
            f"{category}: selected {selected_counts[category]}, "
            f"available {total_counts[category]}"
        )


if __name__ == "__main__":
    main()

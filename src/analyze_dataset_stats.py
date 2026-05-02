import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze dataset statistics from batch_report.json and meta.json files."
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/batch/batch_report.json"),
        help="Path to the batch report JSON file.",
    )
    parser.add_argument(
        "--dataset-roots",
        type=Path,
        nargs="+",
        default=[Path("filtered_dataset"), Path("dataset")],
        help="Candidate dataset roots used to resolve object meta.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/batch/stats"),
        help="Directory to store summary files and visualizations.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_meta_path(object_id: str, dataset_roots: Iterable[Path]) -> Path | None:
    for root in dataset_roots:
        meta_path = root / object_id / "meta.json"
        if meta_path.exists():
            return meta_path
    return None


def get_model_class(meta_path: Path | None) -> str:
    if meta_path is None:
        return "UNKNOWN"

    try:
        meta = load_json(meta_path)
    except (json.JSONDecodeError, OSError):
        return "INVALID_META"

    return str(meta.get("model_cat") or meta.get("class") or "UNKNOWN")


def build_object_records(report: dict, dataset_roots: List[Path]) -> Tuple[Dict[str, dict], List[str]]:
    records: Dict[str, dict] = {}
    missing_meta_ids: List[str] = []

    for item in report.get("multi_joint", []):
        object_id = str(item["id"])
        record = records.setdefault(
            object_id,
            {
                "id": object_id,
                "joint_count": None,
                "status": "unknown",
                "skip_reasons": [],
                "in_multi_joint": False,
                "in_rendered_single": False,
                "in_skipped": False,
            },
        )
        record["joint_count"] = int(item.get("movable_count", 0))
        record["status"] = "multi_joint"
        record["in_multi_joint"] = True

    for item in report.get("rendered_single", []):
        object_id = str(item["id"])
        record = records.setdefault(
            object_id,
            {
                "id": object_id,
                "joint_count": None,
                "status": "unknown",
                "skip_reasons": [],
                "in_multi_joint": False,
                "in_rendered_single": False,
                "in_skipped": False,
            },
        )
        record["joint_count"] = 1
        if record["status"] != "multi_joint":
            record["status"] = "single_joint"
        record["in_rendered_single"] = True

    for item in report.get("skipped", []):
        object_id = str(item["id"])
        record = records.setdefault(
            object_id,
            {
                "id": object_id,
                "joint_count": None,
                "status": "unknown",
                "skip_reasons": [],
                "in_multi_joint": False,
                "in_rendered_single": False,
                "in_skipped": False,
            },
        )
        reason = str(item.get("reason", "unknown"))
        if reason not in record["skip_reasons"]:
            record["skip_reasons"].append(reason)
        if record["status"] == "unknown":
            record["status"] = "skipped_only"
        record["in_skipped"] = True

    for object_id, record in records.items():
        meta_path = resolve_meta_path(object_id, dataset_roots)
        record["meta_path"] = str(meta_path) if meta_path else None
        record["model_class"] = get_model_class(meta_path)
        if meta_path is None:
            missing_meta_ids.append(object_id)

    return records, missing_meta_ids


def counter_to_sorted_rows(counter: Counter, key_name: str, value_name: str) -> List[dict]:
    def sort_key(item: Tuple[object, int]) -> Tuple[int, object]:
        key, value = item
        if isinstance(key, int):
            return (0, key)
        return (1, str(key))

    rows = []
    for key, value in sorted(counter.items(), key=sort_key):
        rows.append({key_name: key, value_name: value})
    return rows


def write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def make_bar_chart_svg(
    title: str,
    labels: List[str],
    values: List[int],
    output_path: Path,
    *,
    width: int = 1200,
    left_margin: int = 220,
    right_margin: int = 80,
    top_margin: int = 80,
    bottom_margin: int = 70,
    bar_height: int = 28,
    bar_gap: int = 14,
    bar_color: str = "#4C78A8",
) -> None:
    if not labels or not values:
        output_path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="180">'
            '<text x="40" y="90" font-size="24" font-family="Arial">No data</text>'
            "</svg>",
            encoding="utf-8",
        )
        return

    chart_width = width - left_margin - right_margin
    max_value = max(values)
    height = top_margin + bottom_margin + len(labels) * (bar_height + bar_gap)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        (
            f'<text x="{left_margin}" y="40" font-size="28" font-family="Arial" '
            f'font-weight="bold">{escape_xml(title)}</text>'
        ),
    ]

    axis_y = height - bottom_margin + 8
    parts.append(
        f'<line x1="{left_margin}" y1="{axis_y}" x2="{width - right_margin}" y2="{axis_y}" '
        'stroke="#444" stroke-width="1.5"/>'
    )

    for i, (label, value) in enumerate(zip(labels, values)):
        y = top_margin + i * (bar_height + bar_gap)
        bar_width = 0 if max_value == 0 else chart_width * value / max_value
        parts.append(
            f'<text x="{left_margin - 12}" y="{y + bar_height * 0.72:.1f}" '
            'font-size="18" font-family="Arial" text-anchor="end" fill="#222">'
            f"{escape_xml(label)}</text>"
        )
        parts.append(
            f'<rect x="{left_margin}" y="{y}" width="{bar_width:.2f}" height="{bar_height}" '
            f'rx="4" fill="{bar_color}"/>'
        )
        parts.append(
            f'<text x="{left_margin + bar_width + 10:.1f}" y="{y + bar_height * 0.72:.1f}" '
            'font-size="18" font-family="Arial" fill="#222">'
            f"{value}</text>"
        )

    output_path.write_text("\n".join(parts + ["</svg>"]), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = load_json(args.report)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records, missing_meta_ids = build_object_records(report, args.dataset_roots)

    class_counter = Counter(record["model_class"] for record in records.values())
    status_counter = Counter(record["status"] for record in records.values())
    joint_counter = Counter(
        record["joint_count"] for record in records.values() if isinstance(record["joint_count"], int)
    )
    overlap_counter = Counter()
    anomalous_multi_joint_ids = []
    for record in records.values():
        membership_count = sum(
            [record["in_multi_joint"], record["in_rendered_single"], record["in_skipped"]]
        )
        overlap_counter[membership_count] += 1
        if record["in_multi_joint"] and record["joint_count"] == 1:
            anomalous_multi_joint_ids.append(record["id"])
    skipped_reason_counter = Counter()
    for record in records.values():
        skipped_reason_counter.update(record["skip_reasons"])

    summary = {
        "report_path": str(args.report),
        "dataset_roots": [str(path) for path in args.dataset_roots],
        "total_unique_objects": len(records),
        "objects_with_meta": len(records) - len(missing_meta_ids),
        "objects_missing_meta": len(missing_meta_ids),
        "status_distribution": dict(sorted(status_counter.items())),
        "report_membership_overlap_distribution": dict(sorted(overlap_counter.items())),
        "joint_count_distribution": dict(sorted(joint_counter.items())),
        "anomalous_multi_joint_ids_with_joint_count_1": anomalous_multi_joint_ids,
        "top_20_classes": class_counter.most_common(20),
        "skipped_reason_distribution": dict(sorted(skipped_reason_counter.items())),
        "report_summary": report.get("summary", {}),
    }

    summary_path = args.output_dir / "dataset_stats_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    object_rows = [
        {
            "id": record["id"],
            "model_class": record["model_class"],
            "status": record["status"],
            "joint_count": record["joint_count"],
            "skip_reasons": ",".join(record["skip_reasons"]),
            "in_multi_joint": record["in_multi_joint"],
            "in_rendered_single": record["in_rendered_single"],
            "in_skipped": record["in_skipped"],
            "meta_path": record["meta_path"] or "",
        }
        for record in sorted(records.values(), key=lambda item: int(item["id"]))
    ]
    write_csv(args.output_dir / "object_stats.csv", object_rows)
    write_csv(
        args.output_dir / "class_distribution.csv",
        counter_to_sorted_rows(class_counter, "model_class", "count"),
    )
    write_csv(
        args.output_dir / "joint_count_distribution.csv",
        counter_to_sorted_rows(joint_counter, "joint_count", "count"),
    )
    write_csv(
        args.output_dir / "status_distribution.csv",
        counter_to_sorted_rows(status_counter, "status", "count"),
    )
    write_csv(
        args.output_dir / "skipped_reason_distribution.csv",
        counter_to_sorted_rows(skipped_reason_counter, "reason", "count"),
    )

    top_classes = class_counter.most_common(20)
    make_bar_chart_svg(
        "Top 20 Classes",
        [name for name, _ in top_classes],
        [count for _, count in top_classes],
        args.output_dir / "class_distribution_top20.svg",
        bar_color="#59A14F",
    )

    joint_rows = sorted(joint_counter.items(), key=lambda item: item[0])
    make_bar_chart_svg(
        "Joint Count Distribution",
        [str(joint_count) for joint_count, _ in joint_rows],
        [count for _, count in joint_rows],
        args.output_dir / "joint_count_distribution.svg",
        left_margin=120,
        bar_color="#E15759",
    )

    print(f"Saved summary to: {summary_path}")
    print(f"Found {len(records)} unique objects, {len(missing_meta_ids)} missing meta files.")


if __name__ == "__main__":
    main()

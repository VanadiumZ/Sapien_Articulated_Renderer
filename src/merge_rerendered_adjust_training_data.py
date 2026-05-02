#!/usr/bin/env python3
"""Build a final cache using original keep renders plus re-rendered adjust renders."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from organize_filtered_training_data import (
    DEFAULT_DATASET_DIR,
    DEFAULT_RENDER_DIR,
    LABEL_FILE,
    base_object_id,
    decision_groups,
    organize_keep_sample,
    read_json,
    write_json,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_ADJUST_RERENDER_DIR = ROOT / "outputs" / "top5_adjust_rerender"
DEFAULT_OUTPUT_CACHE_DIR = ROOT / "data_cache" / "partnet_mobility_final"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge original keep renders with adjusted re-renders into one training cache."
    )
    parser.add_argument("--original-render-dir", type=Path, default=DEFAULT_RENDER_DIR)
    parser.add_argument("--adjust-render-dir", type=Path, default=DEFAULT_ADJUST_RERENDER_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-cache-dir", type=Path, default=DEFAULT_OUTPUT_CACHE_DIR)
    args = parser.parse_args()

    original_render_dir = args.original_render_dir.resolve()
    adjust_render_dir = args.adjust_render_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
    output_cache_dir = args.output_cache_dir.resolve()

    labels_payload = read_json(original_render_dir / LABEL_FILE, {})
    labels = labels_payload.get("labels", labels_payload) if isinstance(labels_payload, dict) else {}
    groups = decision_groups(labels)

    samples = []
    missing = []

    for key in groups["keep"]:
        record = organize_keep_sample(key, original_render_dir, dataset_dir, output_cache_dir)
        if record is None:
            missing.append({"render_key": key, "decision": "keep", "source": str(original_render_dir / key)})
        else:
            record["decision"] = "keep"
            record["render_source"] = "original"
            samples.append(record)

    adjust_fallback_original = []
    for key in groups["adjust"]:
        record = organize_keep_sample(key, adjust_render_dir, dataset_dir, output_cache_dir)
        if record is None:
            fallback_record = organize_keep_sample(key, original_render_dir, dataset_dir, output_cache_dir)
            if fallback_record is None:
                missing.append({"render_key": key, "decision": "adjust", "source": str(adjust_render_dir / key)})
                continue
            fallback_record["decision"] = "adjust"
            fallback_record["render_source"] = "original_fallback_missing_rerender"
            samples.append(fallback_record)
            adjust_fallback_original.append(key)
        else:
            record["decision"] = "adjust"
            record["render_source"] = "rerendered_adjust"
            samples.append(record)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_dataset_dir": str(dataset_dir),
        "original_render_dir": str(original_render_dir),
        "adjust_render_dir": str(adjust_render_dir),
        "output_cache_dir": str(output_cache_dir),
        "policy": "keep samples use original renders; adjust samples use top5_adjust_rerender; delete samples excluded",
        "counts": {
            "keep_from_original": len([sample for sample in samples if sample["decision"] == "keep"]),
            "adjust_from_rerender": len([
                sample
                for sample in samples
                if sample["decision"] == "adjust" and sample["render_source"] == "rerendered_adjust"
            ]),
            "adjust_fallback_original": len(adjust_fallback_original),
            "delete_excluded": len(groups["delete"]),
            "total_samples": len(samples),
            "missing": len(missing),
        },
        "missing": missing,
        "adjust_fallback_original": adjust_fallback_original,
        "samples": sorted(samples, key=lambda item: item["render_key"]),
        "adjust_object_ids": sorted({base_object_id(key) for key in groups["adjust"]}),
    }
    write_json(output_cache_dir / "manifest.json", manifest)

    print(json.dumps(manifest["counts"], indent=2, ensure_ascii=False))
    if missing:
        print(json.dumps({"missing": missing}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

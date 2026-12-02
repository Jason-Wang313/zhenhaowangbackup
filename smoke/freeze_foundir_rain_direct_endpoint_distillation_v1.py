#!/usr/bin/env python3
"""Freeze full-scale Rain training against the existing 100-record FLUX gate."""

from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "manifests/foundir_five_type_all_qwen_conditions_v3.csv"
SOURCE_SHA = "e07e16234d4d1eb674b5d667732600628448b215e9fab67e6e6732f99c1ea2f7"
PILOT = ROOT / "manifests/foundir_rain_flux2_source_diverse_pilot_v1.csv"
OUTPUT = ROOT / "manifests/foundir_rain_direct_endpoint_distillation_v1.csv"
METADATA = OUTPUT.with_suffix(".json")
TRAIN_CROP = 256
FIELDS = [
    "record_id", "role", "split", "source_group", "category", "composition_size",
    "lq_path", "gt_path", "lq_sha256", "gt_sha256", "width", "height", "crop_x", "crop_y",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def crop_row(row: dict[str, str]) -> dict[str, str]:
    paths = [ROOT / row[key] for key in ("lq_path", "gt_path")]
    with Image.open(paths[0]) as image:
        lq_size = image.size
    with Image.open(paths[1]) as image:
        gt_size = image.size
    if lq_size != gt_size or min(lq_size) < TRAIN_CROP:
        raise RuntimeError(f"invalid aligned Rain pair geometry: {row['record_id']} {lq_size} {gt_size}")
    width, height = lq_size
    digest = hashlib.sha256(f"rain-direct-endpoint-v1:{row['record_id']}".encode()).digest()
    crop_x = int.from_bytes(digest[:8], "big") % (width - TRAIN_CROP + 1)
    crop_y = int.from_bytes(digest[8:16], "big") % (height - TRAIN_CROP + 1)
    return {
        "record_id": row["record_id"],
        "role": "direct_endpoint_train",
        "split": "train",
        "source_group": row["source_group"],
        "category": row["category"],
        "composition_size": row["composition_size"],
        "lq_path": row["lq_path"],
        "gt_path": row["gt_path"],
        "lq_sha256": row["lq_sha256"],
        "gt_sha256": row["gt_sha256"],
        "width": str(width),
        "height": str(height),
        "crop_x": str(crop_x),
        "crop_y": str(crop_y),
    }


def main() -> None:
    if OUTPUT.exists() or METADATA.exists():
        raise RuntimeError("refusing to overwrite frozen direct-endpoint manifest")
    if sha256(SOURCE) != SOURCE_SHA:
        raise RuntimeError("source manifest identity changed")
    with PILOT.open(newline="") as handle:
        pilot = list(csv.DictReader(handle))
    validation = [row for row in pilot if row["role"] == "pilot_validation"]
    if len(validation) != 100 or len({row["source_group"] for row in validation}) != 100:
        raise RuntimeError("frozen Rain validation contract changed")
    validation_groups = {row["source_group"] for row in validation}

    with SOURCE.open(newline="") as handle:
        source_rows = [
            row for row in csv.DictReader(handle)
            if row["category"] == "10Rain" and row["split"] == "train"
            and row["source_group"] not in validation_groups
        ]
    if not source_rows:
        raise RuntimeError("no source-disjoint Rain training rows")
    with ThreadPoolExecutor(max_workers=32) as pool:
        training = list(pool.map(crop_row, source_rows))

    validation_rows = []
    for row in validation:
        item = {key: row[key] for key in FIELDS}
        item["role"] = "direct_endpoint_validation"
        validation_rows.append(item)
    rows = training + validation_rows
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "schema_version": 1,
        "status": "frozen_foundir_rain_direct_endpoint_distillation_v1",
        "source_manifest": str(SOURCE.relative_to(ROOT)),
        "source_manifest_sha256": SOURCE_SHA,
        "validation_manifest": str(PILOT.relative_to(ROOT)),
        "validation_manifest_sha256": sha256(PILOT),
        "frozen_manifest": str(OUTPUT.relative_to(ROOT)),
        "frozen_manifest_sha256": sha256(OUTPUT),
        "train_crop_size": TRAIN_CROP,
        "validation_crop_size": 512,
        "train_records": len(training),
        "train_source_groups": len({row["source_group"] for row in training}),
        "validation_records": len(validation_rows),
        "validation_source_groups": len(validation_groups),
        "excluded_validation_source_groups": len(validation_groups),
        "protected_foundir_test_accessed": False,
        "sealed_internal_accessed": False,
    }
    METADATA.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

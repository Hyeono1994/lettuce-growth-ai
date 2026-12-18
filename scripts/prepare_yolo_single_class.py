"""Prepare a single-class (0: lettuce) YOLO-Seg dataset with strict date-group and season splits.

Read-only with respect to the source dataset (e.g. D:/dev/lettuce_yolo_seg_clean).
- Merges original class IDs (0, 1, 2) into single class 0 (lettuce).
- Splits 1st season into train/val by capture-date groups (no date overlap).
- Keeps 2nd season strictly isolated in holdout test (never in train/val).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VALID_SOURCE_CLASSES = {"0", "1", "2"}
FILENAME_RE = re.compile(r"^(?P<bed>bed\d+)_(?P<date>\d{8})_(?P<time>\d{6})_(?P<camera>cam\d+)$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_capture_date(image_stem: str) -> str:
    match = FILENAME_RE.fullmatch(image_stem)
    if not match:
        raise ValueError(f"unexpected filename format (cannot parse capture date): {image_stem}")
    return datetime.strptime(match["date"], "%Y%m%d").date().isoformat()


def detect_season(rel_posix: str) -> str:
    seasons = {part for part in PurePosixPath(rel_posix).parts if part in {"1st", "2nd"}}
    if len(seasons) != 1:
        raise ValueError(f"expected exactly one season token (1st/2nd) in path: {rel_posix}")
    return next(iter(seasons))


def convert_label_to_single_class(text: str) -> tuple[str, int, Counter]:
    """Rewrite YOLO segmentation rows so all classes (0, 1, 2) map to class 0 (lettuce)."""
    out_lines: list[str] = []
    source_counts: Counter = Counter()
    for line_no, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        fields = stripped.split()
        cls_token = fields[0]
        if cls_token not in VALID_SOURCE_CLASSES:
            raise ValueError(f"line {line_no}: unexpected source class id {cls_token!r}")
        coord_count = len(fields) - 1
        if coord_count < 6 or coord_count % 2 != 0:
            raise ValueError(f"line {line_no}: polygon requires >=3 (x, y) pairs")
        source_counts[cls_token] += 1
        out_lines.append("0 " + " ".join(fields[1:]))
    converted = ("\n".join(out_lines) + "\n") if out_lines else ""
    return converted, len(out_lines), source_counts


def split_first_season_by_date(
    records: list[dict], val_ratio: float = 0.2
) -> tuple[list[dict], list[dict], list[str], list[str]]:
    """Split 1st-season records into train/val strictly by capture-date groups."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")
    if any(r["season"] != "1st" for r in records):
        raise ValueError("only 1st-season records are allowed in train/val split; 2nd season is holdout test only")
    unique_dates = sorted({r["capture_date"] for r in records})
    if len(unique_dates) < 2:
        raise ValueError("at least two distinct capture dates are required for date-group train/val split")
    val_count = max(1, min(len(unique_dates) - 1, round(len(unique_dates) * val_ratio)))
    # Deterministic evenly spaced indices across the sorted dates (covers early/mid/late dates).
    step = len(unique_dates) / val_count
    val_indices = {min(len(unique_dates) - 1, int((i + 0.5) * step)) for i in range(val_count)}
    val_dates = sorted(unique_dates[i] for i in val_indices)
    val_date_set = set(val_dates)
    train_dates = sorted(d for d in unique_dates if d not in val_date_set)
    if set(train_dates) & val_date_set:
        raise ValueError("date overlap detected between train and val")
    train_records = [r for r in records if r["capture_date"] not in val_date_set]
    val_records = [r for r in records if r["capture_date"] in val_date_set]
    return train_records, val_records, train_dates, val_dates


def scan_source_dataset(source_root: Path) -> list[dict]:
    """Read-only scan of YOLO-Seg source images and labels."""
    root = Path(source_root).resolve()
    images_root = root / "images"
    labels_root = root / "labels"
    if not images_root.is_dir() or not labels_root.is_dir():
        raise ValueError(f"source must contain images/ and labels/ directories: {root}")

    images: dict[str, Path] = {}
    for path in sorted(images_root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            rel_no_ext = path.relative_to(images_root).with_suffix("").as_posix()
            if rel_no_ext in images:
                raise ValueError(f"duplicate image stem for different extensions: {rel_no_ext}")
            images[rel_no_ext] = path

    labels: dict[str, Path] = {}
    for path in sorted(labels_root.rglob("*.txt")):
        if path.is_file():
            rel_no_ext = path.relative_to(labels_root).with_suffix("").as_posix()
            labels[rel_no_ext] = path

    if not images or set(images) != set(labels):
        missing_lbl = len(set(images) - set(labels))
        orphan_lbl = len(set(labels) - set(images))
        raise ValueError(f"image/label mismatch: missing_labels={missing_lbl}, orphan_labels={orphan_lbl}")

    records: list[dict] = []
    for key in sorted(images):
        img_path = images[key]
        lbl_path = labels[key]
        season = detect_season(key)
        capture_date = extract_capture_date(img_path.stem)
        records.append({
            "key": key,
            "season": season,
            "capture_date": capture_date,
            "image_path": img_path,
            "label_path": lbl_path,
            "sha256": sha256_file(img_path),
        })
    return records


def _place_image(src: Path, dst: Path, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def prepare_dataset(
    source_root: str | Path,
    out_dir: str | Path,
    val_ratio: float = 0.2,
    link_mode: str = "copy",
    overwrite: bool = False,
) -> dict:
    """Build single-class YOLO-Seg dataset under out_dir without modifying source_root."""
    if link_mode not in {"copy", "hardlink"}:
        raise ValueError("link_mode must be 'copy' or 'hardlink'")
    source = Path(source_root).resolve()
    out = Path(out_dir).resolve()
    if out == source or source in out.parents:
        raise ValueError("out_dir must be separate from source_root")
    if out.exists():
        if not overwrite:
            raise ValueError(f"output directory already exists (use --overwrite to rebuild): {out}")
        shutil.rmtree(out)

    records = scan_source_dataset(source)
    first_season = [r for r in records if r["season"] == "1st"]
    second_season = [r for r in records if r["season"] == "2nd"]
    if not first_season:
        raise ValueError("no 1st-season records found")

    # Verify zero exact-image overlap between 1st and 2nd seasons.
    overlap_hashes = {r["sha256"] for r in first_season} & {r["sha256"] for r in second_season}
    if overlap_hashes:
        raise ValueError(f"duplicate image hashes across 1st and 2nd seasons: {len(overlap_hashes)}")

    train_rows, val_rows, train_dates, val_dates = split_first_season_by_date(first_season, val_ratio=val_ratio)
    test_rows = second_season
    test_dates = sorted({r["capture_date"] for r in test_rows})

    splits = {"train": train_rows, "val": val_rows, "test": test_rows}
    if any(r["season"] != "1st" for r in train_rows + val_rows):
        raise ValueError("2nd season leaked into train/val")
    if any(r["season"] != "2nd" for r in test_rows):
        raise ValueError("non-2nd season found in holdout test")

    out.mkdir(parents=True, exist_ok=True)
    split_stats: dict[str, dict] = {}
    total_source_class_counts: Counter = Counter()

    for split_name, rows in splits.items():
        polygon_total = 0
        split_class_counts: Counter = Counter()
        for row in rows:
            rel_dir = Path(row["season"]) / row["capture_date"]
            dst_img = out / "images" / split_name / rel_dir / row["image_path"].name
            dst_lbl = out / "labels" / split_name / rel_dir / f"{row['image_path'].stem}.txt"
            _place_image(row["image_path"], dst_img, link_mode=link_mode)
            raw_text = row["label_path"].read_text(encoding="utf-8-sig")
            converted, n_poly, cls_counts = convert_label_to_single_class(raw_text)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.write_text(converted, encoding="utf-8", newline="\n")
            polygon_total += n_poly
            split_class_counts.update(cls_counts)
            total_source_class_counts.update(cls_counts)
        split_stats[split_name] = {
            "images": len(rows),
            "polygons": polygon_total,
            "source_class_counts_before_merge": dict(sorted(split_class_counts.items())),
            "seasons": sorted({r["season"] for r in rows}),
        }

    yaml_text = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: lettuce\n"
    )
    (out / "data.yaml").write_text(yaml_text, encoding="utf-8", newline="\n")

    summary = {
        "schema_version": "1.0",
        "single_class_only": True,
        "names": {"0": "lettuce"},
        "link_mode": link_mode,
        "val_ratio": val_ratio,
        "splits": split_stats,
        "dates": {
            "train": train_dates,
            "val": val_dates,
            "test": test_dates,
        },
        "integrity": {
            "train_val_date_overlap": len(set(train_dates) & set(val_dates)),
            "second_season_in_train_or_val": False,
            "first_second_hash_overlap": 0,
            "source_modified": False,
            "source_class_counts_before_merge": dict(sorted(total_source_class_counts.items())),
        },
        "notes": [
            "All original classes (0:VG, 1:HI, 2:HE) were merged into 0:lettuce.",
            "1st season is split into train/val by capture-date groups (no date overlap).",
            "2nd season is reserved exclusively for holdout test and never used for training or validation.",
        ],
    }
    (out / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="D:/dev/lettuce_yolo_seg_clean",
        help="Read-only source YOLO-Seg directory (default: D:/dev/lettuce_yolo_seg_clean)",
    )
    parser.add_argument(
        "--out",
        default="data/yolo_single_class",
        help="Target output directory inside workspace (default: data/yolo_single_class)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of 1st-season dates for val")
    parser.add_argument(
        "--link-mode",
        choices=["copy", "hardlink"],
        default="copy",
        help="copy (default, fully isolated) or hardlink",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output directory")
    args = parser.parse_args()
    summary = prepare_dataset(
        source_root=args.source,
        out_dir=args.out,
        val_ratio=args.val_ratio,
        link_mode=args.link_mode,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary["splits"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["integrity"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

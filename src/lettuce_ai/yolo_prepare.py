"""Pilot-only YOLO polygon conversion. Never infer lost CVAT instance identities."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import CLASSES, NAME, write_json
from .yolo_audit import ExportReader, class_names, polygon_rows


def roi_rle(points, width, height):
    """Rasterize polygon in its ROI and encode full-image column-major RLE."""
    xy = np.floor(np.asarray(points) * [width, height]).astype(np.int64)
    xy = np.clip(xy, [0, 0], [width - 1, height - 1])
    left, top = xy.min(axis=0)
    right, bottom = xy.max(axis=0) + 1
    image = Image.new("L", (int(right - left), int(bottom - top)))
    ImageDraw.Draw(image).polygon([tuple(map(int, p)) for p in xy - [left, top]], fill=1)
    mask = np.asarray(image)
    local = np.flatnonzero(mask.flatten(order="F"))
    if not local.size:
        raise ValueError("empty rasterized polygon")
    global_pixels = (local // mask.shape[0] + left) * height + local % mask.shape[0] + top
    breaks = np.diff(global_pixels) != 1
    starts = global_pixels[np.r_[True, breaks]]
    ends = global_pixels[np.r_[breaks, True]] + 1
    gaps = np.r_[starts[0], starts[1:] - ends[:-1]]
    counts = np.column_stack((gaps, ends - starts)).flatten().tolist()
    if ends[-1] < width * height:
        counts.append(int(width * height - ends[-1]))
    yy, xx = np.where(mask)
    bbox = [int(xx.min() + left), int(yy.min() + top), int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)]
    return {"size": [height, width], "counts": counts}, int(local.size), bbox


def prepare_pilot(export, audit_path, out_dir):
    report = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    if report["issues"] or report["duplicate_image_hash_groups"]:
        raise ValueError("fix audit issues and duplicate images before pilot conversion")
    out = Path(out_dir)
    if out.exists():
        raise ValueError("choose a new dataset version directory")
    reader = ExportReader(export)
    bundles = {}
    try:
        yaml_file = next(p for p in reader.members if Path(p).name in {"data.yaml", "dataset.yaml"})
        names = class_names(reader.read(yaml_file))
        for season in ("1st", "2nd"):
            coco = {"images": [], "annotations": [], "categories": [{"id": v, "name": k} for k, v in CLASSES.items()]}
            records, hashes = [], []
            subset = [r for r in report["records"] if r["season_id_from_path"] == season]
            for index, row in enumerate(subset, 1):
                payload = reader.read(row["label_member"])
                check = polygon_rows(payload, names, row["width"], row["height"])
                if check["errors"] or check["row_count"] != row["row_count"] or check["valid_stage_counts"] != row["valid_stage_counts"]:
                    raise ValueError("labels differ from audited structure")
                match = NAME.fullmatch(row["image_id"])
                if not match or not row["sha256"]:
                    raise ValueError("verified filename and image hash required")
                stamp = datetime.strptime(match["date"] + match["time"], "%Y%m%d%H%M%S")
                image_id = index
                coco["images"].append({"id": image_id, "file_name": row["image_member"], "width": row["width"], "height": row["height"]})
                counts = Counter()
                for line in payload.decode("utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    fields = line.split()
                    stage = names[int(fields[0])]
                    points = np.array(list(map(float, fields[1:]))).reshape(-1, 2)
                    rle, area, bbox = roi_rle(points, row["width"], row["height"])
                    coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": image_id,
                                                "category_id": CLASSES[stage], "segmentation": rle,
                                                "area": area, "bbox": bbox, "iscrowd": 0})
                    counts[stage] += 1
                hashes.append([row["label_member"], hashlib.sha256(payload).hexdigest()])
                records.append({"image_id": row["image_id"], "season_id": season, "relative_path": row["image_member"],
                                "captured_at": stamp.isoformat(), "capture_date": stamp.date().isoformat(),
                                "bed_id": match["bed"], "camera_id": match["camera"], "width": row["width"],
                                "height": row["height"], "sha256": row["sha256"], "folder_stage_hint": None,
                                "annotation_complete": False, "pilot_annotation_included": True,
                                "leakage_group_id": f"{season}:{match['bed']}", "stage_counts": dict(counts),
                                "coco_image_id": image_id, "age_basis": None, "age_days": None})
                if index % 200 == 0:
                    print(f"Converted {season}: {index}/{len(subset)}", flush=True)
            if not records:
                raise ValueError(f"no {season} records")
            manifest = {"schema_version": "1.0", "images": records, "pilot_only": True,
                        "instance_semantics": "one YOLO polygon row; disconnected CVAT components not reconciled",
                        "export_sha256": hashlib.sha256(json.dumps(hashes).encode()).hexdigest(),
                        "export_hash_scope": "ordered label paths and content hashes in this season",
                        "coco_sha256": hashlib.sha256(json.dumps(coco, ensure_ascii=False, indent=2).encode("utf-8")).hexdigest()}
            write_json(out / season / "coco.json", coco)
            write_json(out / season / "manifest.json", manifest)
            bundles[season] = {"images": len(records), "polygon_instances": len(coco["annotations"])}
        write_json(out / "pilot-limitations.json", {"user_authorized_preliminary_yolo_training": True,
                                                    "fixed_bed_identity_confirmed_by_user": True,
                                                    "formal_instance_identity_verified": False,
                                                    "full_annotation_completeness_reviewed": False,
                                                    "summaries": bundles})
        return bundles
    finally:
        reader.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", required=True)
    p.add_argument("--audit", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    print(json.dumps(prepare_pilot(args.export, args.audit, args.out_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()

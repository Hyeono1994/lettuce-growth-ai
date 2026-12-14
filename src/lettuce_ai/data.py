"""Read-only source inspection, CVAT mask conversion, and strict split creation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

CLASSES = {"VG": 1, "HI": 2, "HE": 3}
NAME = re.compile(r"^(?P<bed>bed\d+)_(?P<date>\d{8})_(?P<time>\d{6})_(?P<camera>cam\d+)$")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def inside(root, relative):
    root = Path(root).resolve()
    normalized = relative.replace("\\", "/")
    p = PurePosixPath(normalized)
    if p.is_absolute() or ".." in p.parts or ":" in normalized:
        raise ValueError("unsafe relative image path")
    target = (root / normalized).resolve()
    if not target.is_relative_to(root):
        raise ValueError("image path escapes source root")
    return target


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory(metadata, root, season):
    rows, issues, seen = [], [], set()
    for raw in read_csv(metadata):
        image_id = raw.get("image_id", "")
        try:
            if not image_id or image_id in seen:
                raise ValueError("missing/duplicate image_id")
            seen.add(image_id)
            match = NAME.fullmatch(Path(raw["file_name"]).stem)
            if not match or image_id != Path(raw["file_name"]).stem:
                raise ValueError("filename/image_id mismatch")
            stamp = datetime.strptime(match["date"] + match["time"], "%Y%m%d%H%M%S")
            if raw.get("date") != stamp.date().isoformat():
                raise ValueError("metadata/filename date mismatch")
            if raw.get("bed_id") != match["bed"] or raw.get("camera_id") != match["camera"]:
                raise ValueError("metadata/filename bed or camera mismatch")
            if raw.get("season_id") != season:
                raise ValueError("metadata season differs from requested season")
            source = inside(root, raw["image_path"])
            if source.name != raw["file_name"]:
                raise ValueError("image_path/file_name mismatch")
            with Image.open(source) as im:
                width, height = im.size
                im.verify()
            rows.append({"image_id": image_id, "season_id": season,
                         "relative_path": raw["image_path"].replace("\\", "/"),
                         "captured_at": stamp.isoformat(), "capture_date": stamp.date().isoformat(),
                         "bed_id": match["bed"], "camera_id": match["camera"],
                         "width": width, "height": height, "sha256": digest(source),
                         "folder_stage_hint": raw.get("growth_stage"),
                         "annotation_complete": False, "leakage_group_id": None,
                         "age_basis": None, "age_days": None})
        except (KeyError, ValueError, OSError, Image.DecompressionBombError) as exc:
            issues.append({"image_id": image_id, "error": str(exc)})
    counts = Counter(r["sha256"] for r in rows)
    return {"schema_version": "1.0", "season_id": season, "images": rows,
            "issues": issues, "duplicate_hashes": [h for h, n in counts.items() if n > 1],
            "source_rows": len(rows) + len(issues)}


def xml_bytes(path):
    path = Path(path)
    limit = 100 * 1024 * 1024
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [i for i in z.infolist() if Path(i.filename).name == "annotations.xml"]
            if len(names) != 1 or names[0].file_size > limit:
                raise ValueError("ZIP must contain exactly one annotations.xml under 100 MiB")
            payload = z.read(names[0])
    else:
        if path.stat().st_size > limit:
            raise ValueError("XML exceeds 100 MiB")
        payload = path.read_bytes()
    # CVAT uses UTF-8; reject UTF-16/32 and DTD/entities before stdlib parsing.
    if b"\x00" in payload or b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise ValueError("Only UTF-8 CVAT XML without DTD/entities is accepted")
    return payload


def shape_mask(shape, width, height):
    if shape.tag == "mask":
        left, top, w, h = (int(shape.attrib[k]) for k in ("left", "top", "width", "height"))
        if w <= 0 or h <= 0 or left < 0 or top < 0 or left + w > width or top + h > height:
            raise ValueError("mask bounds outside image")
        runs = [int(v.strip()) for v in shape.attrib["rle"].split(",")]
        if any(v < 0 for v in runs) or sum(runs) != w * h:
            raise ValueError("invalid CVAT RLE size")
        flat = np.zeros(w * h, dtype=np.uint8)
        offset = 0
        for i, count in enumerate(runs):
            if i % 2:
                flat[offset:offset + count] = 1
            offset += count
        result = np.zeros((height, width), dtype=np.uint8)
        result[top:top + h, left:left + w] = flat.reshape(h, w)
    elif shape.tag == "polygon":
        points = [tuple(map(float, p.split(","))) for p in shape.attrib["points"].split(";")]
        if len(points) < 3 or any(len(p) != 2 or not all(np.isfinite(p)) or
                                  not (0 <= p[0] < width and 0 <= p[1] < height) for p in points):
            raise ValueError("invalid polygon points")
        im = Image.new("L", (width, height))
        ImageDraw.Draw(im).polygon(points, fill=1)
        result = np.asarray(im)
    else:
        raise ValueError(f"unsupported shape {shape.tag}; masks/polygons required")
    if not result.any():
        raise ValueError("empty instance mask")
    return result


def coco_rle(mask):
    flat = mask.flatten(order="F")
    changes = np.flatnonzero(np.diff(flat.astype(np.int8))) + 1
    counts = np.diff(np.concatenate(([0], changes, [len(flat)]))).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"size": list(mask.shape), "counts": counts}


def prepare(export, inventory_path, reviewed_csv):
    inv = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    if inv["issues"]:
        raise ValueError("fix inventory issues before conversion")
    review_rows = read_csv(reviewed_csv)
    reviewed = {}
    for row in review_rows:
        key = row["image_id"]
        if key in reviewed:
            raise ValueError("duplicate image_id in review CSV")
        reviewed[key] = row
    source = {r["image_id"]: r for r in inv["images"]}
    tree = ET.fromstring(xml_bytes(export))
    if tree.tag != "annotations" or tree.findall("track"):
        raise ValueError("CVAT for images XML required; video tracks are not supported")
    images, annotations, manifest, issues, seen, skipped = [], [], [], [], set(), []
    for node in tree.findall("image"):
        key = PurePosixPath(node.attrib["name"].replace("\\", "/")).stem
        try:
            if key in seen:
                raise ValueError("duplicate image name in export")
            seen.add(key)
            row = source[key].copy()
            width, height = int(node.attrib["width"]), int(node.attrib["height"])
            if (width, height) != (row["width"], row["height"]):
                raise ValueError("export/source image dimensions differ")
            groups = {}
            for index, shape in enumerate(node):
                if shape.tag == "tag":
                    raise ValueError("image-level tags cannot be instance labels")
                label = shape.attrib.get("label")
                if label not in CLASSES:
                    raise ValueError(f"unknown instance label {label!r}; use exact VG/HI/HE")
                mask = shape_mask(shape, width, height)
                group = shape.attrib.get("group_id", "0")
                gid = ("shape", str(index)) if group in ("", "0") else ("group", group)
                if gid in groups:
                    if groups[gid][0] != label:
                        raise ValueError("one instance group has conflicting stages")
                    groups[gid] = (label, groups[gid][1] | mask)
                else:
                    groups[gid] = (label, mask)
            review = reviewed.get(key, {})
            if review.get("annotation_complete", "").lower() != "true":
                skipped.append(key)
                continue
            if not groups and review.get("empty_confirmed", "").lower() != "true":
                raise ValueError("empty image requires explicit empty_confirmed=true")
            mask_hashes = [hashlib.sha256(mask.tobytes()).hexdigest() for _, mask in groups.values()]
            if len(set(mask_hashes)) != len(mask_hashes):
                raise ValueError("identical masks assigned to different instances")
            row["annotation_complete"] = True
            row["leakage_group_id"] = review.get("leakage_group_id") or None
            row["stage_counts"] = dict(Counter(label for label, _ in groups.values()))
            image_num = len(images) + 1
            images.append({"id": image_num, "file_name": row["relative_path"],
                           "width": width, "height": height})
            row["coco_image_id"] = image_num
            manifest.append(row)
            for label, mask in groups.values():
                yy, xx = np.where(mask)
                annotations.append({"id": len(annotations) + 1, "image_id": image_num,
                                    "category_id": CLASSES[label], "segmentation": coco_rle(mask),
                                    "area": int(mask.sum()), "iscrowd": 0,
                                    "bbox": [int(xx.min()), int(yy.min()),
                                             int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)]})
        except (KeyError, ValueError) as exc:
            issues.append({"image_id": key, "error": str(exc)})
    if not seen:
        issues.append({"error": "no image annotations in export"})
    if not manifest:
        issues.append({"error": "no reviewed complete images available"})
    missing = sorted(source.keys() - seen)
    coco = {"images": images, "annotations": annotations,
            "categories": [{"id": v, "name": k} for k, v in CLASSES.items()]}
    coco_sha256 = hashlib.sha256(json.dumps(coco, ensure_ascii=False, indent=2).encode("utf-8")).hexdigest()
    return (coco,
            {"schema_version": "1.0", "export_sha256": digest(Path(export)),
             "review_sha256": digest(Path(reviewed_csv)), "coco_sha256": coco_sha256, "images": manifest},
            {"issues": issues, "inventory_images_not_in_export": missing,
             "excluded_unreviewed_images": skipped,
             "accepted_images": len(images), "accepted_instances": len(annotations),
             "note": "missing images are excluded; no automatic negative labels"})


def split(manifests, config):
    policy = config["split"]
    if not policy["group_identity_confirmed"]:
        raise ValueError("confirm physical leakage group identity before splitting")
    val_dates = {date.fromisoformat(d) for d in policy["validation_dates"]}
    gap = int(policy["gap_days"])
    if gap < 1:
        raise ValueError("gap_days must be >= 1")
    val_groups = set(policy["validation_groups"])
    if not val_groups or not val_dates or policy["train_season"] == policy["external_test_season"]:
        raise ValueError("validation dates/groups and different test season required")
    result = {"train": [], "val": [], "test": [], "excluded": []}
    seen = set()
    for manifest in manifests:
        for r in manifest["images"]:
            key = (r["season_id"], r["image_id"])
            if key in seen:
                raise ValueError("duplicate season/image key across manifests")
            seen.add(key)
            pilot_included = policy.get("pilot") is True and r.get("pilot_annotation_included") is True
            if (not r["annotation_complete"] and not pilot_included) or not r.get("leakage_group_id"):
                raise ValueError("complete annotations and reviewed leakage groups required")
            target = "excluded"
            if r["leakage_group_id"] in policy.get("excluded_groups", []):
                pass
            elif r["season_id"] == policy["external_test_season"]:
                target = "test"
            elif r["season_id"] == policy["train_season"]:
                d = date.fromisoformat(r["capture_date"])
                if r["leakage_group_id"] in val_groups and d in val_dates:
                    target = "val"
                elif r["leakage_group_id"] not in val_groups and all(abs((d - v).days) > gap for v in val_dates):
                    target = "train"
            result[target].append(r)
    for name in ("train", "val", "test"):
        if not result[name]:
            raise ValueError(f"empty {name} split; revise collection/split plan")
        coverage = {s for r in result[name] for s, n in r.get("stage_counts", {}).items() if n}
        if name != "test" and coverage != set(CLASSES):
            raise ValueError(f"{name} missing stages {set(CLASSES) - coverage}; cannot declare full-stage benchmark")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for field in ("sha256", "leakage_group_id"):
            if {r[field] for r in result[a]} & {r[field] for r in result[b]}:
                raise ValueError(f"cross-split {field} leakage between {a} and {b}")
    result["policy"] = policy
    result["status"] = "provisional_until_near_duplicate_and_camera_overlap_review"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inventory")
    for arg in ("metadata", "root", "season", "out"):
        p.add_argument("--" + arg, required=True)
    p = sub.add_parser("prepare")
    for arg in ("export", "inventory", "reviewed-csv", "out-dir"):
        p.add_argument("--" + arg, required=True)
    p = sub.add_parser("review-template")
    p.add_argument("--inventory", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("split")
    p.add_argument("--manifest", action="append", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        if args.command == "review-template":
            path = Path(args.out)
            if path.exists():
                raise ValueError("review file exists; choose a new path")
            path.parent.mkdir(parents=True, exist_ok=True)
            inv = json.loads(Path(args.inventory).read_text(encoding="utf-8"))
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["image_id", "annotation_complete", "empty_confirmed", "leakage_group_id"])
                writer.writeheader()
                for row in inv["images"]:
                    writer.writerow({"image_id": row["image_id"], "annotation_complete": "false", "empty_confirmed": "false", "leakage_group_id": ""})
            print("Created review template; no image is approved automatically")
            return 0
        if args.command == "inventory":
            report = inventory(args.metadata, args.root, args.season)
            write_json(args.out, report)
            print(json.dumps({"images": len(report["images"]), "issues": len(report["issues"]),
                              "duplicate_hashes": len(report["duplicate_hashes"])}))
            return 2 if report["issues"] else 0
        if args.command == "prepare":
            out = Path(args.out_dir)
            if any((out / n).exists() for n in ("coco.json", "manifest.json")):
                raise ValueError("output already exists; choose a fresh version directory")
            coco, manifest, report = prepare(args.export, args.inventory, args.reviewed_csv)
            write_json(out / "inspection.json", report)
            if report["issues"]:
                print(f"CVAT review failed: {len(report['issues'])} issues", file=sys.stderr)
                return 2
            write_json(out / "coco.json", coco)
            write_json(out / "manifest.json", manifest)
            print(f"Prepared {len(manifest['images'])} images; age labels remain null")
            return 0
        result = split([json.loads(Path(p).read_text(encoding="utf-8")) for p in args.manifest],
                       json.loads(Path(args.config).read_text(encoding="utf-8")))
        write_json(args.out, result)
        print({k: len(result[k]) for k in ("train", "val", "test", "excluded")})
        return 0
    except (OSError, ValueError, KeyError, ET.ParseError, zipfile.BadZipFile) as exc:
        print(f"Data preparation stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

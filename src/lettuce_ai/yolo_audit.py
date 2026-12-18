"""Read-only audit of a CVAT Ultralytics YOLO segmentation directory or ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import yaml
from PIL import Image

from .data import CLASSES, NAME, inside, write_json


class ExportReader:
    def __init__(self, path):
        self.path = Path(path)
        self.zip = None
        self.members = {}
        if self.path.is_dir():
            entries = [(p.relative_to(self.path).as_posix(), p) for p in self.path.rglob("*") if p.is_file()]
        elif zipfile.is_zipfile(self.path):
            self.zip = zipfile.ZipFile(self.path)
            entries = [(item.filename, item) for item in self.zip.infolist() if not item.is_dir()]
        else:
            raise ValueError("export must be an existing directory or ZIP")
        folded = set()
        for name, item in entries:
            name = name.replace("\\", "/")
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or ":" in name:
                self.close()
                raise ValueError("unsafe archive member path")
            if name.casefold() in folded:
                self.close()
                raise ValueError("duplicate/case-conflicting export member")
            folded.add(name.casefold())
            self.members[name] = item

    def open(self, name):
        if self.zip:
            return self.zip.open(self.members[name])
        return inside(self.path, name).open("rb")

    def read(self, name, limit=16 * 1024 * 1024):
        with self.open(name) as stream:
            value = stream.read(limit + 1)
        if len(value) > limit:
            raise ValueError("annotation/config entry exceeds size limit")
        return value

    def close(self):
        if self.zip:
            self.zip.close()


def class_names(payload):
    config = yaml.safe_load(payload.decode("utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml must be a mapping")
    names = config.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or any(type(k) is not int for k in names):
        raise ValueError("integer names keys or a class-name list required")
    if set(names) != set(range(len(names))) or set(names.values()) != set(CLASSES) or len(names) != 3:
        raise ValueError("exactly three contiguous YOLO classes named VG, HI, HE required")
    if "nc" in config and config["nc"] != len(names):
        raise ValueError("nc and names count differ")
    # Dataset paths, download commands, and arbitrary YAML fields are never executed.
    return names


def polygon_rows(payload, names, width, height):
    counts, errors, areas, fingerprints = Counter(), [], [], set()
    duplicate_rows = 0
    rows = payload.decode("utf-8-sig").splitlines()
    nonempty = [(i, line.split()) for i, line in enumerate(rows, 1) if line.strip()]
    for line_num, fields in nonempty:
        try:
            if not fields[0].isascii() or not fields[0].isdigit() or int(fields[0]) not in names:
                raise ValueError("unknown/non-integer class id")
            stage = names[int(fields[0])]
            if len(fields) < 7 or (len(fields) - 1) % 2:
                raise ValueError("segmentation polygon requires at least three x,y pairs")
            points = np.array([float(v) for v in fields[1:]], dtype=np.float64).reshape(-1, 2)
            if not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
                raise ValueError("polygon coordinates must be finite and in [0,1]")
            if len(points) > 1 and np.array_equal(points[0], points[-1]):
                points = points[:-1]
            if len(set(map(tuple, points))) < 3:
                raise ValueError("polygon has fewer than three distinct vertices")
            area = abs(float(np.dot(points[:, 0], np.roll(points[:, 1], 1)) -
                             np.dot(points[:, 1], np.roll(points[:, 0], 1)))) * width * height / 2
            if area <= 1e-9:
                raise ValueError("zero polygon area")
            tuples = [tuple(v) for v in np.round(points, 12)]
            candidates = []
            for ordering in (tuples, list(reversed(tuples))):
                lowest = min(ordering)
                candidates.extend(tuple(ordering[k:] + ordering[:k]) for k, v in enumerate(ordering) if v == lowest)
            # Geometry, regardless of class and polygon start vertex/direction.
            fingerprint = min(candidates)
            if fingerprint in fingerprints:
                duplicate_rows += 1
                raise ValueError("identical polygon geometry assigned more than once")
            fingerprints.add(fingerprint)
            counts[stage] += 1
            areas.append(area)
        except (ValueError, OverflowError) as exc:
            errors.append({"line": line_num, "error": str(exc)})
    return {"row_count": len(nonempty), "valid_stage_counts": dict(counts), "errors": errors,
            "small_polygon_count_lt_500px": sum(a < 500 for a in areas),
            "duplicate_polygon_rows": duplicate_rows, "min_polygon_area_px": min(areas) if areas else None}


def audit(path, metadata_inventory=None, hash_images=True):
    reader = ExportReader(path)
    try:
        configs = [p for p in reader.members if PurePosixPath(p).name in {"data.yaml", "dataset.yaml"}]
        if len(configs) != 1:
            raise ValueError("exactly one data.yaml/dataset.yaml required")
        names = class_names(reader.read(configs[0], 1024 * 1024))
        prefix = str(PurePosixPath(configs[0]).parent)
        prefix = "" if prefix == "." else prefix + "/"
        images, labels, issues = {}, {}, []
        extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        for name in sorted(reader.members):
            if name.startswith(prefix + "images/") and PurePosixPath(name).suffix.lower() in extensions:
                key = str(PurePosixPath(name[len(prefix + "images/"):]).with_suffix(""))
                if key in images:
                    issues.append({"image_key": key, "error": "multiple image extensions for one label key"})
                images[key] = name
            elif name.startswith(prefix + "labels/") and name.endswith(".txt"):
                key = name[len(prefix + "labels/"):-4]
                labels[key] = name
        missing = sorted(images.keys() - labels.keys())
        orphan = sorted(labels.keys() - images.keys())
        issues.extend({"image_key": key, "error": "label file missing; not an automatic negative"} for key in missing)
        issues.extend({"image_key": key, "error": "label has no matching image"} for key in orphan)
        if not images or not labels:
            issues.append({"error": "export must contain images and label files for audit"})
        records, summaries = [], defaultdict(lambda: {"images": 0, "polygon_rows": 0, "valid_stage_counts": Counter(),
                                                     "images_with_stage": Counter(), "empty_label_files": 0,
                                                     "small_polygon_count_lt_500px": 0, "image_sizes": Counter()})
        hashes = defaultdict(list)
        for number, key in enumerate(sorted(images.keys() & labels.keys()), 1):
            parts = PurePosixPath(key).parts
            seasons = {p for p in parts if p in {"1st", "2nd"}}
            season = next(iter(seasons)) if len(seasons) == 1 else "unresolved"
            try:
                with reader.open(images[key]) as stream:
                    with Image.open(stream) as image:
                        width, height = image.size
                parsed = polygon_rows(reader.read(labels[key]), names, width, height)
                image_hash = None
                if hash_images:
                    h = hashlib.sha256()
                    with reader.open(images[key]) as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            h.update(block)
                    image_hash = h.hexdigest()
                    hashes[image_hash].append(key)
                image_id = PurePosixPath(key).name
                match = NAME.fullmatch(image_id)
                record = {"image_key": key, "image_id": image_id, "season_id_from_path": season,
                          "image_member": images[key], "label_member": labels[key],
                          "width": width, "height": height, "sha256": image_hash,
                          "annotation_complete": None, "leakage_group_id": None,
                          "age_basis": None, "age_days": None, **parsed}
                if match:
                    record.update({"bed_id": match["bed"], "capture_date_token": match["date"], "camera_id": match["camera"]})
                records.append(record)
                summary = summaries[season]
                summary["images"] += 1
                summary["polygon_rows"] += parsed["row_count"]
                summary["valid_stage_counts"].update(parsed["valid_stage_counts"])
                summary["images_with_stage"].update(parsed["valid_stage_counts"].keys())
                summary["empty_label_files"] += parsed["row_count"] == 0
                summary["small_polygon_count_lt_500px"] += parsed["small_polygon_count_lt_500px"]
                summary["image_sizes"][f"{width}x{height}"] += 1
                issues.extend({"image_key": key, **error} for error in parsed["errors"])
            except (ValueError, OSError, UnicodeError) as exc:
                issues.append({"image_key": key, "error": str(exc)})
            if number % 500 == 0:
                print(f"Inspected {number} image/label pairs", flush=True)
        matched = None
        if metadata_inventory:
            prior = json.loads(Path(metadata_inventory).read_text(encoding="utf-8"))
            prior_ids = {r["image_id"] for r in prior["images"]}
            current_ids = {r["image_id"] for r in records if r["season_id_from_path"] == prior["season_id"]}
            matched = {"season_id": prior["season_id"], "metadata_images": len(prior_ids),
                       "matched_ids": len(prior_ids & current_ids),
                       "metadata_images_not_in_export": sorted(prior_ids - current_ids),
                       "export_images_not_in_metadata": sorted(current_ids - prior_ids)}
        return {"schema_version": "1.0", "source_format": "cvat_ultralytics_yolo_segmentation",
                "classes": names, "image_files": len(images), "label_files": len(labels),
                "paired_images": len(records), "polygon_rows": sum(r["row_count"] for r in records),
                "summaries_by_season": dict(summaries), "issues": issues,
                "duplicate_image_hash_groups": [v for v in hashes.values() if len(v) > 1],
                "metadata_match": matched, "records": records,
                "instance_identity_verified": False, "ready_for_training": False,
                "limitations": ["YOLO rows represent exported polygons; disconnected CVAT mask parts may be separate rows",
                                "CVAT original instance count/group identity and completeness require verification",
                                "no self-intersection or full pixel-decoding guarantee from this structural audit"]}
    finally:
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True)
    parser.add_argument("--inventory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-image-hashes", action="store_true")
    args = parser.parse_args()
    try:
        report = audit(args.export, args.inventory, not args.skip_image_hashes)
        write_json(args.out, report)
        print(json.dumps({k: report[k] for k in ("image_files", "label_files", "paired_images", "polygon_rows", "summaries_by_season")}, ensure_ascii=False))
        print(json.dumps({"issues": len(report["issues"]), "duplicate_hash_groups": len(report["duplicate_image_hash_groups"]),
                          "instance_identity_verified": False, "ready_for_training": False}))
        return 2 if report["issues"] else 0
    except (ValueError, OSError, yaml.YAMLError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"YOLO export inspection stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

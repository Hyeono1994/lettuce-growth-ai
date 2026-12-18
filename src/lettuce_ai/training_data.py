"""Validated local-only input bundle for instance-segmentation training."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .data import CLASSES, digest, inside, split


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_identity_notice(dataset_dir):
    """A later identity correction supersedes a historical split review."""
    directory = Path(dataset_dir)
    notice_path = directory/'physical-identity-status.json'
    if notice_path.exists():
        notice = read_json(notice_path)
        if notice.get('manifest_sha256') != digest(directory/'manifest.json'):
            raise ValueError('physical identity notice does not match prepared manifest')
        if notice.get('physical_tray_identity_confirmed') is not True:
            raise ValueError('physical tray identity unresolved; bed-based train/validation protocol is superseded; use an explicit cross-season train-only adapter')


def unverified_stage_label_sources(config):
    """Known date/folder labels must not become biological per-plant ground truth (Fail-Closed)."""
    problems = []
    base = Path(config.get("project_root", ".")).resolve()
    for spec in config["datasets"]:
        coco = Path(spec["coco"])
        if not coco.is_absolute():
            coco = base / coco
        provenance = coco.parent / "stage-label-provenance.json"
        if not provenance.exists():
            problems.append(spec["season_id"])
            continue
        info = read_json(provenance)
        if info.get("individual_growth_stage_verified") is not True:
            problems.append(spec["season_id"])
    return problems


def decode_rle(segmentation, width, height):
    if segmentation.get("size") != [height, width]:
        raise ValueError("COCO RLE dimensions do not match image")
    counts = segmentation.get("counts")
    if not isinstance(counts, list) or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("prepared uncompressed integer COCO RLE required")
    if sum(counts) != width * height:
        raise ValueError("COCO RLE length does not match image")
    flat = np.zeros(width * height, dtype=np.uint8)
    cursor = 0
    for i, n in enumerate(counts):
        if i % 2:
            flat[cursor:cursor + n] = 1
        cursor += n
    return flat.reshape((height, width), order="F")


def rle_statistics(segmentation, width, height):
    counts = np.asarray(segmentation["counts"], dtype=np.int64)
    ends = np.cumsum(counts)[1::2]
    starts = ends - counts[1::2]
    positive = ends > starts
    starts, ends = starts[positive], ends[positive]
    if not len(starts):
        raise ValueError("empty instance in prepared data")
    first_cols, last_cols = starts // height, (ends - 1) // height
    crosses = np.any(first_cols != last_cols)
    ymin = 0 if crosses else int((starts % height).min())
    ymax = height - 1 if crosses else int(((ends - 1) % height).max())
    return [int(first_cols.min()), ymin, int(last_cols.max()) + 1, ymax + 1], int((ends - starts).sum())


def load_bundle(config_path, verify_sources=True):
    config = read_json(config_path)
    base = Path(config.get("project_root", ".")).resolve()

    def local_path(value):
        if not value:
            raise ValueError("local dataset paths and split review must be configured")
        path = Path(value)
        return path.resolve() if path.is_absolute() else (base / path).resolve()

    split_path = local_path(config.get("split_file"))
    split_data = read_json(split_path)
    review = read_json(local_path(config.get("split_review_file")))
    pilot = config.get("experiment_kind") == "pilot"
    required_reviews = ("group_identity_confirmed",) if pilot else (
        "near_duplicate_reviewed", "camera_overlap_reviewed", "group_identity_confirmed")
    if (review.get("split_sha256") != digest(split_path) or
            not review.get("reviewed_by") or not review.get("reviewed_at") or
            any(review.get(k) is not True for k in required_reviews) or
            (pilot and review.get("pilot_authorized") is not True)):
        raise ValueError("split review is incomplete or belongs to another split file")
    sources, manifests = {}, []
    for spec in config["datasets"]:
        season = spec["season_id"]
        if season in sources:
            raise ValueError("duplicate season in dataset configuration")
        check_identity_notice(local_path(spec['manifest']).parent)
        manifest = read_json(local_path(spec["manifest"]))
        if manifest.get("pilot_only") and not pilot:
            raise ValueError("pilot-only annotations cannot be used for a formal training run")
        coco = read_json(local_path(spec["coco"]))
        if manifest.get("coco_sha256") != digest(local_path(spec["coco"])):
            raise ValueError("COCO annotations changed after preparation; redo export review/conversion")
        categories = {c["name"]: c["id"] for c in coco["categories"]}
        if categories != CLASSES:
            raise ValueError("COCO categories must be 1=VG, 2=HI, 3=HE")
        coco_images = {r["id"]: r for r in coco["images"]}
        if len(coco_images) != len(coco["images"]):
            raise ValueError("duplicate COCO image id")
        annotations = {}
        annotation_ids = set()
        for ann in coco["annotations"]:
            if ann["id"] in annotation_ids or ann["image_id"] not in coco_images:
                raise ValueError("duplicate or orphan COCO annotation")
            annotation_ids.add(ann["id"])
            if ann["category_id"] not in CLASSES.values() or ann.get("iscrowd", 0) != 0:
                raise ValueError("unexpected COCO category/crowd annotation")
            annotations.setdefault(ann["image_id"], []).append(ann)
        records = {}
        for r in manifest["images"]:
            if r["season_id"] != season or r["image_id"] in records:
                raise ValueError("manifest season or image identity mismatch")
            image = coco_images[r["coco_image_id"]]
            if (image["file_name"] != r["relative_path"] or image["width"] != r["width"] or
                    image["height"] != r["height"]):
                raise ValueError("manifest/COCO image mismatch")
            stages = {v: k for k, v in CLASSES.items()}
            counts = dict(Counter(stages[a["category_id"]] for a in annotations.get(r["coco_image_id"], [])))
            if counts != r["stage_counts"]:
                raise ValueError("manifest/COCO stage counts mismatch")
            records[r["image_id"]] = r
        if len(records) != len(coco_images):
            raise ValueError("COCO and manifest image sets differ")
        manifests.append(manifest)
        sources[season] = {"root": local_path(spec["root"]), "records": records,
                           "annotations": annotations}
    # Re-run the same group/date/hash/coverage policy instead of trusting split lists.
    recomputed = split(manifests, {"split": split_data["policy"]})
    if split_data["policy"].get("pilot") is True and not pilot:
        raise ValueError("pilot split requires explicit pilot configuration")
    for part in ("train", "val", "test", "excluded"):
        if split_data[part] != recomputed[part]:
            raise ValueError("split file does not match current prepared manifests")
    if verify_sources:
        # External-test images are not opened by this training preflight.
        for r in split_data["train"] + split_data["val"]:
            path = inside(sources[r["season_id"]]["root"], r["relative_path"])
            if digest(path) != r["sha256"]:
                raise ValueError("source image changed after dataset preparation")
    normalized = dict(config)
    normalized["split_file"] = str(split_path)
    normalized["run_dir"] = str(local_path(config["run_dir"]))
    normalized["dataset_fingerprints"] = {
        spec["season_id"]: {"coco_sha256": digest(local_path(spec["coco"])),
                             "manifest_sha256": digest(local_path(spec["manifest"]))} for spec in config["datasets"]}
    return normalized, split_data, sources


class PreparedDataset:
    def __init__(self, records, sources, augment=False, single_class=False):
        self.records = records
        self.sources = sources
        self.augment = augment
        self.single_class = single_class

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch

        row = self.records[index]
        source = self.sources[row["season_id"]]
        path = inside(source["root"], row["relative_path"])
        with Image.open(path) as original:
            # CVAT labels refer to the raw pixel coordinates. No EXIF rotation here.
            image = np.array(original.convert("RGB"))
        height, width = image.shape[:2]
        if (width, height) != (row["width"], row["height"]):
            raise ValueError("source image dimensions changed")
        anns = source["annotations"].get(row["coco_image_id"], [])
        masks, labels, boxes = [], [], []
        for ann in anns:
            mask = decode_rle(ann["segmentation"], width, height)
            bbox, area = rle_statistics(ann["segmentation"], width, height)
            expected = [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]]
            if ann["bbox"] != expected or int(ann["area"]) != area:
                raise ValueError("COCO mask/bbox/area mismatch")
            masks.append(mask)
            labels.append(1 if self.single_class else ann["category_id"])
            boxes.append(bbox)
        mask_array = np.stack(masks) if masks else np.zeros((0, height, width), dtype=np.uint8)
        box_array = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        if self.augment and random.random() < 0.5:
            image = image[:, ::-1].copy()
            mask_array = mask_array[:, :, ::-1].copy()
            old = box_array.copy()
            box_array[:, 0], box_array[:, 2] = width - old[:, 2], width - old[:, 0]
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
        target = {"boxes": torch.as_tensor(box_array, dtype=torch.float32),
                  "labels": torch.tensor(labels, dtype=torch.int64),
                  "masks": torch.from_numpy(mask_array.copy()),
                  "image_id": torch.tensor(index + 1),
                  "area": torch.tensor([ann["area"] for ann in anns], dtype=torch.float32),
                  "iscrowd": torch.zeros(len(masks), dtype=torch.int64)}
        return tensor, target


def collate(batch):
    return tuple(zip(*batch))

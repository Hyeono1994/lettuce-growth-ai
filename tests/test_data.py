import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from lettuce_ai.data import coco_rle, inside, inventory, prepare, shape_mask, split, xml_bytes


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.key = "bed01_20301210_101530_cam2"
        Image.new("RGB", (4, 3), (20, 150, 50)).save(self.root / (self.key + ".png"))
        self.meta = self.root / "metadata.csv"
        fields = ["image_id", "file_name", "season_id", "bed_id", "camera_id", "date", "image_path", "growth_stage"]
        with self.meta.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow(dict(zip(fields, [self.key, self.key + ".png", "1st", "bed01", "cam2", "2030-12-10", self.key + ".png", "HE"])))
        self.inv = inventory(self.meta, self.root, "1st")
        self.inv_path = self.root / "inventory.json"
        self.inv_path.write_text(json.dumps(self.inv), encoding="utf-8")
        self.review = self.root / "review.csv"
        self.write_review(True)

    def write_review(self, complete):
        self.review.write_text("image_id,annotation_complete,empty_confirmed,leakage_group_id\n" +
                               self.key + f",{str(complete).lower()},false,1st-physical-A\n", encoding="utf-8")

    def convert(self, shapes):
        export = self.root / "annotations.xml"
        export.write_text(f'<annotations><image id="0" name="{self.key}.png" width="4" height="3">{shapes}</image></annotations>', encoding="utf-8")
        return prepare(export, self.inv_path, self.review)

    def test_inventory_and_no_age_invention(self):
        self.assertEqual(self.inv["issues"], [])
        row = self.inv["images"][0]
        self.assertEqual(row["folder_stage_hint"], "HE")
        self.assertIsNone(row["age_days"])
        self.assertIsNone(row["leakage_group_id"])

    def test_row_major_cvat_to_column_major_coco(self):
        shape = ET.fromstring('<mask left="1" top="0" width="2" height="2" rle="0,1,2,1"/>')
        mask = shape_mask(shape, 4, 3)
        self.assertEqual(mask.tolist(), [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
        self.assertEqual(coco_rle(mask), {"size": [3, 4], "counts": [3, 1, 3, 1, 4]})

    def test_group_components_and_instance_label(self):
        shapes = '<mask label="VG" group_id="7" left="0" top="0" width="1" height="1" rle="0,1"/>'
        shapes += '<mask label="VG" group_id="7" left="3" top="2" width="1" height="1" rle="0,1"/>'
        coco, manifest, report = self.convert(shapes)
        self.assertEqual(report["issues"], [])
        self.assertEqual(len(coco["annotations"]), 1)
        self.assertEqual(coco["annotations"][0]["area"], 2)
        self.assertEqual(coco["annotations"][0]["bbox"], [0, 0, 4, 3])
        self.assertEqual(manifest["images"][0]["stage_counts"], {"VG": 1})
        self.assertIsNone(manifest["images"][0]["age_days"])

    def test_zero_groups_are_separate_instances(self):
        shape = '<mask label="HI" group_id="0" left="0" top="0" width="1" height="1" rle="0,1"/>'
        other = shape.replace('left="0"', 'left="1"')
        self.assertEqual(len(self.convert(shape + other)[0]["annotations"]), 2)

    def test_exact_duplicate_instance_masks_rejected(self):
        shape = '<mask label="HI" group_id="0" left="0" top="0" width="1" height="1" rle="0,1"/>'
        self.assertTrue(self.convert(shape + shape)[2]["issues"])

    def test_conflicting_group_labels_stop_conversion(self):
        shapes = '<mask label="VG" group_id="7" left="0" top="0" width="1" height="1" rle="0,1"/>'
        shapes += '<mask label="HE" group_id="7" left="1" top="1" width="1" height="1" rle="0,1"/>'
        self.assertTrue(self.convert(shapes)[2]["issues"])

    def test_unreviewed_image_rejected(self):
        self.write_review(False)
        self.assertTrue(self.convert('<polygon label="VG" points="0,0;2,0;0,2"/>')[2]["issues"])

    def test_empty_is_not_automatic_negative(self):
        self.assertTrue(self.convert("")[2]["issues"])
        self.review.write_text("image_id,annotation_complete,empty_confirmed,leakage_group_id\n" + self.key + ",true,true,group-A\n", encoding="utf-8")
        self.assertEqual(self.convert("")[2]["issues"], [])

    def test_folder_stage_cannot_replace_instance_label(self):
        self.assertTrue(self.convert('<polygon label="lettuce" points="0,0;2,0;0,2"/>')[2]["issues"])

    def test_bounds_and_rle_length(self):
        for attrs in ['left="3" top="0" width="2" height="2" rle="4"',
                      'left="0" top="0" width="2" height="2" rle="1,1"']:
            with self.assertRaises(ValueError):
                shape_mask(ET.fromstring(f"<mask {attrs}/>"), 4, 3)

    def test_traversal_and_entities(self):
        for relative in ("../outside.png", "C:/outside.png", "/outside.png", "..\\outside.png"):
            with self.assertRaises(ValueError):
                inside(self.root, relative)
        payload = self.root / "bad.xml"
        payload.write_text('<!DOCTYPE x [<!ENTITY a "bad">]><annotations/>')
        with self.assertRaises(ValueError):
            xml_bytes(payload)

    def test_zip_reads_xml_without_extraction(self):
        payload = self.root / "export.zip"
        with zipfile.ZipFile(payload, "w") as z:
            z.writestr("nested/annotations.xml", "<annotations/>")
            z.writestr("../../not-extracted.txt", "ignored")
        self.assertEqual(xml_bytes(payload), b"<annotations/>")
        self.assertFalse((self.root / "not-extracted.txt").exists())


class SplitTests(unittest.TestCase):
    def config(self):
        return {"split": {"train_season": "1st", "external_test_season": "2nd", "group_identity_confirmed": True,
                          "validation_groups": ["val-A"], "validation_dates": ["2025-12-10"], "gap_days": 2}}

    def row(self, name, season, group, day, sha):
        return {"image_id": name, "season_id": season, "leakage_group_id": group, "capture_date": day,
                "sha256": sha, "annotation_complete": True, "stage_counts": {"VG": 1, "HI": 1, "HE": 1}}

    def manifests(self):
        return [{"images": [self.row("train", "1st", "train-A", "2025-12-01", "a"),
                            self.row("val", "1st", "val-A", "2025-12-10", "b"),
                            self.row("test", "2nd", "test-A", "2026-01-01", "c")]}]

    def test_group_and_date_separation(self):
        m = self.manifests()
        m[0]["images"] += [self.row("near-date", "1st", "train-A", "2025-12-09", "d"),
                           self.row("val-other-day", "1st", "val-A", "2025-12-01", "e")]
        result = split(m, self.config())
        self.assertEqual([len(result[k]) for k in ("train", "val", "test", "excluded")], [1, 1, 1, 2])
        self.assertIn("provisional", result["status"])

    def test_duplicate_hash_cross_cycle_rejected(self):
        m = self.manifests()
        m[0]["images"][2]["sha256"] = "a"
        with self.assertRaisesRegex(ValueError, "sha256"):
            split(m, self.config())

    def test_group_confirmation_required(self):
        cfg = self.config()
        cfg["split"]["group_identity_confirmed"] = False
        with self.assertRaises(ValueError):
            split(self.manifests(), cfg)

    def test_missing_stage_not_full_benchmark(self):
        m = self.manifests()
        m[0]["images"][0]["stage_counts"] = {"HE": 1}
        with self.assertRaisesRegex(ValueError, "missing stages"):
            split(m, self.config())


if __name__ == "__main__":
    unittest.main()

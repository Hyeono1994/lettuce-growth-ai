import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from lettuce_ai.yolo_audit import ExportReader, audit, class_names, polygon_rows


class YoloRowsTests(unittest.TestCase):
    def setUp(self):
        self.names = {0: "VG", 1: "HI", 2: "HE"}

    def test_names_mapping_comes_from_yaml(self):
        names = class_names(b"names: [HE, VG, HI]\ntrain: images/train\ndownload: echo never-executed\n")
        result = polygon_rows(b"0 0 0 1 0 0 1\n", names, 10, 10)
        self.assertEqual(result["valid_stage_counts"], {"HE": 1})
        self.assertEqual(result["min_polygon_area_px"], 50)

    def test_invalid_rows_are_reported(self):
        for row in (b"0 0.5 0.5 0.2 0.2", b"3 0 0 1 0 0 1", b"0 nan 0 1 0 0 1",
                    b"0 -0.1 0 1 0 0 1", b"0 0 0 0.5 0.5 1 1"):
            self.assertTrue(polygon_rows(row, self.names, 10, 10)["errors"])

    def test_duplicate_polygons_detected_despite_direction_class_or_start(self):
        rows = b"0 0 0 1 0 0 1\n1 1 0 0 0 0 1\n"
        result = polygon_rows(rows, self.names, 10, 10)
        self.assertEqual(result["duplicate_polygon_rows"], 1)

    def test_config_rejects_unknown_stage(self):
        with self.assertRaises(ValueError):
            class_names(b"names: {0: lettuce}\n")


class ExportAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "images/train/1st").mkdir(parents=True)
        (self.root / "labels/train/1st").mkdir(parents=True)
        (self.root / "data.yaml").write_text("names: [VG, HI, HE]\ntrain: images/train\n", encoding="utf-8")
        self.key = "bed01_20301210_101530_cam2"
        Image.new("RGB", (10, 10), "green").save(self.root / "images/train/1st" / (self.key + ".png"))
        self.label = self.root / "labels/train/1st" / (self.key + ".txt")
        self.label.write_text("0 0 0 1 0 0 1\n", encoding="utf-8")

    def test_directory_read_only_counts_do_not_imply_complete_instances(self):
        report = audit(self.root)
        self.assertEqual(report["paired_images"], 1)
        self.assertEqual(report["polygon_rows"], 1)
        self.assertEqual(report["issues"], [])
        self.assertFalse(report["ready_for_training"])
        self.assertIsNone(report["records"][0]["annotation_complete"])
        self.assertIsNone(report["records"][0]["age_days"])
        self.assertIsNotNone(report["records"][0]["sha256"])

    def test_missing_and_empty_labels_are_distinct(self):
        self.label.write_text("", encoding="utf-8")
        empty = audit(self.root)
        self.assertEqual(empty["summaries_by_season"]["1st"]["empty_label_files"], 1)
        self.assertFalse(empty["ready_for_training"])
        self.label.rename(self.label.with_suffix(".not-label"))
        self.assertTrue(audit(self.root)["issues"])

    def test_zip_reads_without_extraction_and_directory_agrees(self):
        directory = audit(self.root)
        archive = self.root / "export.zip"
        with zipfile.ZipFile(archive, "w") as stream:
            for file in self.root.rglob("*"):
                if file.is_file() and file != archive:
                    stream.write(file, "wrapper/" + file.relative_to(self.root).as_posix())
        zipped = audit(archive)
        self.assertEqual(directory["summaries_by_season"], zipped["summaries_by_season"])
        self.assertEqual(directory["records"][0]["sha256"], zipped["records"][0]["sha256"])

    def test_zip_traversal_blocked(self):
        archive = self.root / "bad.zip"
        with zipfile.ZipFile(archive, "w") as stream:
            stream.writestr("../data.yaml", "names: [VG, HI, HE]")
        with self.assertRaises(ValueError):
            ExportReader(archive)


if __name__ == "__main__":
    unittest.main()

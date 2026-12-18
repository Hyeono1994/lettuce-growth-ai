import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_yolo_single_class.py"
SPEC = importlib.util.spec_from_file_location("prepare_yolo_single_class", SCRIPT_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def _make_synthetic_yolo_source(root: Path) -> dict[Path, str]:
    """Create a tiny synthetic 1st + 2nd season YOLO-Seg source tree."""
    hashes: dict[Path, str] = {}
    entries = [
        ("1st", "251128-251206(생육기)", "251129", "bed01_20251129_100000_cam0", "0", (10, 120, 10)),
        ("1st", "251128-251206(생육기)", "251129", "bed02_20251129_100500_cam0", "0", (15, 120, 10)),
        ("1st", "251207-251213(결구개시기)", "251207", "bed01_20251207_100000_cam0", "1", (20, 140, 20)),
        ("1st", "251214-251225(결구비대기)", "251215", "bed01_20251215_100000_cam0", "2", (30, 160, 30)),
        ("1st", "251214-251225(결구비대기)", "251220", "bed01_20251220_100000_cam0", "2", (40, 180, 40)),
        ("1st", "251214-251225(결구비대기)", "251225", "bed01_20251225_100000_cam0", "2", (50, 200, 50)),
        ("2nd", "260308-260327(생장기)", "20260317", "bed01_20260317_100000_cam0", "0", (60, 110, 60)),
        ("2nd", "260328-260417(결구개시기)", "20260405", "bed01_20260405_100000_cam1", "1", (70, 130, 70)),
        ("2nd", "260418-260503(결구비대기)", "20260420", "bed01_20260420_100000_cam1", "2", (80, 150, 80)),
    ]
    for season, stage_dir, day_dir, stem, cls_id, color in entries:
        rel = Path("train/data/lettuce") / season / stage_dir / day_dir
        img_path = root / "images" / rel / f"{stem}.jpg"
        lbl_path = root / "labels" / rel / f"{stem}.txt"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color).save(img_path, quality=95)
        lbl_path.write_text(f"{cls_id} 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n", encoding="utf-8")
        hashes[img_path] = MOD.sha256_file(img_path)
        hashes[lbl_path] = MOD.sha256_file(lbl_path)
    (root / "data.yaml").write_text("train: images/train\nnames:\n  0: VG\n  1: HI\n  2: HE\n", encoding="utf-8")
    return hashes


class YoloSingleClassPreparationTests(unittest.TestCase):
    def test_merges_classes_and_isolates_second_season_and_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            out = root / "out"
            before_hashes = _make_synthetic_yolo_source(source)

            summary = MOD.prepare_dataset(source, out, val_ratio=0.2, link_mode="copy")

            # Source files remain strictly unmodified.
            for path, expected_hash in before_hashes.items():
                self.assertEqual(MOD.sha256_file(path), expected_hash)

            # data.yaml defines single class 0: lettuce and train/val/test paths.
            cfg = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
            self.assertEqual(cfg["nc"], 1)
            self.assertEqual(cfg["names"], {0: "lettuce"})
            self.assertEqual((cfg["train"], cfg["val"], cfg["test"]), ("images/train", "images/val", "images/test"))

            # Date-group isolation in 1st season and strict 2nd-season holdout test.
            self.assertEqual(summary["integrity"]["train_val_date_overlap"], 0)
            self.assertFalse(summary["integrity"]["second_season_in_train_or_val"])
            self.assertEqual(summary["splits"]["train"]["seasons"], ["1st"])
            self.assertEqual(summary["splits"]["val"]["seasons"], ["1st"])
            self.assertEqual(summary["splits"]["test"]["seasons"], ["2nd"])
            self.assertEqual(summary["splits"]["train"]["images"] + summary["splits"]["val"]["images"], 6)
            self.assertEqual(summary["splits"]["test"]["images"], 3)

            # Same-date photos (2025-11-29, 2 photos) stay in the same split.
            train_stems = {p.stem for p in (out / "images/train").rglob("*.jpg")}
            val_stems = {p.stem for p in (out / "images/val").rglob("*.jpg")}
            same_day = {"bed01_20251129_100000_cam0", "bed02_20251129_100500_cam0"}
            self.assertTrue(same_day.issubset(train_stems) or same_day.issubset(val_stems))
            self.assertFalse(any("2026" in stem for stem in train_stems | val_stems))

            # Every generated label file contains only class ID 0.
            label_files = list((out / "labels").rglob("*.txt"))
            self.assertEqual(len(label_files), 9)
            for lbl in label_files:
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    self.assertTrue(line.startswith("0 "))

            saved = json.loads((out / "split_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["integrity"]["source_class_counts_before_merge"], {"0": 3, "1": 2, "2": 4})

    def test_split_first_season_rejects_second_season_input(self):
        with self.assertRaisesRegex(ValueError, "2nd season"):
            MOD.split_first_season_by_date([
                {"season": "1st", "capture_date": "2025-11-29"},
                {"season": "2nd", "capture_date": "2026-03-17"},
            ])

    def test_convert_label_rejects_unknown_class_id(self):
        with self.assertRaisesRegex(ValueError, "unexpected source class id"):
            MOD.convert_label_to_single_class("3 0.1 0.1 0.2 0.1 0.2 0.2\n")


if __name__ == "__main__":
    unittest.main()

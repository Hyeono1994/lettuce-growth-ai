import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train_dat_yolo.py"
SPEC = importlib.util.spec_from_file_location("train_dat_yolo", SCRIPT_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class TrainDatYoloTests(unittest.TestCase):
    def test_date_group_folds_have_zero_date_overlap_and_reject_second_season(self):
        records = [
            {"season_id": "1st", "capture_date": f"2025-12-{day:02d}", "ground_truth_age_days": 15 + day}
            for day in range(1, 11)
            for _ in range(2)
        ]
        folds = MOD.make_date_group_folds(records, n_splits=5)
        self.assertEqual(len(folds), 5)
        seen_val = set()
        for tr, va, val_dates in folds:
            tr_dates = {records[i]["capture_date"] for i in tr}
            va_dates = {records[i]["capture_date"] for i in va}
            self.assertEqual(tr_dates & va_dates, set())
            self.assertEqual(sorted(va_dates), val_dates)
            seen_val.update(va)
        self.assertEqual(seen_val, set(range(len(records))))

        bad = records + [{"season_id": "2nd", "capture_date": "2026-03-17", "ground_truth_age_days": 10}]
        with self.assertRaisesRegex(ValueError, "2nd season"):
            MOD.make_date_group_folds(bad, n_splits=5)

    def test_extract_geom_and_color_features_dimension_and_finiteness(self):
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[10:40, 10:40] = (40, 150, 50)
        mask = np.zeros((64, 64), dtype=bool)
        mask[10:40, 10:40] = True
        vec = MOD.extract_geom_and_color_features(rgb, [mask], [(10.0, 10.0, 40.0, 40.0)], total_detected=3)
        self.assertEqual(len(vec), len(MOD.GEOM_FEATURE_NAMES) + len(MOD.COLOR_TEXTURE_FEATURE_NAMES))
        self.assertTrue(np.isfinite(vec).all())
        self.assertEqual(vec[0], 3.0)
        empty_vec = MOD.extract_geom_and_color_features(rgb, [], [], total_detected=0)
        self.assertEqual(len(empty_vec), len(vec))
        self.assertTrue(np.all(empty_vec == 0))

    def test_eval_test_blocks_overwrite_of_existing_holdout_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "holdout-test-metrics.json").write_text(json.dumps({"done": True}), encoding="utf-8")
            args = MOD.build_parser().parse_args(["--eval-test", "--out-dir", str(out)])
            with self.assertRaisesRegex(ValueError, "already exists"):
                MOD.run_eval_test(args)


if __name__ == "__main__":
    unittest.main()

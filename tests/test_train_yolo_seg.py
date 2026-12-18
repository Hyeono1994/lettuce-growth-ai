import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train_yolo_seg.py"
SPEC = importlib.util.spec_from_file_location("train_yolo_seg", SCRIPT_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class TrainYoloSegTests(unittest.TestCase):
    def test_cli_defaults_and_overrides(self):
        parser = MOD.build_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.model, "yolo11s-seg.pt")
        self.assertEqual(defaults.imgsz, 1024)
        self.assertEqual(defaults.project, "runs/yolo_seg")
        self.assertFalse(defaults.eval_test)

        custom = parser.parse_args([
            "--model", "yolo11n-seg.pt", "--imgsz", "640", "--epochs", "1",
            "--batch", "2", "--device", "cpu", "--eval-test", "--weights", "best.pt",
        ])
        self.assertEqual((custom.model, custom.imgsz, custom.epochs, custom.batch, custom.device),
                         ("yolo11n-seg.pt", 640, 1, 2, "cpu"))
        self.assertTrue(custom.eval_test)
        self.assertEqual(custom.weights, "best.pt")

    def test_validate_dataset_yaml_blocks_multiclass_and_second_season_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split_name in ("train", "val", "test"):
                (root / "images" / split_name / "1st").mkdir(parents=True)
            yaml_path = root / "data.yaml"
            yaml_path.write_text(
                "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: lettuce\n",
                encoding="utf-8",
            )
            MOD.validate_dataset_yaml(yaml_path)

            # Leak 2nd-season file into val -> must raise.
            leaked = root / "images" / "val" / "2nd" / "bed01_20260317_100000_cam0.jpg"
            leaked.parent.mkdir(parents=True)
            leaked.write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, "2nd-season files leaked"):
                MOD.validate_dataset_yaml(yaml_path)
            leaked.unlink()

            # Multi-class YAML -> must raise.
            yaml_path.write_text(
                "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 3\nnames:\n  0: VG\n  1: HI\n  2: HE\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "single-class"):
                MOD.validate_dataset_yaml(yaml_path)

    def test_eval_test_requires_weights_and_blocks_repeat_overwrite(self):
        parser = MOD.build_parser()
        with self.assertRaisesRegex(ValueError, "--weights"):
            MOD.run_eval_test(parser.parse_args(["--eval-test"]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split_name in ("train", "val", "test"):
                (root / "images" / split_name).mkdir(parents=True)
            yaml_path = root / "data.yaml"
            yaml_path.write_text(
                "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: lettuce\n",
                encoding="utf-8",
            )
            weights = root / "best.pt"
            weights.write_bytes(b"dummy")
            project = root / "runs"
            report_dir = project / "exp_holdout_test"
            report_dir.mkdir(parents=True)
            (report_dir / "test-eval-metrics.json").write_text(json.dumps({"done": True}), encoding="utf-8")
            args = parser.parse_args([
                "--eval-test", "--data", str(yaml_path), "--weights", str(weights),
                "--project", str(project), "--name", "exp",
            ])
            with self.assertRaisesRegex(ValueError, "already exists"):
                MOD.run_eval_test(args)


if __name__ == "__main__":
    unittest.main()

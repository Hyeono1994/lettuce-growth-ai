import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
from PIL import Image

from lettuce_ai.age_model import fit_ridge
from lettuce_ai.data import digest, write_json
from lettuce_ai.dat_yolo import ARCHITECTURE, YoloDatPredictor
from lettuce_ai.inference import Analyzer


class _DummyEncoder:
    def __call__(self, tensors):
        import torch
        return torch.ones((tensors.shape[0], 2048), dtype=torch.float32) * 0.1


class _FakeTensor:
    def __init__(self, array):
        self._arr = np.asarray(array)

    def cpu(self):
        return self

    def tolist(self):
        return self._arr.tolist()

    def numpy(self):
        return self._arr

    def __len__(self):
        return len(self._arr)


class _FakeBoxes:
    def __init__(self, cls_ids, scores, boxes):
        self.cls = _FakeTensor(cls_ids)
        self.conf = _FakeTensor(scores)
        self.xyxy = _FakeTensor(boxes)

    def __len__(self):
        return len(self.cls)


class _FakeMasks:
    def __init__(self, masks):
        self.data = _FakeTensor(masks)


class _FakeResult:
    def __init__(self, cls_ids, scores, boxes, masks):
        self.boxes = _FakeBoxes(cls_ids, scores, boxes)
        self.masks = _FakeMasks(masks)


class _FakeYOLO:
    def __init__(self, result):
        self._result = result

    def predict(self, **kwargs):
        return [self._result]


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch not installed")
class YoloDatAdapterTests(unittest.TestCase):
    def _build_artifacts(self, root: Path, target_value: float = 28.0):
        seg_path = root / "best.pt"
        seg_path.write_bytes(b"fake-seg-weights")
        write_json(seg_path.with_suffix(".model-card.json"), {
            "architecture": "ultralytics_yolo_seg",
            "classes": {"0": "lettuce"},
            "training_task": "lettuce_instance_segmentation",
            "trained": True,
            "experiment_kind": "pilot",
            "delivery_license_reviewed": False,
            "model_version": "yolo-seg-test",
            "weights_sha256": digest(seg_path),
            "imgsz": 640,
        })

        rng = np.random.default_rng(42)
        x_train = rng.normal(size=(10, 162))
        y_train = np.full(10, target_value, dtype=np.float64)
        ridge = fit_ridge(x_train, y_train, [f"img_{i}" for i in range(10)], alpha=10.0)
        projection = rng.normal(size=(2048, 128)) / np.sqrt(2048)

        dat_path = root / "dat-model.joblib"
        joblib.dump({
            "model_name": "ridge_equal_date",
            "spec": {"kind": "ridge", "alpha": 10.0},
            "model": ridge,
            "projection": projection,
            "top_k": 8,
            "seed": 42,
        }, dat_path)
        write_json(dat_path.with_suffix(".model-card.json"), {
            "architecture": ARCHITECTURE,
            "model_version": "dat-yolo-ridge-test",
            "trained": True,
            "experiment_kind": "pilot",
            "age_basis": "DAT",
            "day_origin": 1,
            "weights_sha256": digest(dat_path),
            "seg_weights_sha256": digest(seg_path),
            "training_target_range": [15, 42],
        })
        return seg_path, dat_path

    def test_analyzer_combines_yolo_seg_and_dat_predictor_with_csv_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg_path, dat_path = self._build_artifacts(root, target_value=28.0)

            big_mask = np.zeros((64, 64), dtype=np.float32)
            big_mask[8:40, 8:40] = 1.0  # 1024 px (>= 256)
            tiny_mask = np.zeros((64, 64), dtype=np.float32)
            tiny_mask[0:4, 0:4] = 1.0  # 16 px (< 256 -> abstain)
            fake_yolo = _FakeYOLO(_FakeResult(
                cls_ids=[0, 0],
                scores=[0.95, 0.88],
                boxes=[[8, 8, 40, 40], [0, 0, 4, 4]],
                masks=np.stack([big_mask, tiny_mask]),
            ))

            with mock.patch("ultralytics.YOLO", return_value=fake_yolo), \
                 mock.patch("lettuce_ai.dat_yolo._load_resnet50_encoder", return_value=_DummyEncoder()):
                analyzer = Analyzer(seg_path, device="cpu", allow_research=True, age_weights=dat_path)
                self.assertIsInstance(analyzer.age_predictor, YoloDatPredictor)
                res = analyzer.analyze(Image.new("RGB", (64, 64), (30, 140, 30)), threshold=0.5)

            self.assertEqual(res["status"], "ok")
            self.assertEqual(len(res["instances"]), 2)
            valid_inst, tiny_inst = res["instances"]
            self.assertEqual(valid_inst["age_days"], 28.0)
            self.assertEqual(valid_inst["age_basis"], "DAT")
            self.assertEqual(valid_inst["age_status"], "predicted_photo_group_research_uncalibrated")
            self.assertFalse(valid_inst["age_outside_training_range"])
            self.assertIsNone(tiny_inst["age_days"])
            self.assertEqual(tiny_inst["age_status"], "abstained_small_or_invalid_mask")
            self.assertIn("age_days,age_basis,age_status", res["csv"])
            self.assertIn("28.0,DAT,predicted_photo_group_research_uncalibrated", res["csv"])

    def test_yolo_dat_adapter_flags_out_of_range_and_rejects_seg_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg_path, dat_path = self._build_artifacts(root, target_value=45.0)
            predictor = YoloDatPredictor(dat_path, device="cpu", allow_research=True, encoder=_DummyEncoder())
            mask = np.zeros((64, 64), dtype=bool)
            mask[8:40, 8:40] = True
            out = predictor.predict(Image.new("RGB", (64, 64), (30, 140, 30)), [mask], [(8, 8, 40, 40)])
            self.assertEqual(out[0]["age_days"], 45.0)
            self.assertTrue(out[0]["age_outside_training_range"])

            # Tamper seg_weights_sha256 -> Analyzer must reject mismatch.
            card_path = dat_path.with_suffix(".model-card.json")
            card = card_path.read_text(encoding="utf-8").replace(digest(seg_path), "0" * 64)
            card_path.write_text(card, encoding="utf-8")
            with mock.patch("ultralytics.YOLO", return_value=object()), \
                 mock.patch("lettuce_ai.dat_yolo._load_resnet50_encoder", return_value=_DummyEncoder()):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    Analyzer(seg_path, device="cpu", allow_research=True, age_weights=dat_path)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from lettuce_ai.data import digest, write_json
from lettuce_ai.inference import Analyzer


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
        self.boxes = _FakeBoxes(cls_ids, scores, boxes) if len(cls_ids) else None
        self.masks = _FakeMasks(masks) if len(masks) else None


class _FakeYOLO:
    def __init__(self, weights_path, result=None):
        self.weights_path = weights_path
        self.calls = []
        self._result = result

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [self._result] if self._result is not None else []


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch not installed")
class YoloSegAdapterTests(unittest.TestCase):
    def _make_card(self, weights_path, **overrides):
        card = {
            "architecture": "ultralytics_yolo_seg",
            "classes": {"0": "lettuce"},
            "training_task": "lettuce_instance_segmentation",
            "trained": True,
            "experiment_kind": "pilot",
            "delivery_license_reviewed": False,
            "model_version": "yolo11s-seg-test-v001",
            "weights_sha256": digest(weights_path),
            "imgsz": 640,
        }
        card.update(overrides)
        write_json(weights_path.with_suffix(".model-card.json"), card)
        return card

    def test_yolo_seg_adapter_detect_and_analyze_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "best.pt"
            weights.write_bytes(b"fake-yolo-weights")
            self._make_card(weights)

            mask1 = np.zeros((32, 32), dtype=np.float32)
            mask1[4:14, 4:14] = 1.0
            mask2 = np.zeros((32, 32), dtype=np.float32)
            mask2[18:28, 18:28] = 1.0
            fake_result = _FakeResult(
                cls_ids=[0, 0],
                scores=[0.91, 0.30],
                boxes=[[4, 4, 14, 14], [18, 18, 28, 28]],
                masks=np.stack([mask1, mask2]),
            )
            fake_model = _FakeYOLO(str(weights), result=fake_result)

            with mock.patch("ultralytics.YOLO", return_value=fake_model):
                analyzer = Analyzer(weights, device="cpu", allow_research=True)
                self.assertEqual(analyzer.backend, "ultralytics_yolo_seg")
                self.assertEqual(analyzer.task, "lettuce_instance_segmentation")
                self.assertEqual(analyzer.yolo_imgsz, 640)

                image = Image.new("RGB", (32, 32), (20, 120, 20))
                result = analyzer.analyze(image, threshold=0.5)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(len(result["instances"]), 1)
                inst = result["instances"][0]
                self.assertEqual(inst["instance_id"], 1)
                self.assertEqual(inst["class_name"], "lettuce")
                self.assertIsNone(inst["stage"])
                self.assertEqual(inst["mask_area_px"], 100)
                self.assertAlmostEqual(inst["score"], 0.91, places=4)
                self.assertEqual(inst["model_version"], "yolo11s-seg-test-v001")
                self.assertIn("instance_id,class_name,stage", result["csv"])
                self.assertTrue(result["overlay"].startswith("data:image/png;base64,"))

    def test_yolo_seg_adapter_rejects_bad_checksum_multiclass_and_non_research(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "best.pt"
            weights.write_bytes(b"fake-yolo-weights")

            # Missing allow_research when delivery_license_reviewed is False -> reject
            self._make_card(weights)
            with self.assertRaisesRegex(ValueError, "invalid"):
                Analyzer(weights, device="cpu", allow_research=False)

            # Checksum mismatch -> reject
            self._make_card(weights, weights_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "invalid"):
                Analyzer(weights, device="cpu", allow_research=True)

            # Multi-class YOLO-Seg -> reject
            self._make_card(weights, classes={"0": "VG", "1": "HI", "2": "HE"})
            with self.assertRaisesRegex(ValueError, "invalid"):
                Analyzer(weights, device="cpu", allow_research=True)

    def test_yolo_seg_adapter_rejects_unexpected_runtime_class_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "best.pt"
            weights.write_bytes(b"fake-yolo-weights")
            self._make_card(weights)
            mask = np.ones((16, 16), dtype=np.float32)
            fake_model = _FakeYOLO(str(weights), result=_FakeResult([1], [0.9], [[0, 0, 16, 16]], [mask]))
            with mock.patch("ultralytics.YOLO", return_value=fake_model):
                analyzer = Analyzer(weights, device="cpu", allow_research=True)
                with self.assertRaisesRegex(ValueError, "unexpected class"):
                    analyzer.detect(Image.new("RGB", (16, 16)), threshold=0.5)


if __name__ == "__main__":
    unittest.main()

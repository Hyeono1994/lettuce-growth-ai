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
from lettuce_ai.dat_yolo import ARCHITECTURE as DAT_ARCH
from lettuce_ai.dino_stage import REVISION
from lettuce_ai.inference import Analyzer

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train_stage_yolo_dino.py"
SPEC = importlib.util.spec_from_file_location("train_stage_yolo_dino", SCRIPT_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class _DummyResNet:
    def __call__(self, tensors):
        import torch
        return torch.ones((tensors.shape[0], 2048), dtype=torch.float32) * 0.05


class _DummyDino:
    def __call__(self, tensors):
        import torch
        out = torch.zeros((tensors.shape[0], 384), dtype=torch.float32)
        out[:, 0] = 5.0
        return out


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
class StageYoloDinoTests(unittest.TestCase):
    def test_exact_mask_ious_and_full_pipeline_class_metrics(self):
        m1 = np.zeros((10, 10), dtype=bool)
        m1[0:6, 0:6] = True
        m2 = np.zeros((10, 10), dtype=bool)
        m2[0:6, 0:6] = True
        m3 = np.zeros((10, 10), dtype=bool)
        m3[6:10, 6:10] = True
        ious = MOD.exact_mask_ious([m1], [m2, m3])
        self.assertAlmostEqual(ious[0, 0], 1.0)
        self.assertAlmostEqual(ious[0, 1], 0.0)

        rows = [
            {"truth": "VG", "paired_auto_outcome": "correct", "paired_auto_predicted": "VG"},
            {"truth": "VG", "paired_auto_outcome": "unmatched", "paired_auto_predicted": None},
            {"truth": "HI", "paired_auto_outcome": "wrong", "paired_auto_predicted": "HE"},
            {"truth": "HE", "paired_auto_outcome": "abstain", "paired_auto_predicted": None},
            {"truth": "HE", "paired_auto_outcome": "correct", "paired_auto_predicted": "HE"},
        ]
        res = MOD.full_pipeline_class_metrics(rows, "paired_auto")
        self.assertEqual(res["per_stage"]["VG"]["recall_full_pipeline"], 0.5)
        self.assertEqual(res["per_stage"]["VG"]["precision_on_emitted"], 1.0)
        self.assertEqual(res["per_stage"]["HE"]["precision_on_emitted"], 0.5)
        self.assertEqual(res["per_stage"]["HE"]["recall_full_pipeline"], 0.5)

    def test_three_model_integrated_analyzer_without_explicit_stage_backbone_flag(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Fake YOLO-Seg weights
            seg_path = root / "best.pt"
            seg_path.write_bytes(b"fake-yolo-seg")
            write_json(seg_path.with_suffix(".model-card.json"), {
                "architecture": "ultralytics_yolo_seg",
                "classes": {"0": "lettuce"},
                "training_task": "lettuce_instance_segmentation",
                "trained": True,
                "experiment_kind": "pilot",
                "delivery_license_reviewed": False,
                "model_version": "yolo11s-seg-v001",
                "weights_sha256": digest(seg_path),
                "imgsz": 640,
            })

            # 2. Fake local DINOv2 vendor bundle + stage head
            backbone_dir = root / "dino_bundle"
            repo = backbone_dir / "vendor"
            repo.mkdir(parents=True)
            for name in ("LICENSE", "MODEL_CARD.md", "backbone.py"):
                (repo / name).write_text("Apache-2.0 fixture", encoding="utf-8")
            bb_weights = backbone_dir / "dinov2_vits14_pretrain.pth"
            bb_weights.write_bytes(b"fake-dino-backbone")
            write_json(backbone_dir / "artifact.json", {
                "revision": REVISION,
                "model": "dinov2_vits14",
                "stated_license": "Apache-2.0",
                "repository_relative_path": "vendor",
                "weights_relative_path": bb_weights.name,
                "weights_sha256": digest(bb_weights),
                "code_and_notice_sha256": {p.name: digest(p) for p in repo.iterdir()},
            })

            head = {
                "mean": torch.zeros(384, dtype=torch.float64),
                "scale": torch.ones(384, dtype=torch.float64),
                "weight": torch.zeros((3, 384), dtype=torch.float64),
                "bias": torch.tensor([0.0, 3.0, 0.0], dtype=torch.float64),  # -> HI with high confidence
            }
            stage_path = root / "paired-yolo-dino.pth"
            torch.save(head, stage_path)
            write_json(stage_path.with_suffix(".model-card.json"), {
                "architecture": "frozen_dinov2_vits14_linear_stage",
                "feature_mode": "whole",
                "classes": ["VG", "HI", "HE"],
                "experiment_kind": "post_test_stage_development",
                "model_version": "stage-yolo-dino-test",
                "weights_sha256": digest(stage_path),
                "seg_weights_sha256": digest(seg_path),
                "backbone_dir": str(backbone_dir),
                "backbone_weights_sha256": digest(bb_weights),
                "backbone_artifact_sha256": digest(backbone_dir / "artifact.json"),
                "label_source": "human_confirmed_crop_review",
                "independent_test_evaluated": False,
            })

            # 3. Fake DAT Ridge joblib
            rng = np.random.default_rng(42)
            ridge = fit_ridge(rng.normal(size=(8, 162)), np.full(8, 30.0), [f"i{k}" for k in range(8)], alpha=10.0)
            dat_path = root / "dat-model.joblib"
            joblib.dump({
                "model_name": "ridge_equal_date",
                "spec": {"kind": "ridge", "alpha": 10.0},
                "model": ridge,
                "projection": rng.normal(size=(2048, 128)) / np.sqrt(2048),
                "top_k": 8,
                "seed": 42,
            }, dat_path)
            write_json(dat_path.with_suffix(".model-card.json"), {
                "architecture": DAT_ARCH,
                "model_version": "dat-yolo-ridge-test",
                "trained": True,
                "experiment_kind": "pilot",
                "age_basis": "DAT",
                "day_origin": 1,
                "weights_sha256": digest(dat_path),
                "seg_weights_sha256": digest(seg_path),
                "training_target_range": [15, 42],
            })

            mask = np.zeros((64, 64), dtype=np.float32)
            mask[8:44, 8:44] = 1.0
            fake_yolo = _FakeYOLO(_FakeResult([0], [0.93], [[8, 8, 44, 44]], np.stack([mask])))

            with mock.patch("ultralytics.YOLO", return_value=fake_yolo), \
                 mock.patch("lettuce_ai.dino_stage.load_backbone", return_value=(_DummyDino(), {})), \
                 mock.patch("lettuce_ai.dat_yolo._load_resnet50_encoder", return_value=_DummyResNet()):
                analyzer = Analyzer(
                    seg_path, device="cpu", allow_research=True,
                    stage_weights=stage_path, age_weights=dat_path,
                )
                result = analyzer.analyze(Image.new("RGB", (64, 64), (35, 145, 35)), threshold=0.5)

            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(result["instances"]), 1)
            inst = result["instances"][0]
            self.assertEqual(inst["stage"], "HI")
            self.assertEqual(inst["display_class"], "HI")
            self.assertEqual(inst["stage_model_version"], "stage-yolo-dino-test")
            self.assertEqual(inst["age_days"], 30.0)
            self.assertEqual(inst["age_model_version"], "dat-yolo-ridge-test")
            self.assertIn(",HI,predicted_research_uncalibrated,", result["csv"])
            self.assertIn(",30.0,DAT,predicted_photo_group_research_uncalibrated,", result["csv"])


if __name__ == "__main__":
    unittest.main()

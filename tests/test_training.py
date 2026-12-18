import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from lettuce_ai.data import coco_rle, digest, inventory, prepare, split, write_json
from lettuce_ai.evaluation import stage_confusion, stage_summary
from lettuce_ai.training_data import PreparedDataset, decode_rle, load_bundle, unverified_stage_label_sources


def synthetic_bundle(root):
    """Complete tiny CVAT-to-split fixture; never use as a crop model dataset."""
    specs = []
    for season, entries in (("1st", [("bed01", "20251201", "train-A"), ("bed02", "20251210", "val-A")]),
                            ("2nd", [("bed01", "20260101", "test-A")])):
        source = root / season
        source.mkdir()
        rows, images, review = [], [], []
        for index, (bed, day, group) in enumerate(entries):
            key = f"{bed}_{day}_000000_cam0"
            filename = key + ".png"
            Image.new("RGB", (32, 32), (30 + index, 100 if season == "1st" else 200, 30)).save(source / filename)
            rows.append({"image_id": key, "file_name": filename, "season_id": season, "bed_id": bed,
                         "camera_id": "cam0", "date": f"{day[:4]}-{day[4:6]}-{day[6:]}", "image_path": filename})
            shapes = ''.join(f'<polygon label="{stage}" points="{x},2;{x+3},2;{x+3},5;{x},5"/>' for stage, x in (("VG", 2), ("HI", 12), ("HE", 22)))
            images.append(f'<image id="{index}" name="{filename}" width="32" height="32">{shapes}</image>')
            review.append(f"{key},true,false,{group}\n")
        metadata = source / "metadata.csv"
        with metadata.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        inv_file = source / "inventory.json"
        write_json(inv_file, inventory(metadata, source, season))
        export = source / "annotations.xml"
        export.write_text("<annotations>" + ''.join(images) + "</annotations>", encoding="utf-8")
        reviewed = source / "review.csv"
        reviewed.write_text("image_id,annotation_complete,empty_confirmed,leakage_group_id\n" + ''.join(review), encoding="utf-8")
        coco, manifest, report = prepare(export, inv_file, reviewed)
        if report["issues"]:
            raise ValueError(report)
        write_json(source / "coco.json", coco)
        write_json(source / "manifest.json", manifest)
        specs.append({"season_id": season, "root": str(source), "coco": str(source / "coco.json"), "manifest": str(source / "manifest.json")})
    policy = {"split": {"train_season": "1st", "external_test_season": "2nd", "group_identity_confirmed": True,
                        "validation_groups": ["val-A"], "validation_dates": ["2025-12-10"], "gap_days": 2}}
    manifests = [json.loads(Path(s["manifest"]).read_text(encoding="utf-8")) for s in specs]
    split_file = root / "split.json"
    write_json(split_file, split(manifests, policy))
    review_file = root / "split-review.json"
    write_json(review_file, {"split_sha256": digest(split_file), "reviewed_by": "synthetic-test",
                             "reviewed_at": "2026-10-29", "near_duplicate_reviewed": True,
                             "camera_overlap_reviewed": True, "group_identity_confirmed": True})
    config = {"project_root": str(root), "datasets": specs, "split_file": str(split_file),
              "split_review_file": str(review_file), "run_dir": str(root / "synthetic-run"),
              "epochs": 1, "batch_size": 1, "workers": 0, "amp": True, "seed": 42,
              "learning_rate": 0.005, "score_threshold": 0.5, "iou_threshold": 0.5,
              "pretrained_weights": None, "model_kwargs": {}}
    config_file = root / "train.json"
    write_json(config_file, config)
    return config_file


class MetricsTests(unittest.TestCase):
    def test_wrong_stage_matched_and_missed_false_detections_separate(self):
        confusion, matched = stage_confusion([[0.9, 0.1], [0.1, 0.1]], [1, 2], [3, 1])
        self.assertEqual(confusion[1, 3], 1)
        self.assertEqual(confusion[2, 0], 1)
        self.assertEqual(confusion[0, 1], 1)
        self.assertEqual(int(matched.sum()), 1)
        self.assertEqual(stage_summary(confusion)["macro_f1_3_classes"], 0)

    def test_greedy_matching_is_one_to_one(self):
        confusion, _ = stage_confusion([[0.9], [0.8]], [1, 1], [1])
        self.assertEqual(confusion[1, 1], 1)
        self.assertEqual(confusion[1, 0], 1)

    def test_empty_predictions(self):
        confusion, matched = stage_confusion(np.zeros((1, 0)), [2], [])
        self.assertEqual(confusion[2, 0], 1)
        self.assertEqual(int(matched.sum()), 0)

    def test_rle_round_trip_and_reject_invalid(self):
        mask = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
        self.assertTrue(np.array_equal(decode_rle(coco_rle(mask), 3, 2), mask))
        with self.assertRaises(ValueError):
            decode_rle({"size": [2, 3], "counts": [1]}, 3, 2)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = synthetic_bundle(self.root)

    def test_later_physical_identity_correction_supersedes_old_review(self):
        directory = self.root/'1st'
        notice = {'manifest_sha256':digest(directory/'manifest.json'),'physical_tray_identity_confirmed':False}
        write_json(directory/'physical-identity-status.json',notice)
        with self.assertRaisesRegex(ValueError,'physical tray identity unresolved'):
            load_bundle(self.config)
        notice['manifest_sha256']='stale'
        write_json(directory/'physical-identity-status.json',notice)
        with self.assertRaisesRegex(ValueError,'does not match'):
            load_bundle(self.config)

    def test_prepared_cvat_bundle_and_review(self):
        _, splits, _ = load_bundle(self.config)
        self.assertEqual([len(splits[x]) for x in ("train", "val", "test")], [1, 1, 1])

    def test_review_bound_to_split_bytes(self):
        (self.root / "split.json").write_text((self.root / "split.json").read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "review"):
            load_bundle(self.config)

    def test_modified_source_rejected(self):
        file = next((self.root / "1st").glob("bed01*.png"))
        Image.new("RGB", (32, 32), "red").save(file)
        with self.assertRaisesRegex(ValueError, "changed"):
            load_bundle(self.config)

    def test_modified_coco_annotations_rejected(self):
        path = self.root / "1st" / "coco.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["annotations"][0]["category_id"] = 3
        write_json(path, value)
        with self.assertRaisesRegex(ValueError, "annotations changed"):
            load_bundle(self.config)

    def test_temporal_label_provenance_is_not_individual_stage_ground_truth(self):
        config = json.loads(self.config.read_text(encoding="utf-8"))
        # Fail-Closed: missing provenance files block both seasons by default.
        self.assertEqual(unverified_stage_label_sources(config), ["1st", "2nd"])
        write_json(self.root / "2nd/stage-label-provenance.json", {"individual_growth_stage_verified": True})
        path = self.root / "1st/stage-label-provenance.json"
        write_json(path, {"stage_label_source": "capture_date_folder", "individual_growth_stage_verified": False})
        self.assertEqual(unverified_stage_label_sources(config), ["1st"])
        write_json(path, {"individual_growth_stage_verified": True})
        self.assertEqual(unverified_stage_label_sources(config), [])

    def test_missing_stage_label_provenance_blocks_three_stage_training_and_evaluation(self):
        config = json.loads(self.config.read_text(encoding="utf-8"))
        # Neither 1st nor 2nd has stage-label-provenance.json -> Fail-Closed.
        self.assertEqual(unverified_stage_label_sources(config), ["1st", "2nd"])
        # Even if only 1st is verified, missing 2nd sidecar still blocks.
        write_json(self.root / "1st/stage-label-provenance.json", {"individual_growth_stage_verified": True})
        self.assertEqual(unverified_stage_label_sources(config), ["2nd"])
        # Non-boolean truthy value must not pass verification.
        write_json(self.root / "2nd/stage-label-provenance.json", {"individual_growth_stage_verified": "true"})
        self.assertEqual(unverified_stage_label_sources(config), ["2nd"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch not installed")
    def test_dataset_targets_from_cvat_masks(self):
        _, splits, sources = load_bundle(self.config)
        image, target = PreparedDataset(splits["train"], sources)[0]
        self.assertEqual(list(image.shape), [3, 32, 32])
        self.assertEqual(target["labels"].tolist(), [1, 2, 3])
        self.assertEqual(target["masks"].sum().item(), 48)
        self.assertEqual(target["boxes"].tolist()[0], [2, 2, 6, 6])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch not installed")
    def test_binary_dataset_uses_masks_without_temporal_stage_targets(self):
        _, splits, sources = load_bundle(self.config)
        _, target = PreparedDataset(splits["train"], sources, single_class=True)[0]
        self.assertEqual(target["labels"].tolist(), [1, 1, 1])
        self.assertEqual(target["masks"].sum().item(), 48)
        original = sources["1st"]["annotations"][splits["train"][0]["coco_image_id"]]
        self.assertEqual([a["category_id"] for a in original], [1, 2, 3])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch not installed")
    def test_local_binary_head_transfer_preserves_mapped_geometry(self):
        import torch
        from lettuce_ai.model_transfer import collapse_local_stage_head
        source = {"backbone.test": torch.tensor([7.]),
                  "roi_heads.box_predictor.cls_score.weight": torch.arange(8).reshape(4, 2),
                  "roi_heads.box_predictor.bbox_pred.bias": torch.arange(16),
                  "roi_heads.mask_predictor.mask_fcn_logits.bias": torch.arange(4)}
        target = {"backbone.test": torch.zeros(1),
                  "roi_heads.box_predictor.cls_score.weight": torch.zeros(2, 2),
                  "roi_heads.box_predictor.bbox_pred.bias": torch.zeros(8),
                  "roi_heads.mask_predictor.mask_fcn_logits.bias": torch.zeros(2)}
        result = collapse_local_stage_head(source, target)
        self.assertEqual(result["roi_heads.box_predictor.cls_score.weight"].tolist(), [[0, 1], [6, 7]])
        self.assertEqual(result["roi_heads.box_predictor.bbox_pred.bias"].tolist(), [0, 1, 2, 3, 12, 13, 14, 15])
        self.assertEqual(result["roi_heads.mask_predictor.mask_fcn_logits.bias"].tolist(), [0, 3])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("pycocotools"), "optional evaluation dependencies missing")
    def test_perfect_and_empty_predictions_coco_ap(self):
        import torch
        from lettuce_ai.evaluation import evaluate

        _, splits, sources = load_bundle(self.config)
        ds = PreparedDataset(splits["val"], sources)
        _, target = ds[0]

        class FixedModel:
            def __init__(self, empty=False):
                self.empty = empty

            def eval(self):
                return self

            def __call__(self, images):
                n = 0 if self.empty else 3
                return [{"labels": target["labels"][:n], "scores": torch.ones(n),
                         "masks": target["masks"][:n, None].float()}]

        perfect = evaluate(FixedModel(), ds, "cpu")
        self.assertAlmostEqual(perfect["mask_ap_50_95"], 1)
        self.assertAlmostEqual(perfect["stage_with_missed_and_false_detections"]["macro_f1_3_classes"], 1)
        empty = evaluate(FixedModel(True), ds, "cpu")
        self.assertEqual(empty["mask_ap_50_95"], 0)
        self.assertEqual(empty["stage_with_missed_and_false_detections"]["macro_f1_3_classes"], 0)

        class WrongStageModel(FixedModel):
            def __call__(self, images):
                result = super().__call__(images)
                result[0]["labels"] = torch.full((3,), 3)
                return result

        agnostic = evaluate(WrongStageModel(), ds, "cpu", class_agnostic=True)
        self.assertAlmostEqual(agnostic["mask_ap_50_95"], 1)
        self.assertAlmostEqual(agnostic["lettuce_detection_at_fixed_threshold"]["f1"], 1)
        self.assertFalse(agnostic["growth_stage_evaluated"])
        self.assertNotIn("stage_with_missed_and_false_detections", agnostic)


if __name__ == "__main__":
    unittest.main()

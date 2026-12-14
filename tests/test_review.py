import csv
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from lettuce_ai.data import write_json
from lettuce_ai.review import build, validate_export, validate_proposals


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        (self.source / "crops").mkdir(parents=True)
        (self.source / "contexts").mkdir()
        self.mapping = [{"review_id": "review_001", "split_role": "train", "image_id": "bed99_SECRET_DATE_A",
                         "polygon_annotation_id": "1", "reference_period_label": "SECRET_REF", "observed_stage": "", "review_status": "pending"},
                        {"review_id": "review_002", "split_role": "val", "image_id": "bed99_SECRET_DATE_B",
                         "polygon_annotation_id": "2", "reference_period_label": "SECRET_REF", "observed_stage": "", "review_status": "pending"}]
        self.mapping_path = self.source / "source_mapping.csv"
        self.write_csv(self.mapping_path, self.mapping)
        for row in self.mapping:
            for folder in ("crops", "contexts"):
                Image.new("RGB", (8, 8), "green").save(self.source / folder / (row["review_id"] + ".jpg"))
        self.proposals = {"proposals": [{"review_id": "review_001", "ai_proposed_stage": "VG", "ai_uncertainty": "중간",
                                         "ai_reason": "잎이 퍼짐 <script>unsafe</script>", "ai_limits": "한 시점"},
                                        {"review_id": "review_002", "ai_proposed_stage": "HI", "ai_uncertainty": "중간",
                                         "ai_reason": "속잎 컵 형태", "ai_limits": "경계 확인 필요"}]}
        self.proposal_path = self.root / "proposals.json"
        write_json(self.proposal_path, self.proposals)

    @staticmethod
    def write_csv(path, rows):
        with Path(path).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def exported_rows(self):
        return [{"review_id": row["review_id"], "split_role": row["split_role"], "draft_stage": "VG",
                 "observed_stage": "", "human_confirmed": "false", "first_human_stage": "",
                 "ai_seen_before_first_choice": "true", "blind_first_choice_recorded": "false"} for row in self.mapping]

    def test_ai_proposals_cannot_assert_human_truth(self):
        validate_proposals(self.proposals, self.mapping)
        self.proposals["proposals"][0]["human_confirmed"] = True
        with self.assertRaisesRegex(ValueError, "confirmed"):
            validate_proposals(self.proposals, self.mapping)

    def test_identity_and_existing_human_work_protected(self):
        self.proposals["proposals"][1]["review_id"] = "review_001"
        with self.assertRaises(ValueError):
            validate_proposals(self.proposals, self.mapping)
        self.proposals["proposals"][1]["review_id"] = "review_002"
        self.mapping[0]["observed_stage"] = "VG"
        with self.assertRaisesRegex(ValueError, "human work"):
            validate_proposals(self.proposals, self.mapping)

    def test_builder_hides_reference_dates_and_preserves_output(self):
        out = self.root / "built"
        result = build(self.source, self.proposal_path, out)
        page = (out / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("SECRET_REF", page)
        self.assertNotIn("bed99_SECRET", page)
        self.assertNotIn("<script>unsafe", page)
        self.assertEqual(result["human_confirmed"], 0)
        with self.assertRaisesRegex(ValueError, "preserved"):
            build(self.source, self.proposal_path, out)

    def test_image_changes_invalidate_local_saved_state_binding(self):
        first = build(self.source, self.proposal_path, self.root / "first")
        Image.new("RGB", (8, 8), "red").save(self.source / "crops/review_001.jpg")
        second = build(self.source, self.proposal_path, self.root / "second")
        self.assertNotEqual(first["dataset_id"], second["dataset_id"])

    def test_csv_dataset_binding_rejects_wrong_round(self):
        out = self.root / 'bound'
        result = build(self.source, self.proposal_path, out)
        rows = self.exported_rows()
        for row in rows:
            row['dataset_id'] = result['dataset_id']
        path = self.root / 'bound.csv'
        self.write_csv(path, rows)
        self.assertEqual(validate_export(path, out/'source_mapping.csv')['pending'], 2)
        rows[0]['dataset_id'] = 'other-round'
        self.write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, 'different review dataset'):
            validate_export(path, out/'source_mapping.csv')

    def test_only_confirmed_training_references_are_shown(self):
        refs = self.root/'refs'
        (refs/'crops').mkdir(parents=True)
        self.write_csv(refs/'source_mapping.csv', [{'review_id': 'review_007', 'image_id': 'reference',
                                                  'polygon_annotation_id': '7', 'split_role': 'train'}])
        Image.new('RGB',(8,8),'green').save(refs/'crops/review_007.jpg')
        manifest = self.root/'references.json'
        write_json(manifest, {'records': [
            {'review_id': 'review_007', 'image_id': 'reference', 'polygon_annotation_id': 7,
             'split_role': 'train', 'human_confirmed': True, 'observed_stage': 'VG'},
            {'review_id': 'review_008', 'split_role': 'val', 'human_confirmed': True, 'observed_stage': 'HE'},
            {'review_id': 'review_009', 'split_role': 'train', 'human_confirmed': False, 'observed_stage': 'HI'}]})
        out = self.root/'reference-page'
        build(self.source, self.proposal_path, out, manifest, refs)
        self.assertEqual([p.name for p in (out/'references').iterdir()], ['review_007.jpg'])
        self.assertNotIn('references/review_008', (out/'index.html').read_text(encoding='utf-8'))

    def test_pending_draft_is_not_an_observed_label(self):
        path = self.root / "export.csv"
        self.write_csv(path, self.exported_rows())
        result = validate_export(path, self.mapping_path)
        self.assertEqual(result["human_confirmed"], 0)
        self.assertEqual(result["pending"], 2)
        self.assertFalse(result["training_applied"])

    def test_invalid_truth_role_and_blinding_rejected(self):
        path = self.root / "export.csv"
        rows = self.exported_rows()
        rows[0]["observed_stage"] = "VG"
        self.write_csv(path, rows)
        with self.assertRaises(ValueError):
            validate_export(path, self.mapping_path)
        rows = self.exported_rows()
        rows[1]["split_role"] = "train"
        self.write_csv(path, rows)
        with self.assertRaises(ValueError):
            validate_export(path, self.mapping_path)
        rows = self.exported_rows()
        rows[1].update({"human_confirmed": "true", "observed_stage": "VG", "first_human_stage": "VG", "blind_first_choice_recorded": "true"})
        self.write_csv(path, rows)
        with self.assertRaises(ValueError):
            validate_export(path, self.mapping_path)

    def test_confirmation_and_unsure_counted_separately(self):
        rows = self.exported_rows()
        rows[0].update({"draft_stage": "UNSURE", "observed_stage": "UNSURE", "human_confirmed": "true"})
        rows[1].update({"observed_stage": "VG", "human_confirmed": "true", "first_human_stage": "VG",
                        "blind_first_choice_recorded": "true", "ai_seen_before_first_choice": "false"})
        path = self.root / "export.csv"
        self.write_csv(path, rows)
        result = validate_export(path, self.mapping_path)
        self.assertEqual(result["human_confirmed"], 2)
        self.assertEqual(result["confirmed_stage_candidates"], 1)
        self.assertEqual(result["confirmed_unsure"], 1)
        self.assertEqual(result["validation_blind_first_records"], 1)

    @unittest.skipUnless(shutil.which("node"), "Node required for review client contract test")
    def test_browser_confirmation_state_contract(self):
        out = self.root / "client"
        build(self.source, self.proposal_path, out)
        script = Path(__file__).with_name("review_client.test.mjs")
        result = subprocess.run(["node", str(script), str(out / "index.html")], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)

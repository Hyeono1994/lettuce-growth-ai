import csv
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from lettuce_ai.data import digest, write_json
from lettuce_ai.quality_import import FIELDS, archive, summarize, validate_csv, verify_sources


class QualityImportTests(unittest.TestCase):
    def setUp(self):
        self.record = {'review_id': 'quality_001', 'season_id': 'synthetic', 'image_id': 'photo',
                       'annotation_id': 1, 'image_sha256': 'image_hash', 'truth': 12, 'predicted': 22.5,
                       'selection_role': 'geometry_signal'}
        self.cases = {'batch_sha256': 'synthetic_batch', 'records': [self.record]}
        self.row = dict(zip(FIELDS, ['quality_001', 'synthetic_batch', 'synthetic', 'photo', '1',
                                    'image_hash', '12', '22.5', 'partial_fragment', 'true', "'=1+1"]))

    def payload(self, rows=None, fields=None):
        text = io.StringIO(newline='')
        writer = csv.DictWriter(text, fieldnames=fields or FIELDS)
        writer.writeheader()
        writer.writerows(rows if rows is not None else [self.row])
        return ('\ufeff' + text.getvalue()).encode('utf-8')

    def test_confirmed_observations_have_no_training_action(self):
        rows = validate_csv(self.payload(), self.cases)
        self.assertTrue(rows[0]['human_confirmed'])
        self.assertEqual(rows[0]['training_action'], 'none')
        self.assertEqual(rows[0]['notes_csv'], "'=1+1")
        self.assertEqual(summarize(rows)['verdict_counts'], {'partial_fragment': 1})

    def test_drafts_pending_and_unsure_are_preserved_without_exclusion(self):
        for verdict in ('', 'partial_fragment', 'unsure'):
            row = {**self.row, 'quality_verdict': verdict, 'human_confirmed': 'false'}
            rows = validate_csv(self.payload([row]), self.cases)
            summary = summarize(rows)
            self.assertEqual(summary['confirmed'], 0)
            self.assertEqual(summary['pending'], 1)
            self.assertEqual(summary['verdict_counts'], {})
        row = {**self.row, 'quality_verdict': 'unsure'}
        self.assertEqual(summarize(validate_csv(self.payload([row]), self.cases))['verdict_counts'], {'unsure': 1})

    def test_identity_truth_prediction_and_nonfinite_tampering_rejected(self):
        changes = {'review_id': 'unknown', 'batch_sha256': 'wrong', 'season_id': 'wrong',
                   'image_id': 'wrong', 'annotation_id': '2', 'image_sha256': 'wrong',
                   'truth_DAT_day1': '13', 'predicted_DAT': 'nan'}
        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_csv(self.payload([{**self.row, key: value}]), self.cases)
        for value in ('inf', '-inf', '22.5001'):
            with self.assertRaises(ValueError):
                validate_csv(self.payload([{**self.row, 'predicted_DAT': value}]), self.cases)

    def test_duplicate_missing_extra_columns_and_bad_confirmation_rejected(self):
        for rows in ([], [self.row, self.row], [{**self.row, 'human_confirmed': 'yes'}],
                     [{**self.row, 'quality_verdict': ''}], [{**self.row, 'quality_verdict': 'AI_good'}]):
            with self.assertRaises(ValueError):
                validate_csv(self.payload(rows), self.cases)
        with self.assertRaises(ValueError):
            validate_csv(self.payload(fields=FIELDS + ['extra']), self.cases)
        duplicate = deepcopy(self.cases)
        duplicate['records'].append(self.record)
        with self.assertRaises(ValueError):
            validate_csv(self.payload(), duplicate)

    def fixture(self, root):
        image = root / 'image.jpg'
        image.write_bytes(b'synthetic image')
        self.record['image_sha256'] = self.row['image_sha256'] = digest(image)
        coco = root / 'coco.json'
        write_json(coco, {'annotations': [{'id': 1, 'image_id': 9}]})
        manifest = root / 'manifest.json'
        write_json(manifest, {'coco_sha256': digest(coco), 'images': [{'image_id': 'photo',
                   'coco_image_id': 9, 'sha256': digest(image), 'relative_path': 'image.jpg'}]})
        config = {'datasets': [{'season_id': 'synthetic', 'root': str(root), 'coco': str(coco),
                              'manifest': str(manifest)}]}
        return image, coco, manifest, config

    def test_actual_image_bytes_and_polygon_binding_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, coco, manifest, config = self.fixture(root)
            self.assertEqual(len(verify_sources([self.record], config)), 1)
            image.write_bytes(b'changed image')
            with self.assertRaises(ValueError):
                verify_sources([self.record], config)

    def test_changed_coco_and_wrong_polygon_photo_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, coco, manifest, config = self.fixture(root)
            write_json(coco, {'annotations': [{'id': 1, 'image_id': 10}]})
            with self.assertRaises(ValueError):
                verify_sources([self.record], config)
            content = json.loads(manifest.read_text())
            content['coco_sha256'] = digest(coco)
            write_json(manifest, content)
            with self.assertRaises(ValueError):
                verify_sources([self.record], config)

    def test_archive_preserves_bytes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, coco, manifest, config = self.fixture(root)
            csv_path, cases_path, config_path = [root / name for name in ('input.csv', 'cases.json', 'config.json')]
            csv_path.write_bytes(self.payload())
            write_json(cases_path, self.cases)
            write_json(config_path, config)
            before = [digest(p) for p in (csv_path, cases_path, image, coco, manifest)]
            output = root / 'archive'
            summary = archive(csv_path, cases_path, config_path, output)
            self.assertEqual(summary['confirmed'], 1)
            self.assertEqual((output / 'original.csv').read_bytes(), csv_path.read_bytes())
            self.assertEqual(json.loads((output / 'audit.json').read_text())['status'], 'complete')
            with self.assertRaises(FileExistsError):
                archive(csv_path, cases_path, config_path, output)
            self.assertEqual(before, [digest(p) for p in (csv_path, cases_path, image, coco, manifest)])

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from lettuce_ai.data import digest
from lettuce_ai.dino_stage import REVISION, center_crop, fit_linear, probabilities, verify_artifact
from lettuce_ai.stage_development import development_rows, evaluate
from lettuce_ai.stage_mask_audit import pipeline_console_summary, stage_outcome, summarize
from lettuce_ai.stage_mask_adaptation import paired_training_arrays


class DinoStageTests(unittest.TestCase):
    def test_paired_training_gives_unmatched_parents_equal_weight(self):
        x, y = paired_training_arrays([
            {'truth': 'VG', 'features': {'annotation': [1., 2.], 'automatic': [2., 1.]}},
            {'truth': 'HE', 'features': {'annotation': [3., 4.]}},
        ])
        np.testing.assert_array_equal(x, [[1., 2.], [2., 1.], [3., 4.], [3., 4.]])
        np.testing.assert_array_equal(y, [0, 0, 2, 2])

    def test_auto_mask_summary_distinguishes_unmatched_from_stage_abstention(self):
        truth = 'HE'
        predictions = [None, {'stage': None}, {'stage': 'HI'}, {'stage': 'HE'}]
        rows = [{'truth': truth, 'auto_outcome': stage_outcome(truth, pred),
                 'auto_candidate': candidate}
                for pred, candidate in zip(predictions, [None, 'HE', 'HI', 'HE'])]
        result = summarize(rows, 'auto')
        self.assertEqual([result[k] for k in ('unmatched', 'abstain', 'wrong', 'correct')], [1, 1, 1, 1])
        self.assertEqual(result['emitted'], 2)
        self.assertEqual(result['argmax_correct'], 2)

    def test_pipeline_console_summary_always_reports_full_denominator_and_human_unsure(self):
        rows = [
            {'truth': 'VG', 'paired_automatic_outcome': 'correct', 'paired_automatic_candidate': 'VG'},
            {'truth': 'HI', 'paired_automatic_outcome': 'wrong', 'paired_automatic_candidate': 'HE'},
            {'truth': 'HE', 'paired_automatic_outcome': 'abstain', 'paired_automatic_candidate': 'HE'},
            {'truth': 'VG', 'paired_automatic_outcome': 'unmatched', 'paired_automatic_candidate': None},
        ]
        all_reviewed = {'paired_automatic': summarize(rows, 'paired_automatic')}
        payload = pipeline_console_summary(all_reviewed, human_unsure=15, human_fragment=2)
        self.assertEqual(payload['denominator_scope'], 'all_reviewed_full_pipeline')
        self.assertEqual(payload['human_unsure'], 15)
        self.assertEqual(payload['human_fragment'], 2)
        arm = payload['all_reviewed']['paired_automatic']
        self.assertEqual((arm['correct'], arm['wrong'], arm['abstain'], arm['unmatched'], arm['total']), (1, 1, 1, 1, 4))
        self.assertAlmostEqual(arm['accuracy'], 0.25)
        with self.assertRaises(ValueError):
            pipeline_console_summary({'bad': {'correct': 1, 'wrong': 0, 'abstain': 0, 'unmatched': 0, 'total': 2}})

    def test_vendor_integrity_rejects_code_weights_and_inventory_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); repo = root/'vendor'; repo.mkdir()
            for name in ('LICENSE', 'MODEL_CARD.md', 'backbone.py'):
                (repo/name).write_text('fixture', encoding='utf-8')
            weights = root/'weights.pth'; weights.write_bytes(b'fixture')
            artifact = {'revision': REVISION, 'model': 'dinov2_vits14', 'stated_license': 'Apache-2.0',
                        'repository_relative_path': 'vendor', 'weights_relative_path': 'weights.pth',
                        'weights_sha256': digest(weights),
                        'code_and_notice_sha256': {p.name: digest(p) for p in repo.iterdir()}}
            (root/'artifact.json').write_text(json.dumps(artifact), encoding='utf-8')
            verify_artifact(root)
            (repo/'backbone.py').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'source checksum'): verify_artifact(root)
            (repo/'backbone.py').write_text('fixture', encoding='utf-8')
            weights.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'weights checksum'): verify_artifact(root)
            weights.write_bytes(b'fixture'); (repo/'extra.py').write_text('extra', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'inventory'): verify_artifact(root)

    def test_roi_clamps_and_preserves_only_target_mask(self):
        image = Image.new('RGB', (60, 40), 'red')
        mask = np.zeros((40, 60), bool); mask[0:8, 0:10] = True
        crop, meta = center_crop(image, mask, (0, 0, 40, 30))
        self.assertEqual(meta['bounds'], [10, 5, 30, 25])
        self.assertEqual(crop.getpixel((0, 0)), (124, 116, 104))
        self.assertEqual(meta['mask_coverage'], 0)
        self.assertFalse(meta['actual_head_location_verified'])
        _, meta = center_crop(image, mask, (-10, -10, 10, 10))
        self.assertEqual(meta['bounds'], [0, 0, 5, 5])
        self.assertEqual(meta['mask_coverage'], 1)

    def test_roi_rejects_invalid_mask_box(self):
        image = Image.new('RGB', (20, 20))
        for mask, box in [(np.zeros((20, 20)), (0, 0, 10, 10)),
                          (np.ones((2, 2)), (0, 0, 10, 10)),
                          (np.ones((20, 20)), (0, 0, float('nan'), 10)),
                          (np.ones((20, 20)), (30, 30, 40, 40))]:
            with self.assertRaises(ValueError):
                center_crop(image, mask, box)

    def test_linear_uses_only_train_statistics_and_regularizes(self):
        x = np.array([[-2, 1, 4], [-1, 2, 4], [0, -1, 4], [0, -2, 4], [2, 1, 4], [1, 2, 4]], float)
        y = np.repeat([0, 1, 2], 2)
        head, info = fit_linear(x, y)
        np.testing.assert_allclose(head['mean'].numpy(), x.mean(0))
        self.assertEqual(float(head['scale'][2]), 1)
        self.assertGreater(info['initial_objective'], info['final_objective'])
        self.assertEqual(probabilities(x, head).argmax(1).tolist(), y.tolist())
        original = {k: v.clone() for k, v in head.items()}
        probabilities(np.array([[1e4, 1e4, 4]]), head)
        for k in head:
            np.testing.assert_array_equal(head[k].numpy(), original[k].numpy())
        bad = dict(head); bad['scale'] = head['scale']*0
        with self.assertRaises(ValueError): probabilities(x, bad)
        with self.assertRaises(ValueError): fit_linear(x[:2], y[:2])

    def fixture(self):
        rows = []
        for i, stage in enumerate(('VG', 'HI', 'HE', 'HE', 'UNSURE')):
            rows.append({'review_id': str(i), 'season_id': '1st', 'coco_image_id': i,
                         'polygon_annotation_id': i, 'image_sha256': str(i), 'observed_stage': stage,
                         'human_confirmed': True, 'label_source': 'human_confirmed_crop_review',
                         'split_role': 'train' if i < 3 else 'val', 'leakage_group_id': 'same_unresolved_bed'})
        protocol = {'train_ids': ['0', '1', '2'], 'diagnostic_validation_ids': ['3']}
        archived = {'train': {'predictions': [{'review_id': str(i), 'truth': s} for i, s in enumerate(('VG', 'HI', 'HE'))]},
                    'assisted_validation_diagnostic': {'predictions': [{'review_id': '3', 'truth': 'HE'}]}}
        return {'records': rows}, protocol, archived

    def test_explicit_diagnostic_adapter_does_not_assert_bed_independence(self):
        a, b = development_rows(*self.fixture())
        self.assertEqual((len(a), len(b)), (3, 1))
        self.assertEqual(a[0]['leakage_group_id'], b[0]['leakage_group_id'])

    def test_adapter_rejects_changes_and_photo_overlap(self):
        for change in ('truth', 'identity', 'photo', 'human', 'role', 'season', 'missing', 'duplicate_cohort'):
            doc, protocol, archived = self.fixture()
            if change == 'truth': doc['records'][3]['observed_stage'] = 'HI'
            if change == 'identity': doc['records'].append(copy.deepcopy(doc['records'][0]))
            if change == 'photo': doc['records'][3]['image_sha256'] = '0'
            if change == 'human': doc['records'][0]['human_confirmed'] = False
            if change == 'role': doc['records'][0]['split_role'] = 'val'
            if change == 'season': doc['records'][0]['season_id'] = '2nd'
            if change == 'missing': protocol['train_ids'].pop()
            if change == 'duplicate_cohort': protocol['train_ids'].append('0')
            with self.subTest(change=change), self.assertRaises(ValueError):
                development_rows(doc, protocol, archived)

    def test_threshold_coverage_does_not_replace_argmax_accuracy(self):
        rows = [{'review_id': str(i), 'observed_stage': s} for i, s in enumerate(('VG', 'HI', 'HE'))]
        result = evaluate(rows, [[.9, .05, .05], [.4, .35, .25], [.34, .33, .33]])
        self.assertEqual(result['correct'], 1)
        self.assertEqual(result['count'], 3)
        self.assertEqual(result['threshold_0_60']['emitted'], 1)
        self.assertEqual(result['threshold_0_60']['correct_emitted'], 1)
        self.assertEqual(result['threshold_0_60']['abstained'], 2)


if __name__ == '__main__':
    unittest.main()

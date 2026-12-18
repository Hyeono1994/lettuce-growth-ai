import copy
import unittest

import numpy as np

from lettuce_ai.photo_consensus import photo_scores, predictions, shared_error, summarize, validate_records


class PhotoConsensusTests(unittest.TestCase):
    def row(self, values, truth=10, name='a', day='day1'):
        return {'image_id': name, 'truth': truth, 'capture_date': day, 'camera_id': 'cam0',
                'crops': [{'annotation_id': i, 'predicted': value} for i, value in enumerate(values)]}

    def test_expected_subset_loss_is_not_loss_after_averaging_predictions(self):
        scores = {r['method']: r for r in photo_scores(self.row([0, 0, 20, 20]))}
        self.assertEqual(scores['expected_one']['mae_days'], 10)
        self.assertAlmostEqual(scores['expected_two_mean']['mae_days'], 20/6)
        self.assertEqual(scores['four_mean']['mae_days'], 0)
        self.assertEqual(scores['expected_one']['subset_count'], 4)
        self.assertEqual(scores['expected_two_mean']['subset_count'], 6)

    def test_common_bias_survives_more_crops_and_median(self):
        row = self.row([28, 29, 30, 29], truth=40)
        scores = {r['method']: r for r in photo_scores(row)}
        for method in ('expected_one', 'expected_two_mean', 'four_mean', 'four_median'):
            self.assertEqual(scores[method]['mae_days'], 11)
        self.assertEqual(shared_error(row), 'all_under')
        self.assertEqual(shared_error(self.row([11, 12, 13, 14])), 'all_over')
        self.assertEqual(shared_error(self.row([8, 9, 10, 11])), 'mixed_or_contains_exact')

    def test_median_resists_one_outlier_but_can_also_worsen_error(self):
        scores = {r['method']: r for r in photo_scores(self.row([10, 10, 10, 50]))}
        self.assertEqual(scores['four_median']['mae_days'], 0)
        self.assertEqual(scores['four_mean']['mae_days'], 10)
        scores = {r['method']: r for r in photo_scores(self.row([0, 12, 12, 16]))}
        self.assertEqual(scores['four_mean']['mae_days'], 0)
        self.assertEqual(scores['four_median']['mae_days'], 2)

    def test_unordered_methods_do_not_depend_on_input_order_and_two_median_is_mean(self):
        a, b = predictions([1, 3, 5, 10]), predictions([10, 5, 3, 1])
        for method in ('expected_one', 'expected_two_mean', 'four_mean', 'four_median'):
            np.testing.assert_allclose(np.sort(a[method]), np.sort(b[method]))
        self.assertEqual(np.mean([3, 10]), np.median([3, 10]))

    def test_date_balance_and_expected_squared_error_preserved(self):
        rows = []
        for name, day, values in [('a', 'day1', [0, 0, 20, 20]), ('b', 'day2', [10]*4), ('c', 'day2', [10]*4)]:
            rows.append(next(r for r in photo_scores(self.row(values, name=name, day=day)) if r['method'] == 'expected_one'))
        metric = summarize(rows)
        self.assertAlmostEqual(metric['photo_MAE_days'], 10/3)
        self.assertEqual(metric['equal_date_MAE_days'], 5)
        self.assertAlmostEqual(metric['photo_RMSE_days'], np.sqrt(100/3))
        with self.assertRaises(ValueError):
            summarize(rows+[rows[0]])

    def test_invalid_or_missing_crops_not_silently_dropped(self):
        for values in ([1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 3, float('nan')]):
            with self.assertRaises(ValueError):
                predictions(values)

    def test_historical_identity_order_and_crop_binding(self):
        import hashlib
        ids = sorted([1, 2, 3, 4], key=lambda aid: hashlib.sha256(str(aid).encode()).digest())
        row = self.row([1, 2, 3, 4])
        row['source_sha256'] = 'hash'
        for crop, aid in zip(row['crops'], ids): crop['annotation_id'] = aid
        photo = {'image_id': 'a', 'sha256': 'hash', 'truth': 10, 'capture_date': 'day1', 'camera_id': 'cam0', 'coco_image_id': 9}
        annotations = {9: [{'id': aid} for aid in ids]}
        validate_records([row], [photo], annotations)
        for key, value in [('truth', 11), ('source_sha256', 'changed'), ('camera_id', 'cam1')]:
            changed = copy.deepcopy(row); changed[key] = value
            with self.assertRaises(ValueError): validate_records([changed], [photo], annotations)
        changed = copy.deepcopy(row); changed['crops'].reverse()
        with self.assertRaises(ValueError): validate_records([changed], [photo], annotations)
        with self.assertRaises(ValueError): validate_records([], [photo], annotations)

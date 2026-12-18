import copy
import unittest

import numpy as np

from lettuce_ai.age_ablation import VARIANTS, checked_cached, checked_training, fit_subset, verify_control
from lettuce_ai.age_model import fit_ridge, ridge_predict


class AgeAblationTests(unittest.TestCase):
    def test_removed_size_columns_cannot_affect_output(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(20, 132))
        y = x[:, 0] * 3 + 20
        ids = [str(i//2) for i in range(20)]
        weights = {key: 1. for key in ids}
        for name, columns in VARIANTS.items():
            fitted = fit_subset(x, y, ids, weights, columns)
            small = fit_ridge(x[:, columns], y, ids, photo_weights=weights)
            np.testing.assert_allclose(ridge_predict(x, fitted), ridge_predict(x[:, columns], small), atol=1e-12)
            removed = sorted(set(range(132))-set(columns))
            changed = x.copy()
            changed[:, removed] += 10000
            np.testing.assert_allclose(ridge_predict(x, fitted), ridge_predict(changed, fitted), atol=1e-12)
            np.testing.assert_array_equal(fitted['coef'][removed], 0)
            self.assertEqual(len(columns), 129 if name == 'no_size' else 128)

    def test_feature_subset_contract_rejects_duplicate_invalid_columns(self):
        x = np.ones((3, 132))
        for columns in ([], [0, 0], [-1], [132], [1.5]):
            with self.assertRaises(ValueError):
                fit_subset(x, [1, 2, 3], ['a', 'b', 'c'], {'a': 1, 'b': 1, 'c': 1}, columns)

    def test_control_requires_finite_matching_values_and_same_prediction(self):
        fitted = {'mean': np.zeros(132), 'scale': np.ones(132), 'coef': np.ones(132), 'target_mean': 1.}
        x = np.zeros((4, 132))
        self.assertEqual(verify_control(x, fitted, [1.]*4), 0.)
        for expected in ([1.]*3, [float('nan')]*4, [1.01]*4):
            with self.assertRaises(ValueError):
                verify_control(x, fitted, expected)

    def fixture(self):
        photos = [{'image_id': 'a', 'coco_image_id': 1, 'target': 10, 'capture_date': 'date_a', 'width': 100, 'height': 100},
                  {'image_id': 'b', 'coco_image_id': 2, 'target': 20, 'capture_date': 'date_b', 'width': 100, 'height': 100},
                  {'image_id': 'c', 'coco_image_id': 3, 'target': 20, 'capture_date': 'date_b', 'width': 100, 'height': 100}]
        rows, anns = [], {}
        for photo in photos:
            anns[photo['coco_image_id']] = []
            for i in range(4):
                aid = photo['coco_image_id']*10+i
                rows.append({'image_id': photo['image_id'], 'annotation_id': aid, 'truth': photo['target'], 'capture_date': photo['capture_date']})
                anns[photo['coco_image_id']].append({'id': aid, 'image_id': photo['coco_image_id'], 'area': 50, 'bbox': [0, 0, 10, 10]})
        x = np.zeros((12, 132))
        x[:, -4:] = [.005, .1, .1, .5]
        cache = {'features': x, 'targets': np.array([r['truth'] for r in rows])}
        return cache, rows, photos, anns

    def test_training_preserves_order_and_date_balance(self):
        cache, rows, photos, anns = self.fixture()
        _, _, ids, weights = checked_training(cache, rows, photos, anns)
        self.assertEqual(ids, ['a']*4+['b']*4+['c']*4)
        self.assertEqual(weights['a'], weights['b']+weights['c'])
        for mutation in ('target', 'order', 'geometry', 'duplicate'):
            c, r, p, a = copy.deepcopy((cache, rows, photos, anns))
            if mutation == 'target': c['targets'][0] += 1
            elif mutation == 'order': r[0]['image_id'] = 'b'
            elif mutation == 'geometry': c['features'][0, -1] = .2
            else: r[1] = r[0]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                checked_training(c, r, p, a)

    def test_development_cache_rejects_identity_or_dimension_change(self):
        photo = {'image_id': 'a', 'sha256': 'hash', 'truth': 10, 'capture_date': 'date'}
        original = {'crops': [{'annotation_id': 1}, {'annotation_id': 2}]}
        row = {'image_id': 'a', 'source_sha256': 'hash', 'truth': 10, 'capture_date': 'date',
               'annotation_ids': [1, 2], 'features': np.zeros((2, 132)).tolist()}
        self.assertEqual(checked_cached(row, photo, original).shape, (2, 132))
        for key, value in [('image_id', 'b'), ('annotation_ids', [2, 1]), ('truth', 11),
                           ('source_sha256', 'changed'), ('features', [[0]*131]*2)]:
            with self.assertRaises(ValueError):
                checked_cached({**row, key: value}, photo, original)

import copy
import unittest

import numpy as np

from lettuce_ai.age_model import fit_ridge, ridge_predict
from lettuce_ai.photo_age import ARCHITECTURE, card_valid, pool_features, score_photos


class PhotoAgeTests(unittest.TestCase):
    def fixture(self):
        x = np.random.default_rng(7).normal(size=(8, 132))
        records = [{'image_id': str(i//4), 'annotation_id': i, 'truth': 10+i//4,
                    'capture_date': 'day'+str(i//4)} for i in range(8)]
        return x, records

    def test_pooling_is_within_photo_and_invariant_to_crop_order(self):
        x, records = self.fixture()
        pooled, photos = pool_features(x, records)
        np.testing.assert_allclose(pooled, np.stack([x[:4].mean(0), x[4:].mean(0)]))
        changed, other = pool_features(x[[3, 2, 1, 0, 7, 6, 5, 4]], [records[i] for i in [3, 2, 1, 0, 7, 6, 5, 4]])
        np.testing.assert_allclose(pooled, changed)
        self.assertEqual(photos, other)
        self.assertEqual([r['group_size'] for r in photos], [4, 4])

    def test_same_linear_model_commutes_with_mean_pooling(self):
        x, records = self.fixture()
        fitted = fit_ridge(x, [r['truth'] for r in records], [r['image_id'] for r in records])
        pooled, _ = pool_features(x, records)
        expected = ridge_predict(x, fitted).reshape(2, 4).mean(1)
        np.testing.assert_allclose(ridge_predict(pooled, fitted), expected, rtol=0, atol=1e-12)

    def test_rejects_mixed_truth_date_missing_and_duplicate_crops(self):
        for mutation in ('truth', 'date', 'missing', 'duplicate', 'nonfinite'):
            x, records = self.fixture()
            if mutation == 'truth': records[1]['truth'] += 1
            elif mutation == 'date': records[1]['capture_date'] = 'another'
            elif mutation == 'missing': x, records = x[:-1], records[:-1]
            elif mutation == 'duplicate': records[1] = copy.deepcopy(records[0])
            else: x[0, 0] = np.nan
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): pool_features(x, records)

    def test_group_card_cannot_be_confused_with_individual_model(self):
        card = {'architecture': ARCHITECTURE, 'trained': True,
                'output_scope': 'single_photo_group_not_individual_stage_or_age',
                'training_bag_size': 4, 'age_basis': 'DAT', 'day_origin': 1}
        self.assertTrue(card_valid(card))
        for key, value in [('architecture', 'local_resnet50_crop_dat_ridge'), ('output_scope', 'individual'),
                           ('training_bag_size', 8), ('day_origin', 0), ('trained', False)]:
            self.assertFalse(card_valid({**card, key: value}))

    def test_photo_scores_keep_raw_predictions_and_all_photos(self):
        _, records = self.fixture()
        _, photos = pool_features(np.zeros((8, 132)), records)
        scores = score_photos(photos, [-2, 50])
        self.assertEqual(len(scores), 2)
        self.assertEqual(scores[0]['prediction_DAT'], -2)
        self.assertEqual(scores[0]['mae_days'], 12)
        with self.assertRaises(ValueError): score_photos(photos, [10])

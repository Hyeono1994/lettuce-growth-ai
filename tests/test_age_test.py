import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

from lettuce_ai.age_test import aggregate, preflight, prepare_output, select_polygons
from lettuce_ai.data import coco_rle, write_json


class LockedAgeTestTests(unittest.TestCase):
    def lock_fixture(self):
        plan = {'status':'locked_before_test_pixels','test_season':'2nd','no_test_tuning':True,
                'age_basis':'DAT','day_origin':1,'classification_evaluated':False,
                'detection_or_mask_AP_evaluated':False,'weights_sha256':'fixed','model_version':'synthetic',
                'source_encoder_sha256':'fixed','max_polygons_per_photo':4,'mask_min_area_px':256,
                'box_min_edge_px':8,'max_mask_fraction':.5}
        card = {'weights_sha256':'fixed','model_version':'synthetic','protocol_mode':'cross_season_train_only',
                'validation_photo_count':0,'age_basis':'DAT','day_origin':1,'binary_source_sha256':'fixed'}
        mapping = {'plan':plan,'run/final.model-card.json':card,
                   'run/protocol.json':{'max_crops_per_photo':4,'mask_min_area_px':256}}
        cfg = {'test_plan':'plan','run_dir':'run','binary_weights':'encoder'}
        return plan,mapping,cfg

    def test_changed_model_is_rejected_before_test_pixels(self):
        _,mapping,cfg = self.lock_fixture()
        with patch('lettuce_ai.age_test.read',side_effect=lambda p:mapping[Path(p).as_posix()]), \
             patch('lettuce_ai.age_test.digest',return_value='changed'):
            with self.assertRaisesRegex(ValueError,'checkpoint lineage'):
                preflight(cfg)

    def test_changed_crop_recipe_is_rejected_before_test_pixels(self):
        plan,mapping,cfg = self.lock_fixture();plan['max_polygons_per_photo']=8
        with patch('lettuce_ai.age_test.read',side_effect=lambda p:mapping[Path(p).as_posix()]), \
             patch('lettuce_ai.age_test.digest',return_value='fixed'):
            with self.assertRaisesRegex(ValueError,'selection differs'):
                preflight(cfg)

    def test_date_weighting_and_crop_correlation_are_explicit(self):
        records = [
            {'image_id':'a','truth':10,'capture_date':'2026-01-01','crops':[{'annotation_id':1,'predicted':12.},{'annotation_id':2,'predicted':14.}]},
            {'image_id':'b','truth':10,'capture_date':'2026-01-01','crops':[{'annotation_id':3,'predicted':10.}]},
            {'image_id':'c','truth':30,'capture_date':'2026-01-02','crops':[{'annotation_id':4,'predicted':22.}]},
            {'image_id':'d','truth':30,'capture_date':'2026-01-02','crops':[]},
        ]
        result = aggregate(records,{'fixed':20.},[15,25])
        self.assertEqual(result['covered_photos'],3)
        self.assertEqual(result['unavailable_photos'],1)
        self.assertAlmostEqual(result['metrics']['photo_mean']['mae_days'],11/3)
        self.assertAlmostEqual(result['equal_date_mean_mae_days'],4.75)
        self.assertAlmostEqual(result['metrics']['photo_balanced_crop']['mae_days'],11/3)
        self.assertEqual(result['range_breakdown']['below_training_range']['photo_mean']['count'],2)
        self.assertEqual(result['range_breakdown']['above_training_range']['photo_mean']['count'],1)
        self.assertIsNone(result['range_breakdown']['within_training_range'])
        self.assertEqual(result['baselines']['fixed']['mae_days'],10.)

    def test_raw_invalid_day_is_not_silently_removed_to_improve_error(self):
        result = aggregate([{'image_id':'a','truth':10,'capture_date':'x',
                             'crops':[{'annotation_id':1,'predicted':-2.}]}],{'fixed':10.},[15,42])
        self.assertEqual(result['raw_predictions_below_DAT1'],1)
        self.assertEqual(result['metrics']['photo_mean']['mae_days'],12.)

    def test_selection_is_fixed_by_annotation_id_without_stage_or_truth(self):
        mask = np.zeros((64,64),bool);mask[10:26,10:26]=True
        anns = [{'id':n,'bbox':[10,10,16,16],'area':256,'segmentation':coco_rle(mask),'category_id':n%3+1} for n in range(10)]
        plan = {'mask_min_area_px':256,'max_mask_fraction':.5,'box_min_edge_px':8,'max_polygons_per_photo':4}
        a = select_polygons(Image.new('RGB',(64,64)),anns,plan)[2]
        b = select_polygons(Image.new('RGB',(64,64)),list(reversed(anns)),plan)[2]
        self.assertEqual(a,b);self.assertEqual(len(a),4)
        self.assertEqual(select_polygons(Image.new('RGB',(64,64)),[],plan)[2],[])

    def test_resume_requires_identical_fingerprint_and_completed_run_is_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'eval'
            prepare_output(out,{'model':'fixed'})
            with self.assertRaisesRegex(ValueError,'resume'):
                prepare_output(out,{'model':'fixed'})
            prepare_output(out,{'model':'fixed'},resume=True)
            with self.assertRaisesRegex(ValueError,'identical'):
                prepare_output(out,{'model':'changed'},resume=True)
            write_json(out/'metrics.json',{'done':True})
            with self.assertRaisesRegex(ValueError,'completed'):
                prepare_output(out,{'model':'fixed'},resume=True)

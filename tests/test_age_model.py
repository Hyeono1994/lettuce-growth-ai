import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lettuce_ai.age import label_row
from lettuce_ai.age_model import (AgePredictor, checked_partitions, fit_ridge, geometry, load_season_only,
                                  regression_metrics, ridge_predict, summarize)


class AgeModelTests(unittest.TestCase):
    def fixture(self):
        cfg = {'confirmed':True,'basis':'DAT','day_origin':1,'capture_date_source':'filename',
               'confirmation':{'source':'user_message'},'seasons':{
                   '1st':{'confirmed':True,'transplant_date':'2025-01-01'}}}
        split = {}
        labels = {'age_basis':'DAT','day_origin':1,'records':[]}
        for role,bed,day in [('train','bed01','02'),('val','bed02','04')]:
            name = f'{bed}_202501{day}_100000_cam0'
            row = {'season_id':'1st','image_id':name,'relative_path':f'{name}.jpg',
                   'capture_date':f'2025-01-{day}','sha256':role,'leakage_group_id':bed}
            split[role] = [row]
            labels['records'].append({**label_row(row,cfg),'split_role':role,'leakage_group_id':bed})
        return cfg,split,labels

    def test_age_targets_checked_against_confirmation_and_split(self):
        cfg,split,labels = self.fixture()
        self.assertEqual(checked_partitions(labels,split,cfg)['val'][0]['target'],4)
        labels['records'][0]['ground_truth_age_days'] = 100
        with self.assertRaisesRegex(ValueError,'ground truth'):
            checked_partitions(labels,split,cfg)
        cfg,split,labels = self.fixture()
        labels['records'].append(copy.deepcopy(labels['records'][0]))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            checked_partitions(labels,split,cfg)

    def test_group_leakage_and_second_season_blocked(self):
        cfg,split,labels = self.fixture()
        split['val'][0]['leakage_group_id'] = 'bed01'
        labels['records'][1]['leakage_group_id'] = 'bed01'
        with self.assertRaisesRegex(ValueError,'overlap'):
            checked_partitions(labels,split,cfg)
        cfg,split,labels = self.fixture()
        split['train'][0]['season_id'] = '2nd'
        with self.assertRaisesRegex(ValueError,'first-season'):
            checked_partitions(labels,split,cfg)

    def test_photo_weighting_invariant_to_repeated_crops(self):
        x = np.array([[0.,1.],[2.,1.],[4.,1.]])
        y = [10.,20.,30.]
        a = fit_ridge(x,y,['a','b','c'])
        b = fit_ridge(np.concatenate([x,x[:1],x[:1]]),y+[10.,10.],['a','b','c','a','a'])
        np.testing.assert_allclose(ridge_predict(x,a),ridge_predict(x,b),atol=1e-10)
        self.assertTrue(np.isfinite(a['coef']).all())
        with self.assertRaises(ValueError):
            fit_ridge(x,[10.,20.,float('nan')],['a','b','c'])

    def test_date_balancing_changes_intercept_with_train_only_weights(self):
        x = np.zeros((3,2));y = [10.,10.,30.]
        fitted = fit_ridge(x,y,['a','b','c'],photo_weights={'a':.75,'b':.75,'c':1.5})
        np.testing.assert_allclose(ridge_predict(x,fitted),[20.,20.,20.])
        with self.assertRaises(ValueError):
            fit_ridge(x,y,['a','b','c'],photo_weights={'a':1.})

    def test_season_loader_uses_all_first_season_without_fabricated_validation(self):
        from test_training import synthetic_bundle
        from lettuce_ai.data import digest, write_json
        from lettuce_ai.split_audit import season_only_plan
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);dataset_path = synthetic_bundle(root)
            dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
            manifests = [json.loads(Path(s['manifest']).read_text(encoding='utf-8')) for s in dataset['datasets']]
            frozen = json.loads(Path(dataset['split_file']).read_text(encoding='utf-8'))
            age_cfg = {'confirmed':True,'basis':'DAT','day_origin':1,'capture_date_source':'filename',
                       'confirmation':{'source':'user_message'},'seasons':{
                           '1st':{'confirmed':True,'transplant_date':'2025-11-01'},
                           '2nd':{'confirmed':True,'transplant_date':'2026-01-01'}}}
            write_json(root/'age-config.json',age_cfg)
            labels = {'config_sha256':digest(root/'age-config.json'),
                      'records':[label_row(r,age_cfg) for m in manifests for r in m['images']]}
            write_json(root/'ages.json',labels)
            plan = season_only_plan(manifests,frozen)
            plan.update(parent_split_sha256=digest(Path(dataset['split_file'])),
                        age_labels_sha256=digest(root/'ages.json'),
                        source_manifest_sha256=[digest(Path(s['manifest'])) for s in dataset['datasets']])
            write_json(root/'plan.json',plan)
            cfg = {'dataset_config':str(dataset_path),'season_plan':str(root/'plan.json'),
                   'age_config':str(root/'age-config.json'),'age_labels':str(root/'ages.json')}
            _,parts,sources = load_season_only(cfg)
            self.assertEqual(set(parts),{'train'})
            self.assertEqual(len(parts['train']),2)
            self.assertEqual(set(sources),{'1st'})
            plan['val'] = plan['train'][:1];write_json(root/'plan.json',plan)
            with self.assertRaisesRegex(ValueError,'no-validation'):
                load_season_only(cfg)

    def test_metrics_and_aggregation_do_not_count_photos_as_independent_crops(self):
        m = regression_metrics([10.,20.],[12.,18.])
        self.assertEqual(m['mae_days'],2.)
        self.assertEqual(m['rmse_days'],2.)
        self.assertEqual(m['bias_days'],0.)
        rows = [{'image_id':'a','truth':10.,'predicted':12.},
                {'image_id':'a','truth':10.,'predicted':14.},
                {'image_id':'b','truth':20.,'predicted':20.}]
        result = summarize(rows)
        self.assertEqual(result['photo_mean']['count'],2)
        self.assertEqual(result['photo_mean']['mae_days'],1.5)
        self.assertEqual(result['photo_balanced_crop']['mae_days'],1.5)

    def test_geometry_uses_relative_size_not_position_or_metadata(self):
        m = np.zeros((100,200),bool);m[10:30,20:60] = True
        np.testing.assert_allclose(geometry(m,[20,10,60,30],(200,100)),[.04,.2,.2,1.])
        with self.assertRaises(ValueError):
            geometry(m,[-1,10,60,30],(200,100))

    def test_runtime_small_masks_abstain_and_range_is_flagged_without_clipping(self):
        from PIL import Image
        predictor = AgePredictor.__new__(AgePredictor)
        predictor.card = {'day_origin':1,'training_target_range':[10,30]}
        predictor.version = 'synthetic'
        predictor.encoder = None;predictor.projection = None;predictor.device = 'cpu'
        predictor.fitted = {'mean':np.array([0.]),'scale':np.array([1.]),
                            'coef':np.array([1.]),'target_mean':np.array(0.)}
        mask = np.zeros((100,100),bool);mask[:20,:20] = True
        with patch('lettuce_ai.age_model.feature_batch',return_value=np.array([[35.]])):
            result = predictor.predict(Image.new('RGB',(100,100)),[mask],[[0,0,20,20]])
        self.assertEqual(result[0]['age_days'],35.)
        self.assertTrue(result[0]['age_outside_training_range'])
        mask[:,:] = False;mask[:2,:2] = True
        self.assertIsNone(predictor.predict(Image.new('RGB',(100,100)),[mask],[[0,0,2,2]])[0]['age_days'])
        self.assertEqual(predictor.predict(Image.new('RGB',(100,100)),[],[]),[])

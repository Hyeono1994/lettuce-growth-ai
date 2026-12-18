import copy
import json
import tempfile
import unittest
from pathlib import Path

from lettuce_ai.age import build,label_row,validate_config
from lettuce_ai.data import write_json


class AgeTests(unittest.TestCase):
    def config(self):
        return {'confirmed':True,'basis':'DAT','day_origin':1,'capture_date_source':'filename',
                'confirmation':{'source':'user_message'},
                'seasons':{'1st':{'confirmed':True,'transplant_date':'2033-11-15','end_date':'2033-12-26'},
                           '2nd':{'confirmed':True,'transplant_date':'2034-03-07','end_date':None}}}

    def row(self,stamp='20331128',season='1st'):
        key=f'bed01_{stamp}_090000_cam0'
        return {'image_id':key,'season_id':season,'relative_path':f'folder-date-is-not-truth/{key}.jpg',
                'capture_date':f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}','sha256':'a'*64}

    def test_confirmed_one_based_dates_and_elapsed_days(self):
        cfg=self.config()
        for stamp,expected in [('20331115',1),('20331128',14),('20331213',29),('20331226',42)]:
            r=label_row(self.row(stamp),cfg)
            self.assertEqual(r['ground_truth_age_days'],expected)
            self.assertEqual(r['elapsed_days_after_transplant'],expected-1)
            self.assertIsNone(r['age_prediction_days'])
        self.assertEqual(label_row(self.row('20340307','2nd'),cfg)['ground_truth_age_days'],1)
        self.assertEqual(label_row(self.row('20340421','2nd'),cfg)['ground_truth_age_days'],46)

    def test_zero_based_only_when_explicit(self):
        cfg=self.config();cfg['day_origin']=0
        self.assertEqual(label_row(self.row('20331115'),cfg)['ground_truth_age_days'],0)
        cfg['day_origin']=True
        with self.assertRaises(ValueError):validate_config(cfg)

    def test_unconfirmed_missing_dates_or_source_not_allowed(self):
        cfg=self.config();cfg['confirmed']=False
        with self.assertRaises(ValueError):label_row(self.row(),cfg)
        cfg=self.config();cfg['seasons']['1st']['confirmed']=False
        with self.assertRaises(ValueError):validate_config(cfg)
        cfg=self.config();cfg['capture_date_source']='folder'
        with self.assertRaises(ValueError):validate_config(cfg)
        with self.assertRaises(ValueError):label_row(self.row(season='unknown'),self.config())

    def test_before_transplant_after_end_and_metadata_mismatch_rejected(self):
        for stamp in ['20331114','20331227']:
            with self.assertRaises(ValueError):label_row(self.row(stamp),self.config())
        row=self.row();row['capture_date']='2033-11-29'
        with self.assertRaises(ValueError):label_row(row,self.config())
        row=self.row();row['relative_path']='different.jpg'
        with self.assertRaises(ValueError):label_row(row,self.config())

    def test_event_is_metadata_not_stage_label(self):
        cfg=self.config();cfg['seasons']['1st']['events']=[{'event':'heading_reported','date':'2033-12-13'}]
        r=label_row(self.row('20331213'),cfg)
        self.assertNotIn('observed_stage',r)
        cfg['seasons']['1st']['events'][0]['date']='2033-11-14'
        with self.assertRaises(ValueError):validate_config(cfg)

    def test_sidecar_preserves_inputs_roles_and_merges_matching_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=root/'config.json';manifest=root/'manifest.json';split=root/'split.json'
            row=self.row();frozen={**row,'leakage_group_id':'1st:bed01'}
            write_json(cfg,self.config());write_json(manifest,{'images':[row]});write_json(split,{'train':[frozen]})
            before=manifest.read_bytes();out=root/'labels'
            result=build(cfg,[manifest,manifest],split,out)
            self.assertEqual(result['image_count'],1);self.assertEqual(result['matching_copies_merged'],1)
            self.assertEqual(manifest.read_bytes(),before)
            saved=json.loads((out/'age-labels.json').read_text(encoding='utf-8'))['records'][0]
            self.assertEqual(saved['split_role'],'train');self.assertEqual(saved['ground_truth_age_days'],14)
            with self.assertRaises(ValueError):build(cfg,[manifest],split,out)
            write_json(split,{'train':[frozen],'val':[copy.deepcopy(frozen)]})
            with self.assertRaises(ValueError):build(cfg,[manifest],split,root/'other')

import copy
import unittest
import numpy as np
from PIL import Image
from lettuce_ai.stage import masked_crop, metrics, partitions


class StageTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for i, stage in enumerate(('VG','HI','HE','VG'),1):
            rows.append({'review_id':f'review_{i:03d}', 'season_id':'1st','coco_image_id':i,'polygon_annotation_id':i,
                         'split_role':'train' if i<4 else 'val','leakage_group_id':f'group{i}',
                         'human_confirmed':True,'label_source':'human_confirmed_crop_review','observed_stage':stage,
                         'first_human_stage':stage,'blind_first_choice_recorded':i==4,'ai_seen_before_first_choice':i<4})
        return {'records':rows}

    def test_only_human_training_and_preserved_validation(self):
        a,b,c=partitions(self.fixture())
        self.assertEqual((len(a),len(b),len(c)),(3,1,1))
        self.assertTrue(all(r['split_role']=='train' for r in a))

    def test_duplicate_truth_and_group_leakage_rejected(self):
        doc=self.fixture();doc['records'].append(copy.deepcopy(doc['records'][0]))
        with self.assertRaises(ValueError):partitions(doc)
        doc=self.fixture();doc['records'][0]['human_confirmed']=False
        with self.assertRaises(ValueError):partitions(doc)
        doc=self.fixture();doc['records'][3]['leakage_group_id']='group1'
        with self.assertRaises(ValueError):partitions(doc)

    def test_changed_or_ai_first_labels_not_in_primary(self):
        doc=self.fixture();doc['records'][3]['ai_seen_before_first_choice']=True
        with self.assertRaisesRegex(ValueError,'blind-first'):partitions(doc)
        doc=self.fixture();doc['records'][3]['first_human_stage']='HE'
        with self.assertRaisesRegex(ValueError,'blind-first'):partitions(doc)

    def test_second_season_rejected(self):
        doc=self.fixture();doc['records'][0]['season_id']='2nd'
        with self.assertRaises(ValueError):partitions(doc)

    def test_masked_crop_removes_other_plants_and_handles_border(self):
        im=Image.new('RGB',(100,100),'red'); mask=np.zeros((100,100),bool);mask[1:30,1:30]=True
        crop=masked_crop(im,mask,(1,1,30,30))
        self.assertEqual(crop.getpixel((5,5)),(255,0,0))
        self.assertEqual(crop.getpixel((40,40)),(124,116,104))
        with self.assertRaises(ValueError):masked_crop(im,np.zeros((100,100),bool),(1,1,30,30))

    def test_confusion_has_all_classes_even_without_predictions(self):
        m=metrics([0,1,2],[0,0,0])
        self.assertEqual(m['count'],3);self.assertEqual(m['correct'],1)
        self.assertEqual(m['per_class']['HE']['recall'],0)

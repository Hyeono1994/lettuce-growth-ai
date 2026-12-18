import base64
import contextlib
import io
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from lettuce_ai.inference import Analyzer, age_evaluation_summary
from lettuce_ai.roi_late_audit import FRAME_SIZE, inside_growing_area


class TensorStub:
    """Only for rendering-contract tests; never used by the application."""
    def __init__(self, values):
        self.values = np.array(values)

    def cpu(self):
        return self

    def to(self, device):
        return self

    def permute(self, *axes):
        return TensorStub(self.values.transpose(axes))

    def tolist(self):
        return self.values.tolist()

    def numpy(self):
        return self.values


class InferenceContractTests(unittest.TestCase):
    def test_growing_area_preserves_lower_plants_for_cam2_and_unknown_frames(self):
        lower_detection = (300, 1650, 500, 1910)
        near_edge = (300, 1450, 500, 1690)
        self.assertFalse(inside_growing_area('cam1', FRAME_SIZE, lower_detection))
        self.assertFalse(inside_growing_area('cam0', FRAME_SIZE, lower_detection))
        self.assertFalse(inside_growing_area('cam1', FRAME_SIZE, near_edge))
        self.assertTrue(inside_growing_area('cam0', FRAME_SIZE, near_edge))
        self.assertTrue(inside_growing_area('cam2', FRAME_SIZE, lower_detection))
        self.assertTrue(inside_growing_area('unknown', FRAME_SIZE, lower_detection))
        self.assertTrue(inside_growing_area('cam1', (1280, 720), lower_detection))

    def test_test_summary_is_bound_to_weights_and_annotated_crop_task(self):
        report = {'model_version':'synthetic','weights_sha256':'fixed','model_updated':False,'test_used_for_tuning':False,
                  'classification_evaluated':False,'detection_or_mask_AP_evaluated':False,
                  'metrics':{'photo_mean':{'mae_days':4.}},'equal_date_mean_mae_days':5.,'covered_photos':10,'total_photos':10}
        result = age_evaluation_summary(report,'synthetic','fixed')
        self.assertEqual(result['equal_date_mean_mae_days'],5.)
        self.assertIn('not_end_to_end',result['scope'])
        with self.assertRaisesRegex(ValueError,'frozen model'):
            age_evaluation_summary(report,'synthetic','different')
        report['classification_evaluated']=True
        with self.assertRaises(ValueError):
            age_evaluation_summary(report,'synthetic','fixed')

    def test_nonfinite_or_negative_evaluation_errors_are_rejected(self):
        report = {'model_version':'synthetic','weights_sha256':'fixed','model_updated':False,'test_used_for_tuning':False,
                  'classification_evaluated':False,'detection_or_mask_AP_evaluated':False,
                  'metrics':{'photo_mean':{'mae_days':float('nan')}},'equal_date_mean_mae_days':5.,'covered_photos':10,'total_photos':10}
        with self.assertRaisesRegex(ValueError,'finite'):
            age_evaluation_summary(report,'synthetic','fixed')

    def test_optional_age_prediction_is_separate_from_mask_score_and_date_truth(self):
        analyzer=Analyzer();analyzer.task='lettuce_instance_segmentation';analyzer.research=True
        prediction={'labels':TensorStub([1]),'scores':TensorStub([.9]),'boxes':TensorStub([[0,0,7,7]]),'masks':TensorStub(np.ones((1,1,8,8)))}
        analyzer.model=lambda images:[prediction]
        class AgeStub:
            def predict(self,image,masks,boxes):
                return [{'age_days':22.4,'age_basis':'DAT','age_day_origin':1,'age_model_version':'synthetic',
                         'age_status':'predicted_research_uncalibrated','age_outside_training_range':False}]
        analyzer.age_predictor=AgeStub()
        analyzer.data_integrity_warning='synthetic identity warning'
        fake_torch=types.SimpleNamespace(from_numpy=TensorStub,inference_mode=contextlib.nullcontext)
        with patch.dict(sys.modules,{'torch':fake_torch}):
            result=analyzer.analyze(Image.new('RGB',(8,8)))
        row=result['instances'][0]
        self.assertEqual(row['age_days'],22.4)
        self.assertEqual(row['age_day_origin'],1)
        self.assertEqual(row['score'],.9)
        self.assertIsNone(row['stage'])
        self.assertIn('age_model_version',result['csv'])
        self.assertNotIn('ground_truth_age_days',row)
        self.assertEqual(result['data_integrity_warning'],'synthetic identity warning')
        self.assertIn('synthetic identity warning',result['message'])

    def test_two_stage_predictions_keep_detector_score_separate_and_age_null(self):
        analyzer=Analyzer();analyzer.task='instance_segmentation_with_crop_stage';analyzer.research=True
        prediction={'labels':TensorStub([1]),'scores':TensorStub([.9]),'boxes':TensorStub([[0,0,7,7]]),'masks':TensorStub(np.ones((1,1,8,8)))}
        analyzer.model=lambda images:[prediction]
        class StageStub:
            def predict(self,image,masks,boxes):
                return [{'stage':'HI','stage_score':.65,'stage_status':'predicted_research_uncalibrated','stage_model_version':'synthetic'}]
        analyzer.stage_predictor=StageStub()
        fake_torch=types.SimpleNamespace(from_numpy=TensorStub,inference_mode=contextlib.nullcontext)
        with patch.dict(sys.modules,{'torch':fake_torch}):
            result=analyzer.analyze(Image.new('RGB',(8,8)))
        row=result['instances'][0]
        self.assertEqual(row['stage'],'HI');self.assertEqual(row['score'],.9);self.assertEqual(row['stage_score'],.65)
        self.assertIsNone(row['age_days']);self.assertIn('stage_score',result['csv'])

    def test_binary_masks_do_not_create_growth_stage_predictions(self):
        analyzer = Analyzer()
        analyzer.task = "lettuce_instance_segmentation"
        analyzer.research = True
        masks = np.ones((1, 1, 8, 8), dtype=np.float32)
        prediction = {"labels": TensorStub([1]), "scores": TensorStub([0.9]),
                      "boxes": TensorStub([[0, 0, 7, 7]]), "masks": TensorStub(masks)}
        analyzer.model = lambda images: [prediction]
        analyzer.version = "synthetic-binary-contract"
        fake_torch = types.SimpleNamespace(from_numpy=TensorStub, inference_mode=contextlib.nullcontext)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            result = analyzer.analyze(Image.new("RGB", (8, 8)), 0.5)
        self.assertIsNone(result["instances"][0]["stage"])
        self.assertEqual(result["instances"][0]["class_name"], "lettuce")
        self.assertIn("lettuce,,unavailable_individual_labels_unverified", result["csv"])
        self.assertTrue(result["research_mode"])

    def test_mask_overlay_csv_and_null_age(self):
        analyzer = Analyzer()
        masks = np.zeros((2, 1, 32, 32), dtype=np.float32)
        masks[0, 0, 12:28, 12:28] = 1
        masks[1, 0, 1:4, 1:4] = 1
        prediction = {"labels": TensorStub([1, 3]), "scores": TensorStub([0.9, 0.2]),
                      "boxes": TensorStub([[12, 12, 28, 28], [1, 1, 4, 4]]), "masks": TensorStub(masks)}
        analyzer.model = lambda images: [prediction]
        analyzer.version = "synthetic-contract-test"
        fake_torch = types.SimpleNamespace(from_numpy=TensorStub, inference_mode=contextlib.nullcontext)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            result = analyzer.analyze(Image.new("RGB", (32, 32), (0, 0, 0)), 0.5)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["instances"]), 1)
        self.assertEqual(result["instances"][0]["stage"], "VG")
        self.assertEqual(result["instances"][0]["mask_area_px"], 256)
        self.assertIsNone(result["instances"][0]["age_days"])
        self.assertEqual(len(result["csv"].splitlines()), 2)
        rendered = Image.open(io.BytesIO(base64.b64decode(result["overlay"].split(",")[1])))
        self.assertEqual(rendered.size, (32, 32))
        self.assertNotEqual(rendered.getpixel((20, 25)), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()

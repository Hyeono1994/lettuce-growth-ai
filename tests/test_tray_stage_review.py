import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lettuce_ai.data import write_json
from lettuce_ai.training_data import read_json
from lettuce_ai.tray_stage_review import score


class TrayReviewScoreTests(unittest.TestCase):
    def test_misses_and_abstentions_count_against_stage_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = [{'stage': 'VG'}, None, {'stage': None}, {'stage': 'HE'}]
            cases = [{'id': f'T{i}', 'prediction': prediction} for i, prediction in enumerate(model)]
            write_json(root/'frozen-predictions.json', {'batch': 'example', 'cases': cases})
            csv = root/'human.csv'
            csv.write_text('batch,id,human_stage\nexample,T0,VG\nexample,T1,HI\nexample,T2,HE\nexample,T3,FRAGMENT\n',
                           encoding='utf-8')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                score(root, csv)
            result = read_json(root/'human-stage-score.json')
            self.assertEqual(result['stage_denominator'], 3)
            self.assertEqual(result['accuracy_including_misses_and_abstentions'], 1/3)
            self.assertEqual(result['counts'], {'correct': 1, 'unmatched': 1, 'abstain': 1, 'not_scoreable': 1})
            self.assertEqual(result['human_unsure'], 0)
            self.assertEqual(result['human_fragment'], 1)
            console = json.loads(buf.getvalue().strip())
            self.assertEqual(console['denominator_scope'], 'all_reviewed_full_pipeline')
            self.assertEqual(console['human_unsure'], 0)
            self.assertEqual(console['human_fragment'], 1)
            self.assertEqual(console['all_reviewed']['tray_auto'],
                             {'correct': 1, 'wrong': 0, 'abstain': 1, 'unmatched': 1, 'total': 3, 'accuracy': 1/3})

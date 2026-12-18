"""Offline CPU inference contract check on one diagnostic crop per human stage."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from lettuce_ai.data import digest, inside, write_json
from lettuce_ai.dino_stage import DinoStagePredictor, MODES
from lettuce_ai.stage import CLASSES
from lettuce_ai.training_data import decode_rle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    source = json.loads(Path(cfg['source_config']).read_text(encoding='utf-8'))
    out = Path(cfg['run_dir']); result_path = out/'offline-inference-check.json'
    if result_path.exists():
        raise ValueError('preserve previous inference check')
    document = json.loads(Path(source['review_manifest']).read_text(encoding='utf-8'))
    plan = json.loads((out/'plan.json').read_text(encoding='utf-8'))
    metrics = json.loads((out/'metrics.json').read_text(encoding='utf-8'))
    eligible = [r for r in document['records'] if r['review_id'] in plan['diagnostic_ids']]
    selected = [next(r for r in eligible if r['observed_stage'] == stage) for stage in CLASSES]
    coco = json.loads(Path(source['coco']).read_text(encoding='utf-8'))
    anns = {a['id']: a for a in coco['annotations']}
    torch.set_num_threads(4)
    results = {}
    with patch('torch.hub.load_state_dict_from_url', side_effect=AssertionError('network prohibited')), \
            patch('urllib.request.urlopen', side_effect=AssertionError('network prohibited')):
        for mode in MODES:
            try:
                DinoStagePredictor(out/(mode+'.pth'), cfg['backbone_dir'])
            except ValueError:
                pass
            else:
                raise AssertionError('research opt-in guard failed')
            predictor = DinoStagePredictor(out/(mode+'.pth'), cfg['backbone_dir'], allow_research=True)
            checks = []
            expected = {r['review_id']: r for r in metrics[mode]['diagnostic']['predictions']}
            for row in selected:
                path = inside(source['source_root'], row['source_relative_path'])
                if digest(path) != row['image_sha256']:
                    raise ValueError('source changed')
                with Image.open(path) as image:
                    ann = anns[row['polygon_annotation_id']]
                    x, y, w, h = ann['bbox']; mask = decode_rle(ann['segmentation'], image.width, image.height)
                    pred = predictor.predict(image, [mask], [(x, y, x+w, y+h)])[0]
                ref = expected[row['review_id']]
                delta = abs(pred['stage_score']-ref['stage_score'])
                if pred['stage_candidate'] != ref['predicted'] or delta > .0001:
                    raise AssertionError('saved-head CPU/GPU inference mismatch')
                checks.append({'review_id': row['review_id'], 'human_stage': row['observed_stage'],
                               'candidate': pred['stage_candidate'], 'score_delta': delta})
            results[mode] = checks
    write_json(result_path, {'offline_load_and_predict_passed': True, 'research_opt_in_guard_passed': True,
                            'selection': 'first diagnostic record per human stage, not correctness selected',
                            'network_download_functions_blocked': True, 'device': 'cpu', 'results': results})
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()

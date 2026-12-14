"""Compare whole and central crop features with the same paired stage labels."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from lettuce_ai.data import digest, write_json
from lettuce_ai.dino_stage import DinoStagePredictor, center_crop, encode_crops, fit_linear, probabilities
from lettuce_ai.inference import Analyzer
from lettuce_ai.stage import CLASSES, masked_crop
from lettuce_ai.stage_development import development_rows
from lettuce_ai.stage_mask_adaptation import collect_views, paired_training_arrays
from lettuce_ai.stage_mask_audit import BOX_KEYS, DETECTION_SCORE, STAGE_SCORE, mask_ious, stage_outcome
from lettuce_ai.training_data import decode_rle, read_json
from lettuce_ai.tray_stage_review import FRAME_SIZE, get_image, index_coco, positioned


def prediction(embedding, head):
    probs = probabilities(embedding[None], head)[0]
    candidate = CLASSES[int(probs.argmax())]
    score = float(probs.max())
    return {'stage': candidate if score >= STAGE_SCORE else None, 'candidate': candidate, 'score': score}


def run(out):
    torch.set_num_threads(4)
    cfg = read_json('config/local-stage-pretrained-v001.json')
    source = read_json(cfg['source_config'])
    historic = Path(source['run_dir'])
    parent = Path('runs/stage-mask-adaptation-v001')
    whole_path = parent/'paired-mask.pth'
    train_plan = read_json(parent/'plan.json')
    tray = Path('reports/tray-stage-review-v001')
    tray_plan = read_json(tray/'plan.json')
    assert digest(whole_path) == tray_plan['stage_head_sha256']
    train, _ = development_rows(read_json(source['review_manifest']), read_json(historic/'protocol.json'),
                                read_json(historic/'metrics.json'))
    assert [r['review_id'] for r in train] == train_plan['train_ids']
    assert digest(Path(source['review_manifest'])) == train_plan['inputs_sha256'][source['review_manifest']]
    assert digest(Path(source['binary_weights'])) == tray_plan['detector_sha256']
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'plan.json', {'train_ids':train_plan['train_ids'],
        'candidates':['frozen whole baseline', 'center only', 'whole plus center'],
        'view': 'same bbox-center square, edge half of longest side; masks with neutral background',
        'training': 'same 61 paired annotation/automatic cases, L2 .01 and fixed optimizer',
        'evaluation': 'already inspected 18 example development cohort; never used to fit',
        'stage_score': STAGE_SCORE, 'whole_sha256': digest(whole_path),
        'review_sha256': digest(tray/'reviewed-human.csv')})
    device = cfg.get('device','cuda')
    detector = Analyzer(source['binary_weights'],device,allow_research=True)
    base = DinoStagePredictor(whole_path,cfg['backbone_dir'],device,allow_research=True)
    obs = collect_views(train,source,detector,base.model,device,include_center=True)
    old = {r['review_id']:r for r in read_json(parent/'training-matches.json')}
    for r in obs:
        prev = old[r['review_id']]
        if r['detection_id'] != prev['detection_id'] or (r['mask_iou'] is not None and
                abs(r['mask_iou']-prev['mask_iou'])>1e-5):
            raise ValueError('fixed training match changed')
    x_whole, y = paired_training_arrays(obs)
    x_center, y2 = paired_training_arrays(obs,'center_features')
    np.testing.assert_array_equal(y,y2)
    center_head, fit_center = fit_linear(x_center,y)
    mixed_head, fit_mixed = fit_linear(np.concatenate((x_whole,x_center),axis=1),y)
    saved = out/'whole-center.pth'
    torch.save(mixed_head,saved)
    card = read_json(whole_path.with_suffix('.model-card.json'))
    matched_by_class = dict(Counter(r['truth'] for r in obs if r['detection_id'] is not None))
    card.update(feature_mode='whole_center', model_version=out.name,
                weights_sha256=digest(saved), parent_head_sha256=digest(whole_path),
                matched_auto_training={**fit_mixed, 'training_parents':len(train),
                                       'matched_training_by_class':matched_by_class})
    write_json(saved.with_suffix('.model-card.json'),card)
    write_json(out/'fit.json',{'center':fit_center,'whole_center':fit_mixed,
                               'matched_training_views': sum(r['detection_id'] is not None for r in obs)})
    print('Fixed candidates fit; starting the 18-case comparison',flush=True)

    reviewed = read_json(tray/'human-stage-score.json')
    assert reviewed['review_csv_sha256'] == digest(tray/'reviewed-human.csv')
    actual = {r['annotation_id']:r for r in reviewed['cases']}
    coco = Path('data/processed/yolo-pilot-v001/2nd/coco.json')
    assert digest(coco)==tray_plan['source_coco_sha256']
    images, annotations = index_coco(coco)
    results = []
    for photo in tray_plan['sample']:
        im = get_image(source['source_root'],images[photo['photo_id']],photo['photo_sha256'])
        detected,masks = detector.detect(im,DETECTION_SCORE)
        by_ann = {a['id']:a for a in annotations[photo['photo_id']]}
        for annotation_id in photo['annotation_ids']:
            row = actual[annotation_id]
            old = row['prediction']
            record = {'id':row['id'],'human':row['human'],'model':{}}
            results.append(record)
            if not old:
                continue
            p = old['detection_id']-1
            box = tuple(detected[p][key] for key in BOX_KEYS)
            reference = decode_rle(by_ann[annotation_id]['segmentation'], *FRAME_SIZE)
            iou = float(mask_ious([reference],[masks[p]])[0,0])
            assert positioned(box) and abs(iou-old['mask_iou'])<1e-5
            whole = masked_crop(im,masks[p],box)
            central, meta = center_crop(im,masks[p],box)
            w,c = encode_crops(base.model,[whole,central],device)
            record['center_mask_coverage'] = meta['mask_coverage']
            record['model'] = {'whole':prediction(w,base.head),
                               'center':prediction(c,center_head),
                               'whole_center':prediction(np.concatenate((w,c)),mixed_head)}
            baseline = record['model']['whole']
            assert baseline['stage']==old['stage'] and abs(baseline['score']-old['stage_score'])<.0001
    assert len(results)==18
    metrics = {}
    for view in ('whole','center','whole_center'):
        counts, classes, advanced = Counter(), {stage:Counter() for stage in CLASSES}, 0
        for r in results:
            human = r['human']
            if human not in CLASSES:
                continue
            p = r['model'].get(view)
            outcome = stage_outcome(human,p)
            counts[outcome] += 1
            classes[human][outcome] += 1
            advanced += int(human=='VG' and p is not None and p['stage'] in ('HI','HE'))
        metrics[view] = {'overall':dict(counts),'by_human_stage':{k:dict(v) for k,v in classes.items()},
                         'VG_advanced_to_HI_or_HE':advanced}
    write_json(out/'results.json',{'metrics':metrics,'cases':results})
    print(json.dumps(metrics),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    run(parser.parse_args().out)


if __name__=='__main__':
    main()

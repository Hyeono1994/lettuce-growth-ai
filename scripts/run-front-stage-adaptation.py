"""Test whether a few confirmed front-tray examples improve HI classification."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import torch

from lettuce_ai.data import digest, write_json
from lettuce_ai.dino_stage import DinoStagePredictor, encode_crops, fit_linear, probabilities
from lettuce_ai.inference import Analyzer
from lettuce_ai.stage import CLASSES, masked_crop
from lettuce_ai.stage_development import development_rows
from lettuce_ai.stage_mask_adaptation import collect_views, paired_training_arrays
from lettuce_ai.stage_mask_audit import BOX_KEYS, DETECTION_SCORE, STAGE_SCORE, mask_ious, stage_outcome
from lettuce_ai.training_data import decode_rle, read_json
from lettuce_ai.tray_stage_review import FRAME_SIZE, annotation_box, get_image, index_coco, positioned

REPORTS = Path('reports')
SECOND = Path('data/processed/yolo-pilot-v001/2nd')


def confirmed_additions(manifest, annotations, expected_hashes):
    records = []
    for version, stage in [('004','VG'), ('003','HE'), ('006','HI')]:
        root = REPORTS/f'stage-boundary-review-v{version}'
        plan_path = root/'plan.json'
        prediction_path = root/'frozen-predictions.json'
        plan = read_json(plan_path)
        actual = read_json(root/'human-observations.json')
        if (actual['batch'] != plan['batch'] or actual['plan_sha256'] != digest(plan_path)
                or actual['prediction_artifact_sha256'] != digest(prediction_path)
                or not plan['front_only'] or plan['camera'] != 'cam1'):
            raise ValueError('confirmed front-tray review provenance changed')
        if any(plan[key] != value for key,value in expected_hashes.items()):
            raise ValueError('frozen review model or COCO source differs')
        frozen = read_json(prediction_path)
        assert frozen['batch'] == actual['batch']
        assert len(frozen['cases']) == len(actual['cases']) == 2
        for row, expected in zip(actual['cases'],frozen['cases'],strict=True):
            aid = row['annotation_id']
            ann = annotations[aid]
            image = manifest[ann['image_id']]
            meta = plan.get('cases')
            sha = plan['source_sha256'] if meta is None else next(
                item['photo_sha256'] for item in meta if item['annotation_id']==aid)
            if (row['human']['stage'] != stage or row['prediction'] is None or sha != image['sha256']
                    or row['annotation_id'] != expected['annotation_id'] or row['prediction'] != expected['prediction']
                    or not image['image_id'].endswith('_cam1') or not positioned(annotation_box(ann))):
                raise ValueError('reviewed add-on case altered or outside the front tray')
            records.append({'id': f'{version}-{row["id"]}', 'human': row['human'],
                            'annotation_id': aid, 'photo_id': ann['image_id'], 'sha': sha,
                            'prediction': row['prediction']})
    assert len({r['annotation_id'] for r in records}) == len(records)
    return records


def capture_features(records, images, annotations, source, detector, backbone, device):
    groups = defaultdict(list)
    for r in records:
        groups[r['photo_id']].append(r)
    observations = {}
    for pid, rows in groups.items():
        assert len({r['sha'] for r in rows}) == 1
        im = get_image(source, images[pid], rows[0]['sha'])
        detections, masks = detector.detect(im,DETECTION_SCORE)
        crops, use = [], []
        for row in rows:
            aid = row['annotation_id']
            ann = annotations[aid]
            assert ann['image_id'] == pid
            ref = decode_rle(ann['segmentation'], *FRAME_SIZE)
            views = {}
            observations[row['id']] = {'features':views, 'truth':row['human']['stage']}
            if row.get('use_annotation',False):
                crops.append(masked_crop(im,ref,annotation_box(ann)))
                use.append((views,'annotation'))
            saved = row['prediction']
            if saved is None:
                continue
            p = saved['detection_id']-1
            auto_box = tuple(detections[p][name] for name in BOX_KEYS)
            overlap = float(mask_ious([ref], [masks[p]])[0,0])
            if not positioned(auto_box) or abs(overlap-saved['mask_iou']) > 1e-5:
                raise ValueError('frozen bright-tray detection changed')
            crops.append(masked_crop(im,masks[p],auto_box))
            use.append((views,'automatic'))
        for (views,name), value in zip(use,encode_crops(backbone,crops,device),strict=True):
            views[name] = value
    return [observations[r['id']] for r in records]


def evaluate(records, features, heads):
    predictions = []
    for row, obs in zip(records,features,strict=True):
        record = {'id':row['id'],'truth':row['human']['stage'],'models':{}}
        predictions.append(record)
        for name,head in heads.items():
            if 'automatic' not in obs['features']:
                record['models'][name] = {'outcome':'unmatched'}
                continue
            probs = probabilities(obs['features']['automatic'][None],head)[0]
            stage = CLASSES[int(probs.argmax())] if probs.max() >= STAGE_SCORE else None
            result = {'stage':stage, 'score':float(probs.max())}
            if name=='existing':
                frozen = row['prediction']
                if stage != frozen['stage'] or abs(result['score']-frozen['stage_score']) > .0001:
                    raise ValueError('frozen whole-stage baseline did not reproduce')
            record['models'][name] = {**result,'outcome':stage_outcome(record['truth'],result)}
    return predictions


def summarize(rows, names):
    return {name:{
        'overall':dict(Counter(r['models'][name]['outcome'] for r in rows)),
        'by_stage':{stage:dict(Counter(r['models'][name]['outcome'] for r in rows if r['truth']==stage))
                    for stage in CLASSES},
        'HI_as_HE':sum(r['truth']=='HI' and r['models'][name].get('stage')=='HE' for r in rows),
        'VG_as_HI_or_HE':sum(r['truth']=='VG' and r['models'][name].get('stage') in ('HI','HE') for r in rows),
    } for name in names}


def run(out):
    torch.set_num_threads(4)
    cfg = read_json('config/local-stage-pretrained-v001.json')
    source = read_json(cfg['source_config'])
    historical = Path(source['run_dir'])
    parent = Path('runs/stage-mask-adaptation-v001')
    whole_path = parent/'paired-mask.pth'
    parent_plan = read_json(parent/'plan.json')
    historic, _ = development_rows(read_json(source['review_manifest']),read_json(historical/'protocol.json'),
                                    read_json(historical/'metrics.json'))
    assert [r['review_id'] for r in historic] == parent_plan['train_ids']
    assert digest(Path(source['review_manifest']))==parent_plan['inputs_sha256'][source['review_manifest']]
    assert digest(Path(source['coco']))==parent_plan['inputs_sha256'][source['coco']]
    images, grouped = index_coco(SECOND/'coco.json')
    annotations = {r['id']:r for group in grouped.values() for r in group}
    manifest = {r['coco_image_id']:r for r in read_json(SECOND/'manifest.json')['images']}
    identities = {'source_coco_sha256':digest(SECOND/'coco.json'),
                  'detector_sha256':digest(Path(source['binary_weights'])),
                  'stage_head_sha256':digest(whole_path)}
    additions = confirmed_additions(manifest, annotations, identities)
    for row in additions:
        row['use_annotation'] = True
    tray = REPORTS/'tray-stage-review-v001'
    tray_plan = read_json(tray/'plan.json')
    assert all(tray_plan[name]==value for name,value in identities.items())
    reviewed = read_json(tray/'human-stage-score.json')
    assert reviewed['review_csv_sha256']==digest(tray/'reviewed-human.csv')
    diagnostic = [{'id':r['id'],'human':{'stage':r['human']},
                   'annotation_id':r['annotation_id'],'photo_id':annotations[r['annotation_id']]['image_id'],
                   'sha':r['photo_sha256'],'prediction':r['prediction']} for r in reviewed['cases']]
    assert len(diagnostic)==18
    assert all(r['sha']==manifest[r['photo_id']]['sha256'] for r in diagnostic)
    if {r['sha'] for r in additions} & {r['sha'] for r in diagnostic}:
        raise ValueError('shared exact source image between fit and diagnostic')
    transplant = date.fromisoformat(read_json('config/local-age.json')['seasons']['2nd']['transplant_date'])
    def dat(row):
        return (date.fromisoformat(manifest[row['photo_id']]['captured_at'][:10])-transplant).days+1
    added_days = {dat(r) for r in additions}
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'plan.json',{
        **identities,'historic_training_ids':parent_plan['train_ids'],
        'additions':additions,'additions_dat':sorted(added_days),
        'training_arms':['existing','VG_HE_controls','VG_HE_plus_HI'],
        'training_rule':'same frozen whole features, annotation and matched automatic view per label, L2 .01',
        'evaluation_scope':'18 previously observed stage-development cases; different exact source images, plant identity unresolved',
        'diagnostic_ids':[r['id'] for r in diagnostic],'stage_threshold':STAGE_SCORE,
        'diagnostic_reference_sha256':digest(tray/'human-stage-score.json'),
        'calendar_date_used_for_dependency_report_only':True,
    })
    device = cfg.get('device','cuda')
    detector = Analyzer(source['binary_weights'],device,allow_research=True)
    baseline = DinoStagePredictor(whole_path,cfg['backbone_dir'],device,allow_research=True)
    historic_features = collect_views(historic,source,detector,baseline.model,device)
    matches = {r['review_id']:r for r in read_json(parent/'training-matches.json')}
    for row in historic_features:
        old = matches[row['review_id']]
        if row['detection_id'] != old['detection_id'] or (row['mask_iou'] is not None and
                abs(row['mask_iou']-old['mask_iou'])>1e-5):
            raise ValueError('original training mask pairing changed')
    new_features = capture_features(additions,images,annotations,source['source_root'],detector,baseline.model,device)
    sets = {'VG_HE_controls':[r for r in new_features if r['truth']!='HI'],
            'VG_HE_plus_HI':new_features}
    heads = {'existing':baseline.head}
    fits = {}
    for name,items in sets.items():
        x,y = paired_training_arrays(historic_features+items)
        heads[name], fits[name] = fit_linear(x,y)
        weights = out/(name+'.pth')
        torch.save(heads[name],weights)
        card = read_json(whole_path.with_suffix('.model-card.json'))
        card.pop('matched_auto_training', None)
        card.update(
            model_version=f'{out.name}-{name}',
            weights_sha256=digest(weights),
            prototype_fit=fits[name],
            training_count=len(historic_features) + len(items),
            parent_head_sha256=identities['stage_head_sha256'],
            second_season_confirmed_training_count=len(items),
            diagnostic_count=len(diagnostic),
            diagnostic_scope='Previously reviewed second-season front-tray development data',
        )
        write_json(weights.with_suffix('.model-card.json'),card)
    write_json(out/'fits.json',fits)
    print('Fixed candidates saved; evaluating the recorded 18-case development set',flush=True)
    test = capture_features(diagnostic,images,annotations,source['source_root'],detector,baseline.model,device)
    results = evaluate(diagnostic,test,heads)
    added_fit = evaluate(additions,new_features,heads)
    separate_days = [r for r,info in zip(results,diagnostic,strict=True) if dat(info) not in added_days]
    summary = {'diagnostic_18':summarize(results,heads),
               'diagnostic_other_dates':summarize(separate_days,heads),'other_date_count':len(separate_days),
               'training_examples_only':summarize(added_fit,heads)}
    write_json(out/'results.json',{'summary': summary, 'diagnostic_cases':results,'training_cases':added_fit})
    print(json.dumps(summary),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    run(parser.parse_args().out)


if __name__ == '__main__':
    main()

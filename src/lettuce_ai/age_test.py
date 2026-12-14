"""One locked cross-season DAT evaluation on annotated polygon crops."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .age import label_row
from .age_model import AgePredictor, feature_batch, geometry, regression_metrics, ridge_predict, summarize
from .data import digest, inside, write_json
from .training_data import decode_rle


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def preflight(cfg):
    plan = read(cfg['test_plan'])
    run = Path(cfg['run_dir'])
    weights = run/'final.pth'
    card = read(weights.with_suffix('.model-card.json'))
    training = read(run/'protocol.json')
    if (plan.get('status')!='locked_before_test_pixels' or plan.get('test_season')!='2nd'
        or plan.get('no_test_tuning') is not True or plan.get('age_basis')!='DAT' or plan.get('day_origin')!=1
        or plan.get('classification_evaluated') is not False or plan.get('detection_or_mask_AP_evaluated') is not False):
        raise ValueError('locked DAT-only second-season evaluation required')
    if (plan.get('weights_sha256')!=digest(weights) or card.get('weights_sha256')!=plan['weights_sha256']
        or card.get('model_version')!=plan.get('model_version')
        or card.get('protocol_mode')!='cross_season_train_only'
        or card.get('validation_photo_count')!=0 or card.get('age_basis')!='DAT' or card.get('day_origin')!=1
        or card.get('binary_source_sha256')!=plan.get('source_encoder_sha256')
        or digest(Path(cfg['binary_weights']))!=plan['source_encoder_sha256']):
        raise ValueError('model/checkpoint lineage differs from locked plan')
    if (plan.get('max_polygons_per_photo')!=training.get('max_crops_per_photo')
        or plan.get('mask_min_area_px')!=training.get('mask_min_area_px')
        or plan.get('box_min_edge_px')!=8 or plan.get('max_mask_fraction')!=.5):
        raise ValueError('polygon selection differs from frozen training recipe')
    if (training.get('second_season_pixels_used') is not False
        or training.get('age_config_sha256')!=digest(Path(cfg['age_config']))
        or training.get('season_plan_sha256')!=digest(Path(cfg['season_plan']))
        or card.get('training_plan_sha256')!=training['season_plan_sha256']):
        raise ValueError('training provenance or confirmed dates changed')
    labels = read(cfg['age_labels'])
    if plan.get('age_labels_sha256')!=digest(Path(cfg['age_labels'])) or training['age_labels_sha256']!=plan['age_labels_sha256']:
        raise ValueError('age target sidecar changed')
    age_cfg = read(cfg['age_config'])
    if labels['config_sha256']!=digest(Path(cfg['age_config'])):
        raise ValueError('age confirmation changed')
    index = {(r['season_id'],r['image_id']):r for r in labels['records']}
    if len(index)!=len(labels['records']):
        raise ValueError('duplicate age identity')
    dataset = read(cfg['dataset_config'])
    season_plan = read(cfg['season_plan'])
    specs = {s['season_id']:s for s in dataset['datasets']}
    if set(specs)!={'1st','2nd'} or season_plan.get('val')!=[]:
        raise ValueError('preserve first-season training and locked second-season test')
    first = read(specs['1st']['manifest'])
    manifest_path = Path(specs['2nd']['manifest'])
    manifest = read(manifest_path)
    if (digest(manifest_path)!=plan.get('test_manifest_sha256')
        or len(manifest['images'])!=plan.get('test_photo_count')
        or season_plan['train']!=first['images'] or season_plan['test']!=manifest['images']):
        raise ValueError('season membership or test manifest differs from frozen plan')
    expected_hashes = [digest(Path(s['manifest'])) for s in dataset['datasets']]
    if season_plan['source_manifest_sha256']!=expected_hashes:
        raise ValueError('source manifest changed')
    training_hashes = {r['sha256'] for r in first['images']}
    if training_hashes & {r['sha256'] for r in manifest['images']}:
        raise ValueError('same photo in training and test seasons')
    train_targets = []
    photos = []
    for rows,season in ((first['images'],'1st'),(manifest['images'],'2nd')):
        for row in rows:
            if row['season_id']!=season:
                raise ValueError('manifest contains wrong season')
            expected = label_row(row,age_cfg)
            actual = index[(season,row['image_id'])]
            if any(actual.get(k)!=v for k,v in expected.items()):
                raise ValueError('test DAT target differs from confirmed filename dates')
            if season=='1st':
                train_targets.append(expected['ground_truth_age_days'])
            else:
                photos.append({**row,'truth':expected['ground_truth_age_days']})
    baselines = {'constant_training_photo_median':float(np.median(train_targets)),
                 'constant_unique_training_date_median':float(np.median(sorted(set(train_targets))))}
    if plan.get('baselines')!=baselines or card.get('training_target_range')!=[min(train_targets),max(train_targets)]:
        raise ValueError('baseline or training target range differs from first-season labels')
    spec = specs['2nd']
    coco_path = Path(spec['coco'])
    if digest(coco_path)!=manifest['coco_sha256']:
        raise ValueError('test annotation file changed')
    coco = read(coco_path)
    images = {r['id']:r for r in coco['images']}
    if len(images)!=len(coco['images']) or len(images)!=len(photos):
        raise ValueError('duplicate or missing COCO image')
    annotations,ids = defaultdict(list),set()
    for ann in coco['annotations']:
        if ann['id'] in ids or ann['image_id'] not in images or ann.get('iscrowd',0)!=0:
            raise ValueError('duplicate/orphan/crowd annotation')
        ids.add(ann['id']);annotations[ann['image_id']].append(ann)
    for row in photos:
        image = images[row['coco_image_id']]
        if image['file_name']!=row['relative_path'] or (image['width'],image['height'])!=(row['width'],row['height']):
            raise ValueError('COCO and source manifest identity differ')
    fingerprint = {'test_plan_sha256':digest(Path(cfg['test_plan'])),'weights_sha256':digest(weights),
                   'test_coco_sha256':digest(coco_path),'test_manifest_sha256':digest(manifest_path),
                   'training_protocol_sha256':digest(run/'protocol.json'),
                   'training_config_sha256':digest(Path(cfg['training_config'])),
                   'age_labels_sha256':digest(Path(cfg['age_labels'])),
                   'implementation_sha256':{name:digest(Path(__file__).with_name(name+'.py'))
                                             for name in ('age_test','age_model','stage','data','training_data')}}
    return plan,card,photos,Path(spec['root']),annotations,fingerprint


def select_polygons(image,annotations,plan):
    masks,boxes,selected = [],[],[]
    skipped = Counter()
    for ann in sorted(annotations,key=lambda a:hashlib.sha256(str(a['id']).encode()).digest()):
        if ann['area'] < plan['mask_min_area_px']:
            skipped['small_annotation']+=1;continue
        x,y,w,h = ann['bbox'];box = [x,y,x+w,y+h]
        mask = decode_rle(ann['segmentation'],image.width,image.height).astype(bool)
        values = geometry(mask,box,image.size)
        if int(mask.sum())!=ann['area']:
            skipped['area_mismatch']+=1;continue
        if (values[0] > plan['max_mask_fraction'] or w < plan['box_min_edge_px'] or h < plan['box_min_edge_px']):
            skipped['unusable_geometry']+=1;continue
        masks.append(mask);boxes.append(box);selected.append(ann['id'])
        if len(selected)==plan['max_polygons_per_photo']:
            break
    return masks,boxes,selected,dict(skipped)


def aggregate(records,baselines,training_range):
    crops = []
    for r in records:
        crops.extend({'image_id':r['image_id'],'truth':r['truth'],'predicted':c['predicted'],
                      'annotation_id':c['annotation_id'],'capture_date':r['capture_date']} for c in r['crops'])
    if not crops:
        return {'covered_photos':0,'total_photos':len(records),'metrics':None,'baselines':None}
    result = summarize(crops)
    days = {d: summarize([r for r in crops if r['capture_date']==d])['photo_mean']
            for d in sorted({r['capture_date'] for r in crops})}
    covered = [r for r in records if r['crops']]
    baseline_metrics = {}
    for name,value in baselines.items():
        by_date = defaultdict(list)
        for r in covered:by_date[r['capture_date']].append(r['truth'])
        baseline_metrics[name] = {**regression_metrics([r['truth'] for r in covered],[value]*len(covered)),
                                 'constant_days':value,
                                 'equal_date_mean_mae_days':float(np.mean([np.mean(np.abs(np.array(y)-value)) for y in by_date.values()]))}
    low,high = training_range
    ranges = {}
    for name,predicate in [('below_training_range',lambda y:y<low),('within_training_range',lambda y:low<=y<=high),
                           ('above_training_range',lambda y:y>high)]:
        subset = [r for r in crops if predicate(r['truth'])]
        ranges[name] = {k:v for k,v in summarize(subset).items() if k not in ('predictions','photos')} if subset else None
    return {'total_photos':len(records),'covered_photos':len(covered),'unavailable_photos':len(records)-len(covered),
            'polygon_crop_count':len(crops),'date_count':len(days),
            'metrics':{k:result[k] for k in ('photo_mean','photo_balanced_crop')},
            'equal_date_mean_mae_days':float(np.mean([v['mae_days'] for v in days.values()])),
            'per_date':days,'range_breakdown':ranges,'training_target_range':training_range,
            'baselines':baseline_metrics,'photos':result['photos'],
            'raw_predictions_below_DAT1':sum(r['predicted']<1 for r in crops),
            'raw_prediction_range':[min(r['predicted'] for r in crops),max(r['predicted'] for r in crops)],
            'prediction_handling':'raw finite ridge outputs, no clipping or removal by truth/range; runtime may abstain below DAT1',
            'scope':'cross-season annotated polygon crops; not detection/mask AP, not stage classification, not independent plants'}


def prepare_output(out,fingerprint,resume=False):
    out = Path(out)
    if out.exists():
        if (out/'metrics.json').exists():
            raise ValueError('locked test already completed; read its report instead of rerunning')
        if not resume or not (out/'fingerprint.json').exists() or read(out/'fingerprint.json')!=fingerprint:
            raise ValueError('resume requires identical locked model, sources and implementation')
    else:
        if resume:
            raise ValueError('no prior evaluation to resume')
        out.mkdir(parents=True)
        write_json(out/'fingerprint.json',fingerprint)
    return out


def evaluate(config_path,resume=False):
    import torch
    cfg = read(config_path)
    plan,card,photos,root,annotations,fingerprint = preflight(cfg)
    out = prepare_output(cfg['evaluation_dir'],fingerprint,resume)
    torch.set_num_threads(4)
    predictor = AgePredictor(Path(cfg['run_dir'])/'final.pth',cfg.get('device','cuda'),allow_research=True)
    usage = out/'test-consumption.json'
    write_json(usage,{'status':'started','test_season':'2nd','plan_sha256':fingerprint['test_plan_sha256'],
                      'weights_sha256':card['weights_sha256'],'test_access_authorized':True,
                      'warning':'evaluation began; do not tune on this test and call it an unused independent test'})
    journal = out/'photos.jsonl'
    records = []
    if journal.exists():
        # Completed lines are durable. A truncated final write is retained as an error.
        records = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()]
    if len(records)>len(photos):
        raise ValueError('evaluation journal exceeds locked photo list')
    for row,record in zip(photos,records):
        if (record['image_id']!=row['image_id'] or record['source_sha256']!=row['sha256']
            or record['truth']!=row['truth']):
            raise ValueError('journal identity differs from locked test order')
    with journal.open('a',encoding='utf-8',newline='\n') as file:
        for n,row in enumerate(photos[len(records):],start=len(records)):
            path = inside(root,row['relative_path'])
            if digest(path)!=row['sha256']:
                raise ValueError('test source photo changed')
            with Image.open(path) as source:
                image = source.convert('RGB')
            if image.size!=(row['width'],row['height']):
                raise ValueError('test source dimensions changed')
            masks,boxes,ids,skipped = select_polygons(image,annotations.get(row['coco_image_id'],[]),plan)
            values = ridge_predict(feature_batch(predictor.encoder,predictor.projection,image,masks,boxes,predictor.device),predictor.fitted) if ids else []
            if not np.isfinite(values).all():
                raise ValueError('nonfinite model output; do not silently remove failures')
            record = {'image_id':row['image_id'],'source_sha256':row['sha256'],'capture_date':row['capture_date'],
                      'truth':row['truth'],'camera_id':row.get('camera_id'),'polygon_candidates':len(annotations.get(row['coco_image_id'],[])),
                      'selection_skips':skipped,'status':'ok' if ids else 'unavailable_no_usable_annotation',
                      'crops':[{'annotation_id':a,'predicted':float(v)} for a,v in zip(ids,values)]}
            file.write(json.dumps(record,ensure_ascii=False)+'\n');file.flush()
            records.append(record)
            if (n+1)%100==0 or n+1==len(photos):
                print(json.dumps({'test_photos_done':n+1,'total':len(photos)}),flush=True)
    result = aggregate(records,plan['baselines'],card['training_target_range'])
    result.update(model_version=card['model_version'],weights_sha256=card['weights_sha256'],
                  test_plan_sha256=fingerprint['test_plan_sha256'],model_updated=False,test_used_for_tuning=False,
                  classification_evaluated=False,detection_or_mask_AP_evaluated=False)
    if digest(Path(cfg['run_dir'])/'final.pth')!=fingerprint['weights_sha256']:
        raise ValueError('model changed during evaluation')
    write_json(out/'metrics.json',result)
    write_json(usage,{'status':'completed','photos_processed':len(records),'test_season':'2nd',
                      'weights_sha256':card['weights_sha256'],'test_plan_sha256':fingerprint['test_plan_sha256'],
                      'test_used_for_tuning':False,'warning':'test evaluated; future changes based on its errors need a new independent test'})
    print(json.dumps({k:v for k,v in result.items() if k not in ('photos','per_date')},ensure_ascii=False),flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    evaluate(args.config,args.resume)


if __name__=='__main__':
    main()

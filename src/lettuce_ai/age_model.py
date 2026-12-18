"""Pilot DAT regression from frozen local RGB crop features and mask geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .age import label_row, validate_config
from .data import digest, inside, write_json
from .stage import masked_crop, tensor_image


def regression_metrics(truth, predicted, weights=None):
    y, p = np.asarray(truth, dtype=float), np.asarray(predicted, dtype=float)
    if y.ndim != 1 or not len(y) or y.shape != p.shape or not np.isfinite([y, p]).all():
        raise ValueError('matching finite regression vectors required')
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != y.shape or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('positive finite evaluation weights required')
    error = p-y
    return {'count': len(y), 'mae_days': float(np.average(abs(error), weights=w)),
            'rmse_days': float(np.sqrt(np.average(error**2, weights=w))),
            'bias_days': float(np.average(error, weights=w))}


def fit_ridge(features, targets, image_ids, alpha=10., photo_weights=None):
    """One unit of total weight per photo, independent of its crop count."""
    x, y = np.asarray(features, dtype=float), np.asarray(targets, dtype=float)
    if (x.ndim != 2 or not len(x) or y.shape != (len(x),) or len(image_ids) != len(x)
        or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError('finite training data and positive ridge alpha required')
    counts = Counter(image_ids)
    if photo_weights is not None and (set(photo_weights)!=set(counts)
        or any(not np.isfinite(v) or v <= 0 for v in photo_weights.values())):
        raise ValueError('positive finite weight for every training photo required')
    w = np.array([(photo_weights[k] if photo_weights is not None else 1)/counts[k] for k in image_ids])
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x-mean)**2, axis=0, weights=w))
    scale[scale < 1e-8] = 1
    target_mean = float(np.average(y, weights=w))
    z = (x-mean)/scale
    coef = np.linalg.solve(z.T @ (w[:, None]*z) + alpha*np.eye(x.shape[1]),
                           z.T @ (w*(y-target_mean)))
    return {'mean': mean, 'scale': scale, 'coef': coef, 'target_mean': np.array(target_mean)}


def ridge_predict(features, fitted):
    return (np.asarray(features)-fitted['mean'])/fitted['scale'] @ fitted['coef'] + fitted['target_mean']


def geometry(mask, box, size):
    width, height = size
    x1, y1, x2, y2 = map(float, box)
    area = int(np.asarray(mask, dtype=bool).sum())
    if (width <= 0 or height <= 0 or not np.isfinite([x1,y1,x2,y2]).all()
        or x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1 or area <= 0):
        raise ValueError('valid nonempty mask and in-image box required')
    return [area/(width*height), (x2-x1)/width, (y2-y1)/height, area/((x2-x1)*(y2-y1))]


def usable_geometry(values, box):
    return values[0] <= .5 and box[2]-box[0] >= 8 and box[3]-box[1] >= 8


def checked_partitions(labels, split, age_config):
    validate_config(age_config)
    if labels.get('age_basis') != 'DAT' or labels.get('day_origin') != age_config['day_origin']:
        raise ValueError('age basis/origin mismatch')
    index = {(r['season_id'], r['image_id']): r for r in labels['records']}
    if len(index) != len(labels['records']):
        raise ValueError('duplicate age label identity')
    parts = {}
    for role in ('train','val'):
        parts[role] = []
        for row in split[role]:
            if row['season_id'] != '1st':
                raise ValueError('only first-season development images allowed')
            label = index[(row['season_id'], row['image_id'])]
            expected = label_row(row, age_config)
            if label.get('split_role') != role or any(label.get(k) != v for k,v in expected.items()):
                raise ValueError('age ground truth differs from confirmed dates or frozen split')
            if label.get('leakage_group_id') != row['leakage_group_id']:
                raise ValueError('cultivation group changed')
            parts[role].append({**row, 'target': label['ground_truth_age_days']})
        if not parts[role]:
            raise ValueError('nonempty train and validation required')
    for field in ('image_id','leakage_group_id','sha256','capture_date'):
        if {r[field] for r in parts['train']} & {r[field] for r in parts['val']}:
            raise ValueError('train/validation identity, group, hash or date overlap')
    return parts


def make_encoder():
    import torch
    from torchvision.models import resnet50
    model = resnet50(weights=None)
    model.fc = torch.nn.Identity()
    return model


def require_encoder_split(card,split_sha256):
    if not split_sha256 or card.get('split_sha256') != split_sha256:
        raise ValueError('encoder training split differs; retrain its full lineage on the new split before strict group/date evaluation')


def feature_batch(encoder, projection, image, masks, boxes, device):
    import torch
    tensors = torch.stack([tensor_image(masked_crop(image,m,b)) for m,b in zip(masks,boxes)])
    with torch.inference_mode():
        encoded = encoder(tensors.to(device)).cpu().numpy().astype(float) @ projection
    shape = np.array([geometry(m,b,image.size) for m,b in zip(masks,boxes)])
    return np.concatenate([encoded,shape],axis=1)


def summarize(rows):
    by_photo = defaultdict(list)
    for row in rows:
        by_photo[row['image_id']].append(row)
    photo = [{'image_id': key, 'truth': values[0]['truth'],
              'predicted': float(np.mean([r['predicted'] for r in values])), 'crop_count': len(values)}
             for key,values in by_photo.items()]
    return {'photo_mean': regression_metrics([r['truth'] for r in photo], [r['predicted'] for r in photo]),
            'photo_balanced_crop': regression_metrics([r['truth'] for r in rows], [r['predicted'] for r in rows],
                                                     [1/len(by_photo[r['image_id']]) for r in rows]),
            'photos': photo, 'predictions': rows}


def load_season_only(cfg):
    """Read a locked season-only plan; no assertion of bed-based independence."""
    base = json.loads(Path(cfg['dataset_config']).read_text(encoding='utf-8'))
    plan_path = Path(cfg['season_plan'])
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if (plan.get('protocol_type')!='cross_season_train_only' or plan.get('val')!=[]
        or plan.get('within_season_independent_validation') is not False or plan.get('test_pixels_used') is not False):
        raise ValueError('explicit no-validation cross-season training plan required')
    frozen = json.loads(Path(base['split_file']).read_text(encoding='utf-8'))
    if frozen['policy']['train_season']!='1st' or frozen['policy']['external_test_season']!='2nd':
        raise ValueError('preserve first-season training and second-season locked test')
    if plan['parent_split_sha256'] != digest(Path(base['split_file'])):
        raise ValueError('source split lineage changed')
    if plan['age_labels_sha256'] != digest(Path(cfg['age_labels'])):
        raise ValueError('age target sidecar changed')
    manifests = [json.loads(Path(s['manifest']).read_text(encoding='utf-8')) for s in base['datasets']]
    if plan['source_manifest_sha256'] != [digest(Path(s['manifest'])) for s in base['datasets']]:
        raise ValueError('season manifest changed')
    from .split_audit import season_only_plan
    expected = season_only_plan(manifests,frozen)
    if any(plan[k] != expected[k] for k in ('train','val','test','excluded')):
        raise ValueError('season membership differs from full manifests')
    spec = next(s for s in base['datasets'] if s['season_id']=='1st')
    first = next(m for m in manifests if m['images'] and m['images'][0]['season_id']=='1st')
    if first['coco_sha256'] != digest(Path(spec['coco'])):
        raise ValueError('first-season annotations changed')
    coco = json.loads(Path(spec['coco']).read_text(encoding='utf-8'))
    image_index = {r['id']:r for r in coco['images']}
    annotations = defaultdict(list)
    seen = set()
    for ann in coco['annotations']:
        if ann['id'] in seen or ann['image_id'] not in image_index:
            raise ValueError('duplicate or orphan annotation')
        seen.add(ann['id']);annotations[ann['image_id']].append(ann)
    age_cfg = json.loads(Path(cfg['age_config']).read_text(encoding='utf-8'))
    labels = json.loads(Path(cfg['age_labels']).read_text(encoding='utf-8'))
    if labels['config_sha256'] != digest(Path(cfg['age_config'])):
        raise ValueError('confirmed DAT config changed')
    index = {(r['season_id'],r['image_id']):r for r in labels['records']}
    if len(index) != len(labels['records']):
        raise ValueError('duplicate age identity')
    photos = []
    for row in plan['train']:
        expected_label = label_row(row,age_cfg)
        if any(index[(row['season_id'],row['image_id'])].get(k)!=v for k,v in expected_label.items()):
            raise ValueError('DAT target differs from confirmed filename dates')
        image = image_index[row['coco_image_id']]
        if image['file_name']!=row['relative_path'] or (image['width'],image['height'])!=(row['width'],row['height']):
            raise ValueError('COCO image differs from manifest')
        photos.append({**row,'target':expected_label['ground_truth_age_days']})
    if {r['image_id'] for r in frozen['train']} - {r['image_id'] for r in photos}:
        raise ValueError('source encoder training photos are not a subset of new training season')
    sources = {'1st':{'root':Path(spec['root']),'annotations':annotations}}
    base['dataset_fingerprints'] = {s['season_id']:{'manifest_sha256':digest(Path(s['manifest']))} for s in base['datasets']}
    return base,{'train':photos},sources


def train(config_path):
    import torch
    from .training_data import decode_rle, load_bundle
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    out = Path(cfg['run_dir'])
    if out.exists():
        raise ValueError('preserve existing runs; choose a new run directory')
    season_only = cfg.get('protocol_mode')=='cross_season_train_only'
    if season_only:
        base, parts, sources = load_season_only(cfg)
    else:
        # Existing policy preflight recomputes group/date exclusion; test pixels are never opened.
        base, split, sources = load_bundle(cfg['dataset_config'])
    age_cfg = json.loads(Path(cfg['age_config']).read_text(encoding='utf-8'))
    labels = json.loads(Path(cfg['age_labels']).read_text(encoding='utf-8'))
    audit = json.loads(Path(cfg['age_labels']).with_name('audit.json').read_text(encoding='utf-8'))
    if (labels['config_sha256'] != digest(Path(cfg['age_config']))
        or audit['split_sha256'] != digest(Path(base['split_file']))):
        raise ValueError('confirmed age config or frozen split changed')
    if not season_only:
        parts = checked_partitions(labels,split,age_cfg)
    source = Path(cfg['binary_weights'])
    card = json.loads(source.with_suffix('.model-card.json').read_text(encoding='utf-8'))
    if card.get('classes') != {'1':'lettuce'} or card.get('weights_sha256') != digest(source):
        raise ValueError('verified own binary checkpoint required')
    require_encoder_split(card,digest(Path(base['split_file'])))
    first_manifest = next(s['manifest'] for s in json.loads(Path(cfg['dataset_config']).read_text(encoding='utf-8'))['datasets'] if s['season_id']=='1st')
    if card.get('dataset_fingerprints',{}).get('1st',{}).get('manifest_sha256') != digest(Path(first_manifest)):
        raise ValueError('source encoder dataset lineage differs')
    torch.set_num_threads(4)
    device = cfg.get('device','cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    encoder = make_encoder()
    state = torch.load(source,map_location='cpu',weights_only=True)
    encoder.load_state_dict({k.removeprefix('backbone.body.'):v for k,v in state.items() if k.startswith('backbone.body.')},strict=True)
    del state
    encoder.to(device).eval()
    projection = np.random.default_rng(cfg['seed']).normal(size=(2048,128))/np.sqrt(2048)
    out.mkdir(parents=True)
    max_crops = cfg.get('max_crops_per_photo',8)
    if type(max_crops) is not int or not 1 <= max_crops <= 16:
        raise ValueError('max crops per photo must be an integer in 1..16')
    protocol = {'experiment_kind':'pilot','algorithm':'frozen_local_resnet50_fixed_projection_ridge',
                'ridge_alpha':10.,'seed':cfg['seed'],'max_crops_per_photo':max_crops,'mask_min_area_px':256,
                'crop_selection':'SHA256 of annotation id; fixed count of usable polygons; independent of target',
                'weighting':'each capture date has equal total weight; photos equal within date' if season_only else 'each photo sums to one training weight',
                'checkpoint_selection':'single fixed fit, no validation tuning',
                'features':'masked RGB crop embedding and four relative mask/box geometry values',
                'excluded_inputs':['filename','date','time','folder','image_id','bed_id','camera_id','transplant_date','stage'],
                'age_basis':'DAT','day_origin':age_cfg['day_origin'],'second_season_pixels_used':False,
                'split_sha256':digest(Path(base['split_file'])),'age_labels_sha256':digest(Path(cfg['age_labels'])),
                'age_config_sha256':digest(Path(cfg['age_config'])),'binary_source_sha256':digest(source),
                'dataset_fingerprints':base['dataset_fingerprints'],
                'limits':'YOLO fragments and camera overlap unresolved. Annotated crops are not end-to-end detections. Crops within a photo are correlated.'}
    if season_only:
        protocol.update(protocol_mode='cross_season_train_only',validation_photo_count=0,
                        physical_tray_identity_confirmed=False,within_season_independent_validation=False,
                        season_plan_sha256=digest(Path(cfg['season_plan'])),
                        metrics_claim='training fit diagnostics only; no generalization estimate',
                        source_encoder_training_subset_of_first_season=True)
    write_json(out/'protocol.json',protocol)
    features, records = {}, {}
    for role, photos in parts.items():
        chunks, records[role] = [], []
        for n,row in enumerate(photos):
            source_data = sources['1st']
            path = inside(source_data['root'],row['relative_path'])
            if digest(path) != row['sha256']:
                raise ValueError('source image changed')
            with Image.open(path) as original:
                image = original.convert('RGB')
            masks, boxes, selected = [], [], []
            anns = source_data['annotations'].get(row['coco_image_id'],[])
            for ann in sorted(anns,key=lambda a:hashlib.sha256(str(a['id']).encode()).digest()):
                if ann['area'] < 256:
                    continue
                x,y,w,h = ann['bbox']; box = [x,y,x+w,y+h]
                mask = decode_rle(ann['segmentation'],image.width,image.height).astype(bool)
                if int(mask.sum()) != ann['area'] or not usable_geometry(geometry(mask,box,image.size),box):
                    continue
                masks.append(mask); boxes.append(box); selected.append(ann)
                if len(masks) == max_crops:
                    break
            if not masks:
                raise ValueError('no usable polygon; do not silently drop a frozen photo')
            chunks.append(feature_batch(encoder,projection,image,masks,boxes,device))
            records[role].extend({'image_id':row['image_id'],'annotation_id':a['id'],'truth':row['target'],
                                  'capture_date':row['capture_date'],
                                  ('source_bed_group_id' if season_only else 'leakage_group_id'):row['leakage_group_id']} for a in selected)
            if (n+1)%20 == 0 or n+1 == len(photos):
                print(json.dumps({'role':role,'photos_done':n+1,'photos_total':len(photos)}),flush=True)
        features[role] = np.concatenate(chunks)
    photo_weights = None
    if season_only:
        date_counts = Counter(r['capture_date'] for r in parts['train'])
        photo_weights = {r['image_id']:len(parts['train'])/(len(date_counts)*date_counts[r['capture_date']]) for r in parts['train']}
        protocol['training_date_count'] = len(date_counts)
        write_json(out/'protocol.json',protocol)
    fitted = fit_ridge(features['train'],[r['truth'] for r in records['train']],
                       [r['image_id'] for r in records['train']],photo_weights=photo_weights)
    model_path = out/'final.pth'
    torch.save({'encoder':encoder.cpu().state_dict(),'projection':torch.from_numpy(projection),
                **{k:torch.as_tensor(v) for k,v in fitted.items()}},model_path)
    result = {}
    baseline = float(np.median([r['target'] for r in parts['train']]))
    for role in parts:
        predicted = ridge_predict(features[role],fitted)
        rows = [{**r,'predicted':float(p)} for r,p in zip(records[role],predicted)]
        result[role] = summarize(rows)
        result[role]['constant_train_median'] = regression_metrics([r['target'] for r in parts[role]],
                                                                  [baseline]*len(parts[role]))
        result[role]['per_date'] = {day:summarize([r for r in rows if r['capture_date']==day])['photo_mean']
                                    for day in sorted({r['capture_date'] for r in rows})}
    result['second_season_evaluated'] = False
    if season_only:
        result.update(protocol_mode='cross_season_train_only',independent_validation=None,
                      metrics_claim='training fit diagnostics only; no validation accuracy or generalization estimate')
        result['train']['equal_date_mean_mae_days'] = float(np.mean([v['mae_days'] for v in result['train']['per_date'].values()]))
        np.savez_compressed(out/'training-features.npz',features=features['train'],
                            targets=np.array([r['truth'] for r in records['train']]))
    write_json(out/'metrics.json',result)
    write_json(model_path.with_suffix('.model-card.json'),{
        'architecture':'local_resnet50_crop_dat_ridge','model_version':out.name,'trained':True,
        'experiment_kind':'pilot','training_task':'crop_chronological_dat_regression','age_basis':'DAT',
        'day_origin':age_cfg['day_origin'],'weights_sha256':digest(model_path),'binary_source_sha256':digest(source),
        'delivery_license_reviewed':False,'pretrained_source':'own_local_binary_mask_model',
        'training_target_range':[min(r['target'] for r in parts['train']),max(r['target'] for r in parts['train'])],
        'training_photo_count':len(parts['train']),'validation_photo_count':len(parts.get('val',[])),
        'independent_test_evaluated':False,'prediction_interval_calibrated':False,
        'protocol_mode':'cross_season_train_only' if season_only else 'legacy_bed_date_pilot',
        'within_season_independent_validation':False,
        'training_plan_sha256':digest(Path(cfg['season_plan'])) if season_only else None,
        'validation_beats_constant_mae':None if season_only else result['val']['photo_mean']['mae_days'] < result['val']['constant_train_median']['mae_days']})
    print(json.dumps({role:{k:result[role][k] for k in ('photo_mean','photo_balanced_crop','constant_train_median')}
                      for role in parts}),flush=True)
    return result


class AgePredictor:
    def __init__(self,weights,device='cpu',allow_research=False):
        import torch
        weights = Path(weights)
        card = json.loads(weights.with_suffix('.model-card.json').read_text(encoding='utf-8'))
        if (not allow_research or card.get('trained') is not True or card.get('experiment_kind') != 'pilot'
            or card.get('architecture') != 'local_resnet50_crop_dat_ridge' or card.get('age_basis') != 'DAT'
            or type(card.get('day_origin')) is not int or card['day_origin'] not in (0,1)
            or card.get('weights_sha256') != digest(weights)):
            raise ValueError('research DAT model card, basis or checksum invalid')
        state = torch.load(weights,map_location='cpu',weights_only=True)
        self.encoder = make_encoder()
        self.encoder.load_state_dict(state.pop('encoder'),strict=True)
        self.encoder.to(device).eval()
        self.projection = state.pop('projection').numpy()
        self.fitted = {k:v.numpy() for k,v in state.items()}
        self.device, self.card = device, card
        self.version = card['model_version']
        self.binary_source_sha256 = card['binary_source_sha256']

    def predict(self,image,masks,boxes):
        if len(masks) != len(boxes):
            raise ValueError('mask/box count mismatch')
        output = [{'age_days':None,'age_basis':'DAT','age_day_origin':self.card['day_origin'],
                   'age_status':'abstained_small_or_invalid_mask','age_model_version':self.version,
                   'age_outside_training_range':None} for _ in masks]
        valid = [i for i,(m,b) in enumerate(zip(masks,boxes))
                 if np.asarray(m).sum() >= 256 and usable_geometry(geometry(m,b,image.size),b)]
        for start in range(0,len(valid),16):
            ids = valid[start:start+16]
            x = feature_batch(self.encoder,self.projection,image,[masks[i] for i in ids],[boxes[i] for i in ids],self.device)
            predictions = ridge_predict(x,self.fitted)
            for i,value in zip(ids,predictions):
                if not np.isfinite(value) or value < self.card['day_origin']:
                    output[i]['age_status'] = 'abstained_invalid_regression_output'
                    continue
                low,high = self.card['training_target_range']
                output[i].update(age_days=round(float(value),1),age_status='predicted_research_uncalibrated',
                                 age_outside_training_range=bool(value < low or value > high))
        return output


def evaluate_detections(config_path):
    """Validation-only diagnostic, including predicted masks; not detection-matched AP."""
    import torch
    from .inference import Analyzer
    from .training_data import load_bundle
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    out = Path(cfg['run_dir'])/'detected-mask-validation.json'
    if out.exists():
        raise ValueError('preserve previous evaluation')
    base, split, sources = load_bundle(cfg['dataset_config'])
    labels = json.loads(Path(cfg['age_labels']).read_text(encoding='utf-8'))
    age_cfg = json.loads(Path(cfg['age_config']).read_text(encoding='utf-8'))
    photos = checked_partitions(labels,split,age_cfg)['val']
    protocol = json.loads((Path(cfg['run_dir'])/'protocol.json').read_text(encoding='utf-8'))
    if (protocol['split_sha256'] != digest(Path(base['split_file']))
        or protocol['age_labels_sha256'] != digest(Path(cfg['age_labels']))
        or protocol['age_config_sha256'] != digest(Path(cfg['age_config']))):
        raise ValueError('evaluation inputs differ from frozen training protocol')
    torch.set_num_threads(4)
    analyzer = Analyzer(cfg['binary_weights'],cfg.get('device','cuda'),allow_research=True,
                        age_weights=Path(cfg['run_dir'])/'final.pth')
    rows, coverage = [], []
    for n,row in enumerate(photos):
        path = inside(sources['1st']['root'],row['relative_path'])
        with Image.open(path) as original:
            result = analyzer.analyze(original.convert('RGB'),.5)
        count = 0
        for instance in result['instances']:
            if instance['age_days'] is None:
                continue
            rows.append({'image_id':row['image_id'],'instance_id':instance['instance_id'],
                         'truth':row['target'],'predicted':instance['age_days'],
                         'capture_date':row['capture_date'],'leakage_group_id':row['leakage_group_id']})
            count += 1
        coverage.append({'image_id':row['image_id'],'detected_masks':len(result['instances']),
                         'age_predictions':count,'truth':row['target']})
        print(json.dumps({'detected_mask_validation_done':n+1,'total':len(photos)}),flush=True)
    diagnostic = summarize(rows) if rows else None
    report = {'score_threshold':.5,'photo_coverage':coverage,'covered_photos':sum(r['age_predictions']>0 for r in coverage),
              'total_photos':len(photos),'age_prediction_count':len(rows),'metrics':diagnostic,
              'second_season_evaluated':False,
              'limits':'All predicted masks with usable age output; no detection-to-annotation matching. False positives and fragmented masks may be present; not end-to-end instance correctness or age performance on verified plants.'}
    write_json(out,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('metrics','photo_coverage')},ensure_ascii=False),flush=True)
    if diagnostic:
        print(json.dumps({k:diagnostic[k] for k in ('photo_mean','photo_balanced_crop')}),flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--evaluate-detections',action='store_true')
    args = p.parse_args()
    (evaluate_detections if args.evaluate_detections else train)(args.config)


if __name__ == '__main__':
    main()

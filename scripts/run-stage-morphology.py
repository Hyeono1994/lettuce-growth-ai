"""Compare explicitly supervised center and outer-leaf cues on front-tray crops."""
import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from lettuce_ai.data import digest, write_json
from lettuce_ai.dino_stage import MODES as DINO_MODES
from lettuce_ai.dino_stage import DinoStagePredictor, center_crop, encode_crops, fit_linear, probabilities
from lettuce_ai.inference import Analyzer
from lettuce_ai.stage import CLASSES, masked_crop
from lettuce_ai.stage_mask_audit import BOX_KEYS, DETECTION_SCORE, STAGE_SCORE, mask_ious, stage_outcome
from lettuce_ai.training_data import decode_rle, read_json
from lettuce_ai.tray_stage_review import FRAME_SIZE, get_image, index_coco, positioned

DATA = Path('data/processed/yolo-pilot-v001/2nd')
BASE = Path('runs/stage-mask-adaptation-v001/paired-mask.pth')
ADAPTATION = Path('runs/front-histage-adaptation-v001')
REVIEW = Path('reports/front-morphology-review-v001')
EARLIER = Path('reports/tray-stage-review-v001')
CUES = {
    'center': ('open', 'forming', 'developed'),
    'spread': ('moderate', 'wide', 'inward'),
    'fullness': ('sparse', 'moderate', 'lush'),
}
MODES = ('existing', 'whole_front', 'center', 'center_outer')
NEAR_DAYS = 1
CUE_TEMPERATURE = .10
OUTER_WEIGHT_PER_CUE = .25


def read_cases(identities):
    adapt = read_json(ADAPTATION/'plan.json')
    latest = read_json(REVIEW/'plan.json')
    review = read_json(REVIEW/'human-stage-score.json')
    earlier = read_json(EARLIER/'plan.json')
    old = read_json(EARLIER/'human-stage-score.json')
    for plan in (adapt, earlier, {**latest, 'stage_head_sha256': latest['stage_heads_sha256']['existing']}):
        if any(plan[k] != v for k, v in identities.items()):
            raise ValueError('recorded source, head, or detector differs')
    if (review['batch'] != latest['batch'] or review['review_csv_sha256'] != digest(REVIEW/'reviewed-human.csv')
            or old['review_csv_sha256'] != digest(EARLIER/'reviewed-human.csv')):
        raise ValueError('reviewed CSV or batch differs')
    previous = [{**r, 'photo_sha256': r['sha'], 'cohort': 'previous_morphology'} for r in adapt['additions']]
    choices = {r['id']: r for r in review['cases']}
    current = []
    for case in latest['cases']:
        choice = choices[case['id']]
        match = choice['prediction']
        current.append({**case, 'cohort': 'recent_morphology', 'human': choice['human'],
                        'prediction': {**match, **match['models']['existing']} if match else None})
    photo_by_ann = {aid: p['photo_id'] for p in earlier['sample'] for aid in p['annotation_ids']}
    secondary = [{**r, 'cohort': 'earlier_stage_review', 'human': {'stage': r['human']},
                  'photo_id': photo_by_ann[r['annotation_id']]} for r in old['cases']]
    if (len(previous) != 6 or len(current) != 12 or len(secondary) != 18 or
            len({r['annotation_id'] for r in previous + current + secondary}) != 36):
        raise ValueError('expected distinct review specimens')
    if {r['photo_sha256'] for r in previous + current} & {r['photo_sha256'] for r in secondary}:
        raise ValueError('earlier comparison photos overlap morphology training')
    return previous + current, current, secondary


def crop_views(frame, mask, box):
    whole = masked_crop(frame, mask, box)
    center, meta = center_crop(frame, mask, box)
    a, b, c, d = meta['bounds']
    outer_mask = np.asarray(mask, dtype=bool).copy()
    outer_mask[b:d, a:c] = False
    return (whole, center, masked_crop(frame, outer_mask, box)), meta


def extract_cases(rows, images, grouped, source, detector, predictor, out):
    photos = defaultdict(list)
    for row in rows:
        photos[row['photo_id']].append(row)
    previews = []
    for position, (pid, cases) in enumerate(photos.items(), 1):
        frame = get_image(source, images[pid], cases[0]['photo_sha256'])
        if any(row['photo_sha256'] != cases[0]['photo_sha256'] for row in cases):
            raise ValueError('review cases disagree on the original photo')
        detected, masks = detector.detect(frame, DETECTION_SCORE)
        ann = {a['id']: a for a in grouped[pid]}
        queue, relevant = [], []
        for row in cases:
            frozen = row['prediction']
            if frozen is None:
                continue
            index = frozen['detection_id'] - 1
            box = tuple(detected[index][k] for k in BOX_KEYS)
            mask = masks[index]
            reference = decode_rle(ann[row['annotation_id']]['segmentation'], *FRAME_SIZE)
            iou = float(mask_ious([reference], [mask])[0, 0])
            if not positioned(box) or abs(iou - frozen['mask_iou']) > 1e-5:
                raise ValueError('automatic mask no longer matches the frozen review')
            views, meta = crop_views(frame, mask, box)
            queue.extend(views)
            relevant.append(row)
            row['center_mask_coverage'] = meta['mask_coverage']
            if row['cohort'] == 'recent_morphology':
                previews.append((row['id'], *views))
        features = encode_crops(predictor.model, queue, predictor.device).reshape(-1, 3, DINO_MODES['whole'])
        for row, (whole, center, outer) in zip(relevant, features, strict=True):
            row['features'] = {'whole': whole, 'center': center, 'outer': outer}
            estimate = stage_prediction(probabilities(whole[None], predictor.head)[0])
            baseline = row['prediction']
            if (estimate['stage'] != baseline['stage'] or
                    abs(estimate['score'] - baseline['stage_score']) > 1e-4):
                raise ValueError('existing classifier did not reproduce the fixed comparison')
            row['existing'] = estimate
        if position % 5 == 0 or position == len(photos):
            print(f'Extracted {position}/{len(photos)} review photos', flush=True)
    draw_views(previews, out)


def draw_views(rows, out):
    canvas = Image.new('RGB', (920, 1290), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (key, *views) in enumerate(sorted(rows, key=lambda r: r[0])):
        x, y = (i % 2) * 460, (i // 2) * 215
        draw.text((x + 4, y + 5), f'{key}  Whole / Center / Outer', fill='black')
        for j, view in enumerate(views):
            tile = ImageOps.contain(view, (147, 180))
            canvas.paste(tile, (x + j * 151 + 4, y + 27))
    canvas.save(out/'input-views.jpg', quality=92)


def stage_prediction(probs):
    i = int(probs.argmax())
    value = float(probs[i])
    return {'stage': CLASSES[i] if value >= STAGE_SCORE else None,
            'argmax_stage': CLASSES[i], 'score': value}


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit(records):
    stages = np.array([CLASSES.index(r['human']['stage']) for r in records])
    centers = np.array([CUES['center'].index(r['human']['center']) for r in records])
    whole, whole_fit = fit_linear([r['features']['whole'] for r in records], stages)
    center, center_fit = fit_linear([r['features']['center'] for r in records], centers)
    leaf_features = unit_rows(np.stack([r['features']['outer'] for r in records]))
    photo_sizes = Counter(r['photo_sha256'] for r in records)
    photo_weights = np.array([1 / photo_sizes[r['photo_sha256']] for r in records])
    leaves = {}
    for key in ('spread', 'fullness'):
        target = np.eye(len(CUES[key]))[[CUES[key].index(r['human'][key]) for r in records]]
        # Smooth the stage-to-cue links so a rare or absent cue cannot eliminate a stage.
        likelihood = 1 + np.eye(3)[stages].T @ (photo_weights[:, None] * target)
        likelihood /= likelihood.sum(axis=1, keepdims=True)
        leaves[key] = {'target': target, 'given_stage': likelihood}
    return {'heads': {'whole': whole, 'center': center}, 'outer_features': leaf_features,
            'outer_photo_weights': photo_weights, 'leaf_cues': leaves,
            'fits': {'whole': whole_fit, 'center': center_fit}}


def predict(features, state):
    whole = probabilities(features['whole'][None], state['heads']['whole'])[0]
    center = probabilities(features['center'][None], state['heads']['center'])[0]
    leaf_similarity = np.asarray(state['outer_features']) @ unit_rows(features['outer'][None])[0]
    neighbor = np.exp((leaf_similarity - leaf_similarity.max()) / CUE_TEMPERATURE)
    neighbor *= np.asarray(state['outer_photo_weights'])
    combined = center.copy()
    cues = {'center': dict(zip(CUES['center'], center.tolist(), strict=True))}
    for key, cue in state['leaf_cues'].items():
        estimate = (neighbor @ np.asarray(cue['target']) + .5) / (neighbor.sum() + 1.5)
        combined *= (np.asarray(cue['given_stage']) @ estimate) ** OUTER_WEIGHT_PER_CUE
        cues[key] = dict(zip(CUES[key], estimate.tolist(), strict=True))
    return {
        'whole_front': stage_prediction(whole),
        'center': stage_prediction(center),
        'center_outer': stage_prediction(combined / combined.sum()),
    }, cues


def can_train(train, target):
    return (train['photo_sha256'] != target['photo_sha256'] and
            abs((train['day'] - target['day']).days) > NEAR_DAYS)


def compare(training, target):
    models, cues = {}, {}
    eligible = [r for r in training if can_train(r, target)]
    if 'features' in target:
        models, cues = predict(target['features'], fit(eligible))
        models['existing'] = target['existing']
    return {'id': target['id'], 'truth': target['human'], 'models': models, 'cue_scores': cues,
            'fit_ids': [r['id'] for r in eligible],
            'fit_counts': dict(Counter(r['human']['stage'] for r in eligible))}


def summarize(results):
    summary = {}
    for name in MODES:
        by_stage = {stage: Counter() for stage in CLASSES}
        confusion = {stage: Counter() for stage in CLASSES}
        argmax_correct = 0
        for case in results:
            truth = case['truth']['stage']
            pred = case['models'].get(name)
            by_stage[truth][stage_outcome(truth, pred)] += 1
            if pred and pred['stage'] is not None:
                confusion[truth][pred['stage']] += 1
            argmax_correct += int(pred is not None and pred['argmax_stage'] == truth)
        summary[name] = {'by_stage': by_stage, 'confusion': confusion,
                         'overall': sum(by_stage.values(), Counter()), 'argmax_correct': argmax_correct}
    return summary


def run(out):
    import torch

    torch.set_num_threads(4)
    cfg = read_json('config/local-stage-pretrained-v001.json')
    source = read_json(cfg['source_config'])
    identities = {'source_coco_sha256': digest(DATA/'coco.json'), 'stage_head_sha256': digest(BASE),
                  'detector_sha256': digest(Path(source['binary_weights']))}
    training, recent, earlier = read_cases(identities)
    manifest = {r['coco_image_id']: r for r in read_json(DATA/'manifest.json')['images']}
    for row in training + earlier:
        photo = manifest[row['photo_id']]
        if photo['camera_id'] != 'cam1' or photo['sha256'] != row['photo_sha256']:
            raise ValueError('photo provenance changed')
        row['day'] = date.fromisoformat(photo['capture_date'])
    if any(r['prediction'] is None or r['human']['stage'] not in CLASSES or
           any(r['human'][key] not in CUES[key] for key in CUES) for r in training):
        raise ValueError('matched morphology training cases with complete cues required')
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'plan.json', {
        **identities, 'training_pool': [r['id'] for r in training],
        'inputs': {k: digest(p) for k, p in (
            ('additions', ADAPTATION/'plan.json'), ('recent', REVIEW/'human-stage-score.json'),
            ('earlier', EARLIER/'human-stage-score.json'))},
        'scope': 'development only; all 12 latest and 18 earlier labels were previously inspected',
        'folds': {r['id']: [t['id'] for t in training if can_train(t, r)] for r in recent + earlier},
        'excluded_days_on_both_sides': NEAR_DAYS, 'outer_temperature': CUE_TEMPERATURE,
        'outer_weight_per_cue': OUTER_WEIGHT_PER_CUE, 'stage_score': STAGE_SCORE, 'l2': .01,
        'inputs_include_date': False, 'scores_calibrated': False, 'physical_plant_identity_known': False,
    })
    images, grouped = index_coco(DATA/'coco.json')
    device = cfg.get('device', 'cuda')
    detector = Analyzer(source['binary_weights'], device, allow_research=True)
    predictor = DinoStagePredictor(BASE, cfg['backbone_dir'], device, allow_research=True)
    extract_cases(training + earlier, images, grouped, source['source_root'], detector, predictor, out)
    print('Frozen crop inputs ready; starting date-excluded comparisons', flush=True)
    comparisons = {name: [compare(training, row) for row in cohort]
                   for name, cohort in [('recent', recent), ('earlier', earlier)]}
    totals = {name: summarize(rows) for name, rows in comparisons.items()}
    write_json(out/'results.json', {'summary': totals, 'cases': comparisons})
    # Save a separate candidate for genuinely new review photos. The fold metrics use only fold fits.
    full = fit(training)
    for key in ('outer_features', 'outer_photo_weights'):
        full[key] = torch.from_numpy(full[key])
    for matrices in full['leaf_cues'].values():
        for key in matrices:
            matrices[key] = torch.from_numpy(matrices[key])
    weights = out/'center-outer.pth'
    torch.save(full, weights)
    write_json(out/'center-outer.model-card.json', {
        'model_version': out.name, 'weights_sha256': digest(weights),
        'backbone_artifact_sha256': digest(Path(cfg['backbone_dir'])/'artifact.json'),
        'label_source': 'human_confirmed_front_tray_morphology', 'training_count': len(training),
        'use': 'research only', 'independent_test_evaluated': False,
        'verified_head_region': False, 'outer_weight_per_cue': OUTER_WEIGHT_PER_CUE,
    })
    print(json.dumps(totals), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)

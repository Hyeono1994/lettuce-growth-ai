"""Isolate mask and crop effects and fit a stage head on paired training views."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .data import digest, write_json
from .dino_stage import DinoStagePredictor, center_crop, encode_crops, fit_linear, probabilities
from .evaluation import greedy_mask_matches
from .inference import Analyzer
from .stage import CLASSES, masked_crop, metrics
from .stage_development import development_rows
from .stage_mask_audit import (BOX_KEYS, DETECTION_SCORE, MATCH_IOU, STAGE_SCORE,
                               mask_ious, pipeline_console_summary, reviewed_photos, stage_outcome, summarize)
from .training_data import read_json

VIEW_NAMES = ('annotation', 'auto_mask_only', 'auto_box_only', 'automatic')


def collect_views(rows, source, detector, backbone, device, cross_inputs=False, include_center=False):
    """Use only matched automatic masks and keep all annotated views."""
    photos = reviewed_photos(rows, source['coco'], source['source_root'])
    n_photos = len({row['coco_image_id'] for row in rows})
    observations = {}
    for number, (photo_rows, image, masks, boxes) in enumerate(photos, 1):
        detections, auto_masks = detector.detect(image, DETECTION_SCORE)
        ious = mask_ious(masks, auto_masks)
        matches = dict(greedy_mask_matches(ious, MATCH_IOU))
        crops, centers = [], []
        keys = []
        for i, row in enumerate(photo_rows):
            review_id = row['review_id']
            p = matches.get(i)
            entry = {'review_id': review_id, 'truth': row['observed_stage'],
                     'detection_id': p+1 if p is not None else None,
                     'mask_iou': float(ious[i, p]) if p is not None else None, 'features': {}}
            observations[review_id] = entry
            combinations = [('annotation', masks[i], boxes[i])]
            if p is not None:
                auto_box = tuple(detections[p][key] for key in BOX_KEYS)
                combinations.append(('automatic', auto_masks[p], auto_box))
                if cross_inputs:
                    combinations.extend([
                        ('auto_mask_only', auto_masks[p], boxes[i]),
                        ('auto_box_only', masks[i], auto_box),
                    ])
            for view, mask, box in combinations:
                crops.append(masked_crop(image, mask, box))
                if include_center:
                    centers.append(center_crop(image, mask, box)[0])
                keys.append((entry, view))
        for (entry, view), embedding in zip(keys, encode_crops(backbone, crops, device), strict=True):
            entry['features'][view] = embedding
        if include_center:
            for (entry, view), embedding in zip(keys, encode_crops(backbone, centers, device), strict=True):
                entry.setdefault('center_features', {})[view] = embedding
        if number % 5 == 0 or number == n_photos:
            print(f'{"diagnostic" if cross_inputs else "train"} photos: {number}/{n_photos}', flush=True)
    return [observations[row['review_id']] for row in rows]


def paired_training_arrays(observations, feature_key='features'):
    """Give each human-labelled plant two views, repeating the annotation if unmatched."""
    features, truth = [], []
    for row in observations:
        views = row[feature_key]
        features.extend([views['annotation'], views.get('automatic', views['annotation'])])
        truth.extend([CLASSES.index(row['truth'])]*2)
    return np.asarray(features), np.asarray(truth)


def score_views(records, key, head, view):
    indices = [i for i, record in enumerate(records) if view in record['features']]
    predictions = {}
    if indices:
        features = [records[i]['features'][view] for i in indices]
        for i, probs in zip(indices, probabilities(features, head), strict=True):
            label = CLASSES[int(probs.argmax())]
            predictions[i] = {'stage': label if probs.max() >= STAGE_SCORE else None,
                              'stage_candidate': label, 'stage_score': float(probs.max())}
    for i, row in enumerate(records):
        pred = predictions.get(i)
        row[f'{key}_outcome'] = stage_outcome(row['truth'], pred)
        row[f'{key}_candidate'] = pred['stage_candidate'] if pred else None
        row[f'{key}_score'] = pred['stage_score'] if pred else None


def compare_previous(records, prior_path):
    with Path(prior_path).open(encoding='utf-8-sig', newline='') as stream:
        prior = {row['review_id']: row for row in csv.DictReader(stream)}
    if prior.keys() != {row['review_id'] for row in records}:
        raise ValueError('prior diagnostic cohort changed')
    max_score_delta = 0.
    for row in records:
        old = prior[row['review_id']]
        if old['truth'] != row['truth'] or (old['detection_id'] or None) != (
                str(row['detection_id']) if row['detection_id'] is not None else None):
            raise ValueError('prior human label or detector match changed')
        if row['mask_iou'] is not None and abs(float(old['mask_iou'])-row['mask_iou']) > 1e-5:
            raise ValueError('prior detector mask IoU changed')
        for view, old_view in [('annotation', 'annotation'), ('automatic', 'auto')]:
            prefix = f'base_{view}'
            old_prefix = f'dino_{old_view}'
            if old[f'{old_prefix}_outcome'] != row[f'{prefix}_outcome'] or (
                    old[f'{old_prefix}_candidate'] or None) != row[f'{prefix}_candidate']:
                raise ValueError('prior baseline outcome changed')
            if row[f'{prefix}_score'] is not None:
                delta = abs(row[f'{prefix}_score']-float(old[f'{old_prefix}_score']))
                max_score_delta = max(max_score_delta, delta)
    return max_score_delta


def run(config_path, previous, out):
    import torch

    config = read_json(config_path)
    source = read_json(config['source_config'])
    historic, parent = Path(source['run_dir']), Path(config['run_dir'])
    review, coco = Path(source['review_manifest']), Path(source['coco'])
    binary, base_weights = Path(source['binary_weights']), parent/'whole.pth'
    manifest = coco.with_name('manifest.json')
    notice = coco.with_name('physical-identity-status.json')
    protocol = read_json(historic/'protocol.json')
    parent_plan = read_json(parent/'plan.json')
    if digest(review) != parent_plan['review_manifest_sha256']:
        raise ValueError('human review manifest changed')
    review_doc = read_json(review)
    human_unsure = sum(row.get('observed_stage') == 'UNSURE' for row in review_doc['records'])
    train, diagnostic = development_rows(review_doc, protocol, read_json(historic/'metrics.json'))
    if (protocol['train_ids'], protocol['diagnostic_validation_ids']) != (
            parent_plan['train_ids'], parent_plan['diagnostic_ids']):
        raise ValueError('parent development roles changed')
    if (len(train), len(diagnostic)) != (61, 29):
        raise ValueError('expected fixed training and diagnostic cohorts')
    detector_card = read_json(binary.with_suffix('.model-card.json'))
    fingerprints = detector_card['dataset_fingerprints']['1st']
    if digest(coco) != fingerprints['coco_sha256'] or digest(manifest) != fingerprints['manifest_sha256']:
        raise ValueError('detector data fingerprints differ')
    previous = Path(previous)
    previous_plan = read_json(previous/'plan.json')
    previous_hashes = previous_plan['inputs_sha256']
    if previous_plan['diagnostic_ids'] != protocol['diagnostic_validation_ids'] or any(
            previous_hashes.get(str(path)) != digest(path) for path in (binary, base_weights, review, coco)):
        raise ValueError('prior automatic mask audit sources changed')

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(43)
    device = config.get('device', 'cuda')
    sources = [review, coco, notice, manifest, binary, base_weights, historic/'protocol.json',
               parent/'plan.json', previous/'predictions.csv', previous/'plan.json',
               base_weights.with_suffix('.model-card.json'), Path(config['backbone_dir'])/'artifact.json']
    before = {str(path): digest(path) for path in sources}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'plan.json', {
        'train_ids': protocol['train_ids'], 'diagnostic_ids': protocol['diagnostic_validation_ids'],
        'diagnostic_scope': 'same previously used first-season development photos, plant independence unresolved',
        'training': 'two equal-weight views per reviewed label: annotation and matched automatic mask/box; repeat annotation if unmatched',
        'head': 'frozen DINOv2 whole crop features, original standardization and L2-weighted softmax fit',
        'l2': .01, 'device': device, 'diagnostic_arms': list(VIEW_NAMES),
        'detection_threshold': DETECTION_SCORE, 'mask_match_iou': MATCH_IOU, 'stage_threshold': STAGE_SCORE,
        'inputs_sha256': before,
    })
    detector = Analyzer(binary, device, allow_research=True, identity_status=notice)
    base = DinoStagePredictor(base_weights, config['backbone_dir'], device, allow_research=True)
    training_views = collect_views(train, source, detector, base.model, device)
    x, y = paired_training_arrays(training_views)
    candidate, fit = fit_linear(x, y)
    fit['training_parents'] = len(train)
    fit['matched_training_by_class'] = dict(Counter(
        row['truth'] for row in training_views if row['detection_id'] is not None))
    weights = out/'paired-mask.pth'
    torch.save(candidate, weights)
    model_card = read_json(base_weights.with_suffix('.model-card.json'))
    model_card.update(model_version=out.name, weights_sha256=digest(weights), matched_auto_training=fit,
                      parent_head_sha256=digest(base_weights), training_count=len(train))
    write_json(weights.with_suffix('.model-card.json'), model_card)
    write_json(out/'fit.json', fit)
    write_json(out/'training-matches.json', [
        {key: value for key, value in row.items() if key != 'features'} for row in training_views])

    records = collect_views(diagnostic, source, detector, base.model, device, cross_inputs=True)
    for view in VIEW_NAMES:
        score_views(records, f'base_{view}', base.head, view)
    max_score_delta = compare_previous(records, previous/'predictions.csv')
    for view in ('annotation', 'automatic'):
        score_views(records, f'paired_{view}', candidate, view)
    matched = [row for row in records if row['detection_id'] is not None]
    all_arms = ['base_annotation', 'base_automatic', 'paired_annotation', 'paired_automatic']
    matched_arms = all_arms + ['base_auto_mask_only', 'base_auto_box_only']
    result = {
        'fit': fit, 'reviewed': len(records), 'matched': len(matched),
        'human_unsure': human_unsure,
        'all_reviewed': {key: summarize(records, key) for key in all_arms},
        'matched_only': {key: summarize(matched, key) for key in matched_arms},
        'matched_argmax': {key: metrics(
            [CLASSES.index(r['truth']) for r in matched],
            [CLASSES.index(r[f'{key}_candidate']) for r in matched],
        ) for key in matched_arms},
        'previous_baseline_max_score_delta': max_score_delta,
    }
    if before != {path: digest(Path(path)) for path in before}:
        raise ValueError('original artifacts changed')
    write_json(out/'metrics.json', result)
    csv_rows = [{key: value for key, value in row.items() if key != 'features'} for row in records]
    with (out/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    np.savez_compressed(out/'diagnostic-features.npz',
                        indices=np.array([r['review_id'] for r in matched]),
                        automatic=np.array([r['features']['automatic'] for r in matched]))
    print(json.dumps(pipeline_console_summary(result['all_reviewed'], human_unsure=human_unsure), ensure_ascii=False),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--previous', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run(args.config, args.previous, args.out)


if __name__ == '__main__':
    main()

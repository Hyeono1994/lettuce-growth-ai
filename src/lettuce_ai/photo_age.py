"""Frozen RGB encoder plus photo-level mean-feature DAT regression, research only."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .age_ablation import checked_training
from .age_model import feature_batch, fit_ridge, geometry, load_season_only, make_encoder, ridge_predict, usable_geometry
from .age_test import preflight, read
from .data import digest, write_json
from .photo_consensus import csv_file, summarize

ARCHITECTURE = 'local_resnet50_photo_mean_dat_ridge'


def pool_features(features, records):
    x = np.asarray(features, dtype=float)
    if x.shape != (len(records), 132) or not len(records) or not np.isfinite(x).all():
        raise ValueError('finite 132-column crop features required')
    groups, seen = defaultdict(list), set()
    for n, row in enumerate(records):
        identity = (row['image_id'], row['annotation_id'])
        if identity in seen:
            raise ValueError('duplicate crop identity')
        seen.add(identity)
        groups[row['image_id']].append(n)
    pooled, photos = [], []
    for image_id, ids in groups.items():
        first = records[ids[0]]
        if len(ids) != 4 or any(records[i][k] != first[k] for i in ids for k in ('truth', 'capture_date')):
            raise ValueError('four crops from one photo with identical truth/date required')
        pooled.append(np.mean(x[ids], axis=0))
        photos.append({'image_id': image_id, 'truth': first['truth'], 'capture_date': first['capture_date'],
                       'group_size': len(ids)})
    return np.stack(pooled), photos


def score_photos(photos, values):
    p = np.asarray(values, dtype=float)
    if p.shape != (len(photos),) or not np.isfinite(p).all():
        raise ValueError('one finite prediction per photo required')
    return [{**row, 'prediction_DAT': float(value), 'mae_days': abs(float(value)-row['truth']),
             'mse_days2': (float(value)-row['truth'])**2, 'bias_days': float(value)-row['truth']}
            for row, value in zip(photos, p)]


def card_valid(card):
    return (card.get('architecture') == ARCHITECTURE and card.get('trained') is True
            and card.get('output_scope') == 'single_photo_group_not_individual_stage_or_age'
            and card.get('training_bag_size') == 4 and card.get('age_basis') == 'DAT' and card.get('day_origin') == 1)


class PhotoAgePredictor:
    def __init__(self, weights, device='cpu', allow_research=False):
        import torch
        path = Path(weights)
        self.card = read(path.with_suffix('.model-card.json'))
        if not allow_research or not card_valid(self.card) or digest(path) != self.card.get('weights_sha256'):
            raise ValueError('verified research photo-group model required')
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.encoder = make_encoder()
        self.encoder.load_state_dict(state.pop('encoder'), strict=True)
        self.encoder.to(device).eval()
        self.projection = state.pop('projection').numpy()
        self.fitted = {k: v.numpy() for k, v in state.items()}
        self.device = device

    def predict(self, image, masks, boxes):
        if len(masks) != 4 or len(boxes) != 4:
            raise ValueError('this pilot was trained/evaluated with exactly four crops in one photo')
        for mask, box in zip(masks, boxes):
            if (np.asarray(mask).shape != (image.height, image.width) or np.asarray(mask).sum() < 256
                or not usable_geometry(geometry(mask, box, image.size), box)):
                raise ValueError('four usable in-image masks required; no silent dropping')
        x = feature_batch(self.encoder, self.projection, image, masks, boxes, self.device)
        value = float(ridge_predict(np.mean(x, axis=0, keepdims=True), self.fitted)[0])
        valid = np.isfinite(value) and value >= 1
        low, high = self.card['training_target_range']
        return {'age_days': round(value, 1) if valid else None, 'age_basis': 'DAT', 'age_day_origin': 1,
                'group_size': 4, 'scope': self.card['output_scope'], 'model_version': self.card['model_version'],
                'status': 'predicted_group_research_uncalibrated' if valid else 'abstained_invalid_regression_output',
                'outside_training_range': bool(value < low or value > high) if valid else None}


def train(config_path):
    import torch
    cfg = read(config_path)
    source_cfg = read(cfg['source_test_config'])
    _, parent_card, dev_photos, _, _, fingerprint = preflight(source_cfg)
    source = Path(source_cfg['run_dir'])
    training_cfg = read(source_cfg['training_config'])
    _, parts, sources = load_season_only(training_cfg)
    train_records = read(source/'metrics.json')['train']['predictions']
    with np.load(source/'training-features.npz', allow_pickle=False) as cache:
        x, y, ids, photo_weights = checked_training(cache, train_records, parts['train'], sources['1st']['annotations'])
    grouped_x, grouped_photos = pool_features(x, train_records)
    parent = Path(cfg['parent_development_dir'])
    parent_metrics = read(parent/'metrics.json')
    if digest(parent/'development-features.jsonl') != parent_metrics['features_sha256']:
        raise ValueError('completed parent development features changed')
    old_fingerprint = read(Path(source_cfg['evaluation_dir'])/'fingerprint.json')
    if fingerprint != old_fingerprint or read(parent/'preservation-check.json')['after']['source_weights'] != digest(source/'final.pth'):
        raise ValueError('original model or numerical provenance changed')
    protected = {'source_weights': source/'final.pth', 'training_cache': source/'training-features.npz',
                 'group_comparison_features': parent/'development-features.jsonl',
                 'reference_predictions': parent/'baseline-predictions.jsonl',
                 'historical_metrics': Path(source_cfg['evaluation_dir'])/'metrics.json',
                 'historical_predictions': Path(source_cfg['evaluation_dir'])/'photos.jsonl',
                 'stage_human': Path(cfg['stage_human']), 'quality_human': Path(cfg['quality_human']),
                 'age_truth': Path(source_cfg['age_labels'])}
    before = {k: digest(v) for k, v in protected.items()}
    out = Path(cfg['group_run_dir'])
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'plan.json', {'scope': 'post_test_photo_mean_feature_training_development',
               'training_season': '1st', 'comparison_season': '2nd_already_consumed', 'bag_size': 4,
               'training_photo_count': len(grouped_photos), 'development_photo_count': len(dev_photos),
               'cnn_updated': False, 'features': 'same 128 RGB + 4 geometry; arithmetic mean before training',
               'alpha': 10., 'training_weights': 'equal dates; equal photos within date',
               'quality_exclusions': [], 'new_independent_test': False, 'group_output_not_individual_stage': True,
               'normalization': 'weighted training photo mean features only', 'protected_inputs': before,
               'implementation_sha256': digest(Path(__file__)), 'source_fingerprint': fingerprint})
    fitted = fit_ridge(grouped_x, [r['truth'] for r in grouped_photos], [r['image_id'] for r in grouped_photos],
                       alpha=10., photo_weights=photo_weights)
    state = torch.load(source/'final.pth', map_location='cpu', weights_only=True)
    original_fit = {k: state[k].numpy() for k in ('mean', 'scale', 'coef', 'target_mean')}
    weights_path = out/'final.pth'
    torch.save({'encoder': state['encoder'], 'projection': state['projection'],
                **{k: torch.as_tensor(v) for k, v in fitted.items()}}, weights_path)
    write_json(weights_path.with_suffix('.model-card.json'), {**parent_card, 'architecture': ARCHITECTURE,
               'model_version': out.name, 'weights_sha256': digest(weights_path), 'trained': True,
               'training_task': 'photo_group_chronological_dat_regression',
               'output_scope': 'single_photo_group_not_individual_stage_or_age', 'training_bag_size': 4,
               'protocol_mode': 'post_test_photo_mean_feature_training_development',
               'parent_weights_sha256': parent_card['weights_sha256'], 'independent_test_evaluated': False,
               'second_season_previously_consumed': True, 'delivery_license_reviewed': False})
    train_scores = score_photos(grouped_photos, ridge_predict(grouped_x, fitted))
    write_json(out/'training-diagnostics.json', {'scope': 'training_fit_only_not_validation', **summarize(train_scores)})
    references = [json.loads(line) for line in (parent/'baseline-predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    feature_rows = [json.loads(line) for line in (parent/'development-features.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(references) != len(dev_photos) or len(feature_rows) != len(dev_photos):
        raise ValueError('all parent photos required')
    dev_x, targets = [], []
    max_control = 0.
    for row, photo, reference in zip(feature_rows, dev_photos, references):
        if (row['image_id'] != photo['image_id'] or row['source_sha256'] != photo['sha256']
            or row['truth'] != photo['truth'] or row['capture_date'] != photo['capture_date']
            or reference['image_id'] != row['image_id'] or row['annotation_ids'] != [c['annotation_id'] for c in reference['crops']]):
            raise ValueError('development group identity mismatch')
        features = np.asarray(row['features'], dtype=float)
        if features.shape != (4, 132) or not np.isfinite(features).all():
            raise ValueError('four finite development crop features required')
        mean = np.mean(features, axis=0)
        expected = float(np.mean([r['predicted'] for r in reference['crops']]))
        control = abs(float(ridge_predict(mean[None], original_fit)[0])-expected)
        if control > 1e-10:
            raise ValueError('same linear regressor must commute with mean pooling')
        max_control = max(max_control, control)
        dev_x.append(mean)
        targets.append({'image_id': photo['image_id'], 'capture_date': photo['capture_date'],
                        'camera_id': photo['camera_id'], 'truth': photo['truth'], 'group_size': 4})
    dev_x = np.stack(dev_x)
    all_scores = {'existing_crop_fit_mean': score_photos(targets, ridge_predict(dev_x, original_fit)),
                  'photo_mean_feature_fit': score_photos(targets, ridge_predict(dev_x, fitted))}
    result = {'scope': 'post_test_development_not_new_independent_test', 'metrics': {}, 'range_metrics': [],
              'linear_pooling_control_max_abs_difference_days': max_control,
              'cnn_updated': False, 'app_updated': False, 'per_instance_performance_claim': False}
    daily = []
    for method, scores in all_scores.items():
        result['metrics'][method] = summarize(scores)
        for label, low, high in [('DAT11_14', 11, 14), ('DAT15_42', 15, 42), ('DAT43_46', 43, 46)]:
            result['range_metrics'].append({'method': method, 'range': label,
                                           **summarize([r for r in scores if low <= r['truth'] <= high])})
        for day in sorted({r['capture_date'] for r in scores}):
            daily.append({'method': method, 'capture_date': day, **summarize([r for r in scores if r['capture_date'] == day])})
        csv_file(out/(method+'-photo-scores.csv'), scores)
    csv_file(out/'daily-errors.csv', daily)
    after = {k: digest(v) for k, v in protected.items()}
    if after != before:
        raise ValueError('protected inputs changed')
    write_json(out/'preservation-check.json', {'unchanged': True, 'before': before, 'after': after})
    write_json(out/'metrics.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    train(parser.parse_args().config)


if __name__ == '__main__':
    main()

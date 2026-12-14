"""Paired post-test development comparison of within-photo DAT aggregation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .age_test import preflight, read
from .data import digest, write_json

METHODS = ('expected_one', 'expected_two_mean', 'four_mean', 'four_median', 'fixed_one', 'fixed_two_mean')
LABELS = {'expected_one': '1개·전체 선택 조합', 'expected_two_mean': '2개 평균·전체 선택 조합',
          'four_mean': '4개 평균', 'four_median': '4개 중앙값',
          'fixed_one': '고정 순서 첫 1개', 'fixed_two_mean': '고정 순서 첫 2개 평균'}


def predictions(values):
    p = np.asarray(values, dtype=float)
    if p.shape != (4,) or not np.isfinite(p).all():
        raise ValueError('exactly four finite original crop predictions required')
    return {'expected_one': p,
            'expected_two_mean': np.array([np.mean(pair) for pair in itertools.combinations(p, 2)]),
            'four_mean': np.array([np.mean(p)]), 'four_median': np.array([np.median(p)]),
            'fixed_one': p[:1], 'fixed_two_mean': np.array([np.mean(p[:2])])}


def photo_scores(row):
    values = [c['predicted'] for c in row['crops']]
    options = predictions(values)
    y = float(row['truth'])
    if not np.isfinite(y):
        raise ValueError('finite DAT truth required')
    shared = {'image_id': row['image_id'], 'capture_date': row['capture_date'], 'camera_id': row['camera_id'],
              'truth_DAT_day1': y, 'crop_prediction_span_days': max(values)-min(values)}
    rows = []
    for method, p in options.items():
        error = p-y
        rows.append({**shared, 'method': method, 'subset_count': len(p),
                     'mae_days': float(np.mean(abs(error))), 'mse_days2': float(np.mean(error**2)),
                     'bias_days': float(np.mean(error)), 'mean_of_subset_predictions': float(np.mean(p)),
                     'subset_prediction_min': float(min(p)), 'subset_prediction_max': float(max(p))})
    return rows


def summarize(rows):
    if not rows or len({r['image_id'] for r in rows}) != len(rows):
        raise ValueError('one nonempty metric row per photo required')
    days = defaultdict(list)
    for row in rows:
        days[row['capture_date']].append(row)
    return {'photo_count': len(rows), 'date_count': len(days),
            'photo_MAE_days': float(np.mean([r['mae_days'] for r in rows])),
            'photo_RMSE_days': float(np.sqrt(np.mean([r['mse_days2'] for r in rows]))),
            'photo_bias_days': float(np.mean([r['bias_days'] for r in rows])),
            'equal_date_MAE_days': float(np.mean([np.mean([r['mae_days'] for r in values]) for values in days.values()]))}


def shared_error(row):
    error = np.array([c['predicted']-row['truth'] for c in row['crops']])
    return ('all_under' if np.all(error < 0) else 'all_over' if np.all(error > 0)
            else 'mixed_or_contains_exact')


def validate_records(records, photos, annotations):
    if len(records) != len(photos):
        raise ValueError('complete original photo list required')
    seen = set()
    for row, photo in zip(records, photos):
        if (row['image_id'] in seen or row['image_id'] != photo['image_id']
            or row['source_sha256'] != photo['sha256'] or row['truth'] != photo['truth']
            or row['capture_date'] != photo['capture_date'] or row['camera_id'] != photo['camera_id']):
            raise ValueError('original photo identity/order/truth changed')
        crops = row['crops']
        ids = [c['annotation_id'] for c in crops]
        known = {a['id'] for a in annotations[photo['coco_image_id']]}
        if (len(ids) != 4 or len(set(ids)) != 4 or not set(ids) <= known
            or ids != sorted(ids, key=lambda aid: hashlib.sha256(str(aid).encode()).digest())):
            raise ValueError('four original ordered crop IDs required')
        predictions([c['predicted'] for c in crops])
        seen.add(row['image_id'])


def csv_file(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config_path):
    cfg = read(config_path)
    source_cfg = read(cfg['source_test_config'])
    _, card, photos, _, annotations, fingerprint = preflight(source_cfg)
    source = Path(source_cfg['evaluation_dir'])
    if (read(source/'fingerprint.json') != fingerprint
        or read(source/'test-consumption.json').get('status') != 'completed'):
        raise ValueError('completed unchanged historical evaluation required')
    reference = read(cfg['reference_preservation'])['after']
    protected = {'historical_metrics': source/'metrics.json', 'historical_predictions': source/'photos.jsonl',
                 'source_weights': Path(source_cfg['run_dir'])/'final.pth',
                 'age_truth': Path(source_cfg['age_labels']), 'stage_human': Path(cfg['stage_human']),
                 'quality_human': Path(cfg['quality_human']), 'historical_consumption': source/'test-consumption.json'}
    before = {name: digest(path) for name, path in protected.items()}
    if any(before[name] != reference[name] for name in before):
        raise ValueError('historical evaluation or protected record changed')
    records = [json.loads(line) for line in (source/'photos.jsonl').read_text(encoding='utf-8').splitlines()]
    validate_records(records, photos, annotations)
    out = Path(cfg['run_dir'])
    out.mkdir(parents=True, exist_ok=False)
    plan = {'scope': 'post_test_within_photo_aggregation_development_not_new_independent_test',
            'source_model': card['model_version'], 'source_fingerprint': fingerprint, 'protected_inputs': before,
            'methods': list(METHODS), 'primary_methods': list(METHODS[:4]),
            'photo_count': len(records), 'original_crops_per_photo': 4,
            'subset_policy': 'all 4 singletons and all 6 unordered pairs; equal subset weight within each photo',
            'loss_policy': 'average subset losses, not loss of averaged subset predictions',
            'fixed_policy': 'first one/two in original SHA256(annotation ID) order; not chosen by target or error',
            'photo_and_date_weighting': 'equal photos; primary equal-date mean of photo losses',
            'quality_exclusions': [], 'prediction_clipping': False,
            'shared_error_rule': 'all four strictly under / all four strictly over / mixed or exact',
            'new_pixels_or_feature_extraction': False, 'model_training': False, 'stage_labels_modified': False,
            'cross_photo_grouping': False, 'runtime_app_changed': False,
            'limitations': 'four selected YOLO polygons, not verified unique whole plants; no multi-image feature learning',
            'implementation_sha256': digest(Path(__file__))}
    write_json(out/'plan.json', plan)
    rows = [score for record in records for score in photo_scores(record)]
    metrics = {method: summarize([r for r in rows if r['method'] == method]) for method in METHODS}
    historical = read(source/'metrics.json')
    if (abs(metrics['four_mean']['photo_MAE_days']-historical['metrics']['photo_mean']['mae_days']) > 1e-10
        or abs(metrics['four_mean']['equal_date_MAE_days']-historical['equal_date_mean_mae_days']) > 1e-10
        or abs(metrics['expected_one']['photo_MAE_days']-historical['metrics']['photo_balanced_crop']['mae_days']) > 1e-10):
        raise ValueError('aggregation controls do not reproduce original metric definitions')
    daily, ranges, cameras, sign_rows = [], [], [], []
    for method in METHODS:
        subset = [r for r in rows if r['method'] == method]
        for day in sorted({r['capture_date'] for r in subset}):
            values = [r for r in subset if r['capture_date'] == day]
            daily.append({'method': method, 'capture_date': day, 'truth_DAT_day1': values[0]['truth_DAT_day1'], **summarize(values)})
        for label, low, high in [('DAT11_14', 11, 14), ('DAT15_42', 15, 42), ('DAT43_46', 43, 46)]:
            values = [r for r in subset if low <= r['truth_DAT_day1'] <= high]
            if values:
                ranges.append({'method': method, 'range': label, **summarize(values)})
        for cam in sorted({r['camera_id'] for r in subset}):
            cameras.append({'method': method, 'camera_id': cam, **summarize([r for r in subset if r['camera_id'] == cam])})
    for label, low, high in [('all', 0, 10000), ('DAT11_14', 11, 14), ('DAT15_42', 15, 42), ('DAT43_46', 43, 46)]:
        values = [r for r in records if low <= r['truth'] <= high]
        counts = Counter(shared_error(r) for r in values)
        sign_rows.append({'range': label, 'photo_count': len(values), **{k: counts[k] for k in ('all_under', 'all_over', 'mixed_or_contains_exact')}})
    indexed = {(r['method'], r['image_id']): r for r in rows}
    paired = Counter()
    for record in records:
        a = indexed[('four_mean', record['image_id'])]['mae_days']
        b = indexed[('four_median', record['image_id'])]['mae_days']
        paired['median_better' if b < a-1e-12 else 'median_worse' if b > a+1e-12 else 'tie'] += 1
    after = {name: digest(path) for name, path in protected.items()}
    if after != before:
        raise ValueError('protected input changed')
    for filename, values in [('photo_scores.csv', rows), ('daily_errors.csv', daily), ('range_errors.csv', ranges),
                             ('camera_errors.csv', cameras), ('shared_error_signs.csv', sign_rows)]:
        csv_file(out/filename, values)
    result = {'scope': plan['scope'], 'metrics': metrics, 'range_metrics': ranges,
              'shared_errors': sign_rows, 'four_median_vs_mean': dict(paired),
              'same_photo_count_for_every_method': len(records), 'model_training': False,
              'runtime_app_changed': False, 'source_model': card['model_version']}
    write_json(out/'preservation-check.json', {'unchanged': True, 'before': before, 'after': after})
    write_json(out/'metrics.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == '__main__':
    main()

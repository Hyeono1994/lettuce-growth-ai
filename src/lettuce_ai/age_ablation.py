"""Post-test development ablations of explicit geometry; never reruns a locked test."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .age_model import AgePredictor, feature_batch, fit_ridge, load_season_only, ridge_predict
from .age_test import aggregate, preflight, read, select_polygons
from .data import digest, inside, write_json

VARIANTS = {'no_size': list(range(128)) + [131], 'rgb_only': list(range(128))}
CONTROL_TOLERANCE = .001


def fit_subset(x, y, image_ids, photo_weights, columns, alpha=10.):
    """Embed a reduced ridge in the existing 132-input inference contract."""
    x = np.asarray(x, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 132 or not columns or len(set(columns)) != len(columns)
        or any(type(c) is not int or c < 0 or c >= 132 for c in columns)):
        raise ValueError('unique valid columns of the 132-feature contract required')
    small = fit_ridge(x[:, columns], y, image_ids, alpha=alpha, photo_weights=photo_weights)
    fitted = {'mean': np.zeros(132), 'scale': np.ones(132), 'coef': np.zeros(132),
              'target_mean': small['target_mean']}
    for name in ('mean', 'scale', 'coef'):
        fitted[name][columns] = small[name]
    return fitted


def checked_training(cache, records, photos, annotations):
    x, y = cache['features'], cache['targets']
    if x.shape != (len(records), 132) or y.shape != (len(records),) or not np.isfinite(x).all():
        raise ValueError('training cache dimensions/values invalid')
    image_index = {p['image_id']: p for p in photos}
    ann_index = {a['id']: a for rows in annotations.values() for a in rows}
    seen, counts = set(), Counter()
    for n, row in enumerate(records):
        photo = image_index[row['image_id']]
        ann = ann_index[row['annotation_id']]
        identity = (row['image_id'], row['annotation_id'])
        if (identity in seen or ann['image_id'] != photo['coco_image_id'] or row['truth'] != photo['target']
            or y[n] != row['truth'] or row['capture_date'] != photo['capture_date']):
            raise ValueError('training cache/photo/target/annotation order mismatch')
        _, _, w, h = ann['bbox']
        expected = [ann['area']/(photo['width']*photo['height']), w/photo['width'],
                    h/photo['height'], ann['area']/(w*h)]
        if not np.allclose(x[n, -4:], expected, rtol=0, atol=1e-12):
            raise ValueError('training geometry cache mismatch')
        seen.add(identity)
        counts[row['image_id']] += 1
    if set(counts) != set(image_index) or set(counts.values()) != {4}:
        raise ValueError('preserve all first-season photos and four original crops per photo')
    dates = Counter(p['capture_date'] for p in photos)
    weights = {p['image_id']: len(photos)/(len(dates)*dates[p['capture_date']]) for p in photos}
    return x, y, [r['image_id'] for r in records], weights


def verify_control(features, fitted, expected, tolerance=CONTROL_TOLERANCE):
    values = ridge_predict(features, fitted)
    expected = np.asarray(expected, dtype=float)
    if expected.shape != values.shape or not np.isfinite(values).all() or not np.isfinite(expected).all():
        raise ValueError('baseline control shape/values invalid')
    error = float(np.max(np.abs(values - expected)))
    if error > tolerance:
        raise ValueError(f'baseline reproduction failed: {error} > {tolerance}')
    return error


def checked_cached(row, photo, original):
    if (row['image_id'] != photo['image_id'] or row['source_sha256'] != photo['sha256']
        or row['truth'] != photo['truth'] or row['capture_date'] != photo['capture_date']
        or row['annotation_ids'] != [c['annotation_id'] for c in original['crops']]):
        raise ValueError('cached development row identity/order mismatch')
    x = np.asarray(row['features'], dtype=float)
    if x.shape != (len(row['annotation_ids']), 132) or not len(x) or not np.isfinite(x).all():
        raise ValueError('cached development feature dimensions/values invalid')
    return x


def run(config_path, resume=False):
    import torch
    cfg = read(config_path)
    source_cfg = read(cfg['source_test_config'])
    # Reuse provenance checks only. The historical test's output is never written or rerun.
    old_plan, card, photos, root, annotations, source_fingerprint = preflight(source_cfg)
    source = Path(source_cfg['run_dir'])
    evaluation = Path(source_cfg['evaluation_dir'])
    completed = read(evaluation/'test-consumption.json')
    old_metrics = read(evaluation/'metrics.json')
    if completed.get('status') != 'completed' or old_metrics['weights_sha256'] != card['weights_sha256']:
        raise ValueError('completed historical evaluation required; this is post-test development')
    if read(evaluation/'fingerprint.json') != source_fingerprint:
        raise ValueError('historical numerical implementation/source fingerprints changed')
    training_cfg = read(source_cfg['training_config'])
    _, parts, train_sources = load_season_only(training_cfg)
    training = read(source/'metrics.json')['train']['predictions']
    with np.load(source/'training-features.npz', allow_pickle=False) as cache:
        x, y, ids, weights = checked_training(cache, training, parts['train'], train_sources['1st']['annotations'])
    source_state = torch.load(source/'final.pth', map_location='cpu', weights_only=True)
    base_fit = {k: source_state[k].numpy() for k in ('mean', 'scale', 'coef', 'target_mean')}
    reproduced = fit_ridge(x, y, ids, alpha=10., photo_weights=weights)
    for key in base_fit:
        if not np.allclose(base_fit[key], reproduced[key], rtol=0, atol=1e-10):
            raise ValueError('cached training recipe does not reproduce source ridge')
    training_control = verify_control(x, base_fit, [r['predicted'] for r in training], tolerance=1e-8)
    originals = [json.loads(line) for line in (evaluation/'photos.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(originals) != len(photos) or any(not r['crops'] for r in originals):
        raise ValueError('complete original photo/crop list required')
    protected = {'source_weights': source/'final.pth', 'training_cache': source/'training-features.npz',
                 'source_training_metrics': source/'metrics.json', 'historical_metrics': evaluation/'metrics.json',
                 'historical_predictions': evaluation/'photos.jsonl', 'historical_consumption': evaluation/'test-consumption.json',
                 'age_truth': Path(source_cfg['age_labels']), 'age_dates': Path(source_cfg['age_config']),
                 'stage_human': Path(cfg['human_stage_manifest']), 'quality_human': Path(cfg['quality_judgments'])}
    protected_hashes = {name: digest(path) for name, path in protected.items()}
    control_mode = cfg.get('baseline_control_mode', 'strict_historical')
    if control_mode not in ('strict_historical', 'fresh_paired_features'):
        raise ValueError('unknown baseline control mode')
    prefix_path = Path(cfg['verified_prefix_cache']) if cfg.get('verified_prefix_cache') else None
    if prefix_path and control_mode != 'fresh_paired_features':
        raise ValueError('prefix reuse is only explicit fresh paired development')
    plan = {'scope': 'post_test_development_ablation_not_new_independent_test',
            'training_season': '1st', 'comparison_season': '2nd_already_consumed',
            'training_photo_count': len(parts['train']), 'training_crop_count': len(training),
            'comparison_photo_count': len(photos), 'variants': VARIANTS, 'baseline_features': list(range(132)),
            'ridge_alpha': 10., 'weighting': 'equal total training weight per capture date; equal photos within date',
            'target_input': 'DAT day1; filename/date/camera/stage never predictive inputs',
            'quality_exclusions': [], 'crop_selection': 'identical original four polygons and batch per photo',
            'cnn_changed': False, 'augmentation': None, 'normalization': 'training-only weighted fit per variant',
            'baseline_reproduction_tolerance_days': CONTROL_TOLERANCE,
            'baseline_control_mode': control_mode,
            'verified_prefix_sha256': digest(prefix_path) if prefix_path else None,
            'repeat_policy': 'when historical difference exceeds .001 days, repeat current extraction; require 1e-8 day agreement',
            'historical_source_fingerprint': source_fingerprint, 'protected_inputs': protected_hashes,
            'implementation_sha256': digest(Path(__file__)), 'device': cfg.get('device', 'cuda'),
            'torch_version': str(torch.__version__), 'numpy_version': np.__version__,
            'python': sys.version, 'new_independent_data_required_for_final_claim': True,
            'primary_metric': 'equal-date photo-mean MAE; paired full comparison sample',
            'runtime_app_updated': False}
    out = Path(cfg['run_dir'])
    if out.exists():
        if (out/'metrics.json').exists() or not resume or read(out/'plan.json') != plan:
            raise ValueError('preserve existing run; resume only unfinished identical plan')
    else:
        if resume:
            raise ValueError('no prior run to resume')
        out.mkdir(parents=True)
        write_json(out/'plan.json', plan)
        for name, columns in VARIANTS.items():
            fitted = fit_subset(x, y, ids, weights, columns)
            dest = out/name/'final.pth'
            dest.parent.mkdir()
            torch.save({'encoder': source_state['encoder'], 'projection': source_state['projection'],
                        **{k: torch.as_tensor(v) for k, v in fitted.items()}}, dest)
            write_json(dest.with_suffix('.model-card.json'), {**card,
                       'model_version': out.name+'-'+name, 'weights_sha256': digest(dest),
                       'parent_weights_sha256': card['weights_sha256'], 'explicit_feature_columns': columns,
                       'protocol_mode': 'post_test_development_ablation', 'independent_test_evaluated': False,
                       'second_season_previously_consumed': True, 'runtime_app_updated': False,
                       'limitation': 'RGB crop can still encode apparent size; zeroed explicit geometry is not physical scale invariance'})
        write_json(out/'training-control.json', {'baseline_max_abs_difference_days': training_control,
                   'original_ridge_reproduced': True, 'photo_count': len(parts['train']), 'crop_count': len(training)})
    del source_state
    fitted_models = {'baseline': base_fit}
    for name in VARIANTS:
        path = out/name/'final.pth'
        if digest(path) != read(path.with_suffix('.model-card.json'))['weights_sha256']:
            raise ValueError('candidate checkpoint changed')
        state = torch.load(path, map_location='cpu', weights_only=True)
        fitted_models[name] = {k: state[k].numpy() for k in ('mean', 'scale', 'coef', 'target_mean')}
        del state
    torch.set_num_threads(4)
    device = cfg.get('device', 'cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    predictor = AgePredictor(source/'final.pth', device, allow_research=True)
    journal = out/'development-features.jsonl'
    if prefix_path and not journal.exists():
        journal.write_bytes(prefix_path.read_bytes())
    cached = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    if len(cached) > len(photos):
        raise ValueError('cache exceeds photo list')
    records = {name: [] for name in fitted_models}
    max_control = 0.
    drift_rows = []
    write_json(out/'progress.json', {'status': 'development_comparison_started', 'photos_done': len(cached),
                                    'photos_total': len(photos), 'independent_test': False})
    with journal.open('a', encoding='utf-8', newline='\n') as file:
        for n, (photo, original) in enumerate(zip(photos, originals)):
            if (original['image_id'] != photo['image_id'] or original['source_sha256'] != photo['sha256']
                or original['truth'] != photo['truth']):
                raise ValueError('original comparison journal changed')
            path = inside(root, photo['relative_path'])
            if digest(path) != photo['sha256']:
                raise ValueError('source image changed')
            if n < len(cached):
                row = cached[n]
                features = checked_cached(row, photo, original)
            else:
                with Image.open(path) as image_file:
                    image = image_file.convert('RGB')
                masks, boxes, selected, _ = select_polygons(image, annotations[photo['coco_image_id']], old_plan)
                if selected != [r['annotation_id'] for r in original['crops']]:
                    raise ValueError('comparison polygon selection changed')
                features = feature_batch(predictor.encoder, predictor.projection, image, masks, boxes, device)
                row = {'image_id': photo['image_id'], 'source_sha256': photo['sha256'], 'truth': photo['truth'],
                       'capture_date': photo['capture_date'], 'annotation_ids': selected, 'features': features.tolist()}
                checked_cached(row, photo, original)
            historical = np.array([r['predicted'] for r in original['crops']])
            current = ridge_predict(features, base_fit)
            control = float(np.max(np.abs(current-historical)))
            if control_mode == 'strict_historical':
                verify_control(features, base_fit, historical)
            elif control > CONTROL_TOLERANCE:
                # Do not loosen the historical check or change its stored predictions.
                # This new protocol compares all regressors on one shared fresh tensor.
                with Image.open(path) as image_file:
                    image = image_file.convert('RGB')
                repeat_masks, repeat_boxes, repeat_ids, _ = select_polygons(image, annotations[photo['coco_image_id']], old_plan)
                if repeat_ids != row['annotation_ids']:
                    raise ValueError('repeat polygon identity mismatch')
                repeated = feature_batch(predictor.encoder, predictor.projection, image, repeat_masks, repeat_boxes, device)
                repeat_error = verify_control(repeated, base_fit, current, tolerance=1e-8)
                if not np.array_equal(repeated, features):
                    raise ValueError('current extraction is not exactly repeatable')
                drift_rows.append({'image_id': photo['image_id'], 'max_abs_difference_days': control,
                                   'historical': historical.tolist(), 'fresh': current.tolist(),
                                   'repeat_max_abs_difference_days': repeat_error})
            max_control = max(max_control, control)
            if n >= len(cached):
                file.write(json.dumps(row, ensure_ascii=False)+'\n')
                file.flush()
            for name, fitted in fitted_models.items():
                values = ridge_predict(features, fitted)
                if not np.isfinite(values).all():
                    raise ValueError('nonfinite development prediction')
                records[name].append({**{k: original[k] for k in ('image_id', 'source_sha256', 'truth', 'capture_date', 'camera_id')},
                                      'crops': [{'annotation_id': aid, 'predicted': float(p)}
                                                for aid, p in zip(row['annotation_ids'], values)]})
            if (n+1) % 100 == 0 or n+1 == len(photos):
                progress = {'status': 'development_comparison_running', 'photos_done': n+1, 'photos_total': len(photos),
                            'baseline_max_abs_difference_days': max_control, 'independent_test': False}
                write_json(out/'progress.json', progress)
                print(json.dumps(progress), flush=True)
    results = {name: aggregate(rows, old_plan['baselines'], card['training_target_range']) for name, rows in records.items()}
    # The baseline is a reproduction check, not another test claim.
    if (control_mode == 'strict_historical'
        and abs(results['baseline']['equal_date_mean_mae_days']-old_metrics['equal_date_mean_mae_days']) > CONTROL_TOLERANCE):
        raise ValueError('aggregate baseline mismatch')
    after = {name: digest(path) for name, path in protected.items()}
    if after != protected_hashes:
        raise ValueError('protected source/model/human record changed')
    write_json(out/'preservation-check.json', {'unchanged': True, 'before': protected_hashes, 'after': after})
    for name, rows in records.items():
        with (out/(name+'-predictions.jsonl')).open('w', encoding='utf-8', newline='\n') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False)+'\n')
    result = {'scope': plan['scope'], 'baseline_max_abs_difference_days': max_control, 'variants': results,
              'baseline_control_mode': control_mode, 'historical_drift_photos': drift_rows,
              'historical_equal_date_MAE_days': old_metrics['equal_date_mean_mae_days'],
              'historical_photo_MAE_days': old_metrics['metrics']['photo_mean']['mae_days'],
              'model_replaced_in_app': False, 'quality_exclusions_applied': False,
              'features_sha256': digest(journal), 'plan_sha256': digest(out/'plan.json')}
    write_json(out/'metrics.json', result)
    write_json(out/'progress.json', {'status': 'completed_development_comparison', 'photos_done': len(photos),
                                    'photos_total': len(photos), 'independent_test': False})
    print(json.dumps({name: {'photo_mae': v['metrics']['photo_mean']['mae_days'],
                            'equal_date_mae': v['equal_date_mean_mae_days']} for name, v in results.items()}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.config, args.resume)


if __name__ == '__main__':
    main()

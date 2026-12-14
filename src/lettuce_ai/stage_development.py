"""Explicit paired stage development, retaining historical cohorts without independence claims."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .data import digest, inside, write_json
from .dino_stage import (MODES, center_crop, extract_features, fit_linear, load_backbone,
                         probabilities, verify_artifact)
from .stage import CLASSES, make_model, masked_crop, metrics, tensor_image


def development_rows(document, protocol, archived):
    """Historic roles are diagnostic cohorts only; bed is never a physical identity."""
    rows, seen_ids, seen_instances = {}, set(), set()
    for row in document['records']:
        identity = (row['season_id'], row['coco_image_id'], row['polygon_annotation_id'])
        if row['review_id'] in seen_ids or identity in seen_instances:
            raise ValueError('duplicate review/instance identity')
        seen_ids.add(row['review_id']); seen_instances.add(identity)
        if (row['season_id'] != '1st' or row['human_confirmed'] is not True
                or row['label_source'] != 'human_confirmed_crop_review'
                or row['observed_stage'] not in (*CLASSES, 'UNSURE')):
            raise ValueError('first-season explicit human stages required')
        rows[row['review_id']] = row
    training = protocol['train_ids']; diagnostic = protocol['diagnostic_validation_ids']
    if (len(set(training)) != len(training) or len(set(diagnostic)) != len(diagnostic)
            or set(training) & set(diagnostic)):
        raise ValueError('duplicate/overlapping cohort IDs')
    if set(training+diagnostic) != {r['review_id'] for r in rows.values() if r['observed_stage'] in CLASSES}:
        raise ValueError('historic cohort must cover all confirmed non-UNSURE labels')
    for ids, role, key in [(training, 'train', 'train'), (diagnostic, 'val', 'assisted_validation_diagnostic')]:
        truth_rows = archived[key]['predictions']
        truth_by_id = {r['review_id']: r['truth'] for r in truth_rows}
        if len(truth_by_id) != len(truth_rows) or set(truth_by_id) != set(ids):
            raise ValueError('historic truth cohort changed')
        for rid in ids:
            if rows[rid]['split_role'] != role or rows[rid]['observed_stage'] != truth_by_id[rid]:
                raise ValueError('historic human label or role changed')
    photos = [{rows[rid]['image_sha256'] for rid in ids} for ids in (training, diagnostic)]
    if photos[0] & photos[1]:
        raise ValueError('exact source photo crosses development roles')
    if {rows[rid]['observed_stage'] for rid in training} != set(CLASSES):
        raise ValueError('all training classes required')
    return [rows[rid] for rid in training], [rows[rid] for rid in diagnostic]


def evaluate(rows, probs):
    probs = np.asarray(probs)
    if (probs.shape != (len(rows), 3) or not np.isfinite(probs).all() or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1, atol=1e-6)):
        raise ValueError('invalid probabilities')
    truth = np.array([CLASSES.index(r['observed_stage']) for r in rows])
    pred, scores = probs.argmax(1), probs.max(1)
    result = metrics(truth, pred)
    emitted = scores >= .6
    result['threshold_0_60'] = {'emitted': int(emitted.sum()), 'abstained': int((~emitted).sum()),
                               'correct_emitted': int(((pred == truth) & emitted).sum()),
                               'coverage': float(emitted.mean()), 'calibrated': False}
    result['predictions'] = [{'review_id': r['review_id'], 'truth': r['observed_stage'],
                              'predicted': CLASSES[int(p.argmax())], 'stage_score': float(p.max()),
                              'probabilities': dict(zip(CLASSES, map(float, p)))} for r, p in zip(rows, probs)]
    return result


def fit_sanity(model, features, truth):
    import torch
    # Same existing head/encoder; no augmentation/dropout, fixed 500 full-batch updates.
    model.cpu().eval()
    model.head.requires_grad_(True)
    x, y = torch.from_numpy(features.astype(np.float32)), torch.tensor(truth)
    counts = np.bincount(truth, minlength=3)
    weights = torch.tensor(len(truth)/(3*counts), dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.001, weight_decay=.01)
    history = []
    for step in range(1, 501):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model.head(x), y, weight=weights)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite sanity loss')
        loss.backward(); optimizer.step()
        if step in (1, 10, 50, 100, 200, 500):
            with torch.no_grad():
                logits = model.head(x)
                history.append({'step': step, 'train_accuracy': float((logits.argmax(1) == y).float().mean()),
                                'train_loss': float(torch.nn.functional.cross_entropy(logits, y, weight=weights))})
    return history


def run(config_path):
    import torch
    from .training_data import decode_rle
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    if cfg.get('experiment_kind') != 'post_test_stage_development':
        raise ValueError('explicit post-test stage development required')
    out, report = Path(cfg['run_dir']), Path(cfg['report_dir'])
    if out.exists() or report.exists():
        raise ValueError('preserve existing runs/reports')
    source_cfg = json.loads(Path(cfg['source_config']).read_text(encoding='utf-8'))
    old_run = Path(source_cfg['run_dir'])
    review_path = Path(source_cfg['review_manifest'])
    protocol_path, metrics_path = old_run/'protocol.json', old_run/'metrics.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    archived = json.loads(metrics_path.read_text(encoding='utf-8'))
    if protocol['review_manifest_sha256'] != digest(review_path):
        raise ValueError('historic human manifest checksum changed')
    document = json.loads(review_path.read_text(encoding='utf-8'))
    train, diagnostic = development_rows(document, protocol, archived)
    if (len(train), len(diagnostic), len(document['records'])) != (61, 29, 105):
        raise ValueError('this frozen pilot comparison requires 61/29/105 records')
    all_rows = train+diagnostic
    coco_path = Path(source_cfg['coco'])
    notice_path = coco_path.parent/'physical-identity-status.json'
    notice = json.loads(notice_path.read_text(encoding='utf-8'))
    if (notice.get('manifest_sha256') != digest(coco_path.parent/'manifest.json')
            or notice.get('physical_tray_identity_confirmed') is not False
            or notice.get('bed_is_persistent_plant_id') is not False):
        raise ValueError('explicit unresolved physical identity notice required')
    artifact, _, _ = verify_artifact(cfg['backbone_dir'])
    source = old_run/'final.pth'
    source_card = json.loads(source.with_suffix('.model-card.json').read_text(encoding='utf-8'))
    if source_card['weights_sha256'] != digest(source):
        raise ValueError('source stage model changed')
    protected = [review_path, protocol_path, metrics_path, source, source.with_suffix('.model-card.json'),
                 Path(source_cfg['binary_weights']), coco_path, coco_path.parent/'manifest.json', notice_path]
    protected.extend(Path(p) for p in cfg['additional_protected_files'])
    protected = list(dict.fromkeys(protected))
    before = {str(p.resolve()): digest(p) for p in protected}
    torch.manual_seed(43); np.random.seed(43); torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = cfg.get('device', 'cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    out.mkdir(parents=True); report.mkdir(parents=True)
    plan = {'experiment_kind': cfg['experiment_kind'], 'seed': 43,
            'train_ids': protocol['train_ids'], 'diagnostic_ids': protocol['diagnostic_validation_ids'],
            'cohort_scope': 'paired historical development only; physical plants may overlap; assisted human labels',
            'independent_test_evaluated': False, 'physical_tray_identity_confirmed': False,
            'second_season_images_used_in_this_run': False, 'previous_second_season_test_already_consumed': True,
            'review_manifest_sha256': digest(review_path), 'source_stage_sha256': digest(source),
            'backbone_artifact_sha256': digest(Path(cfg['backbone_dir'])/'artifact.json'),
            'backbone_weights_sha256': artifact['weights_sha256'], 'backbone_revision': artifact['revision'],
            'candidates': ['legacy', 'training_fit_sanity', *MODES],
            'input': 'target mask neutral background, padded 224; no metadata predictors',
            'center_roi': 'bbox center, square side 0.5*longest bbox side, clamped; not verified head',
            'linear_fit': {'standardization': 'train only', 'loss': 'mean class-balanced CE + .5*.01*sum(weight^2)',
                           'optimizer': 'float64 CPU LBFGS lr1 max_iter300 max_eval600 strong_wolfe',
                           'tolerance_grad': 1e-7, 'tolerance_change': 1e-9, 'zero_initialization': True},
            'sanity_fit': {'steps': 500, 'full_batch': True, 'augmentation': False, 'dropout': False,
                           'optimizer': 'AdamW head only lr.001 weight_decay.01', 'init': 'legacy final head'},
            'evaluation': 'all candidates fit before diagnostic scoring; argmax plus fixed uncalibrated .60 coverage',
            'selection': 'fixed endpoints, no diagnostic parameter search, no automatic app replacement',
            'implementation_sha256': {p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name('dino_stage.py')]},
            'protected_before': before}
    write_json(out/'plan.json', plan)
    coco = json.loads(coco_path.read_text(encoding='utf-8'))
    anns = {a['id']: a for a in coco['annotations']}; images = {im['id']: im for im in coco['images']}
    whole, centers, roi_meta, checked = [], [], [], set()
    for row in all_rows:
        path = inside(source_cfg['source_root'], row['source_relative_path'])
        if path not in checked:
            if digest(path) != row['image_sha256']:
                raise ValueError('source photo changed')
            checked.add(path)
        ann, record = anns[row['polygon_annotation_id']], images[row['coco_image_id']]
        if (ann['image_id'] != row['coco_image_id'] or record['file_name'] != row['source_relative_path']
                or ann['bbox'] != row['bbox']):
            raise ValueError('annotation/photo correspondence changed')
        with Image.open(path) as im:
            if im.size != (record['width'], record['height']):
                raise ValueError('source dimensions changed')
            x, y, w, h = ann['bbox']; box = (x, y, x+w, y+h)
            mask = decode_rle(ann['segmentation'], im.width, im.height)
            whole.append(masked_crop(im, mask, box))
            center, meta = center_crop(im, mask, box); centers.append(center)
            roi_meta.append({'review_id': row['review_id'], **meta})
    write_json(out/'center-rois.json', roi_meta)
    # Save all 90 paired views; do not select examples based on the candidate errors.
    for page in range((len(all_rows)+14)//15):
        sheet = Image.new('RGB', (600, 5*160), 'white'); draw = ImageDraw.Draw(sheet)
        for j, i in enumerate(range(page*15, min(len(all_rows), (page+1)*15))):
            col, line = j%3, j//3
            for offset, im in [(0, whole[i]), (100, centers[i])]:
                sheet.paste(ImageOps.contain(im, (98, 126)), (col*200+offset, line*160+25))
            draw.text((col*200+2, line*160+4), all_rows[i]['review_id']+' '+all_rows[i]['observed_stage'], fill='black')
        sheet.save(report/f'whole-center-{page+1}.jpg', quality=92)
    legacy = make_model(); legacy.load_state_dict(torch.load(source, map_location='cpu', weights_only=True))
    legacy.requires_grad_(False).to(device).eval()
    legacy_features, legacy_probs = [], []
    with torch.inference_mode():
        for im in whole:  # Match original singleton inference contract.
            f = legacy.encoder(tensor_image(im).unsqueeze(0).to(device))
            legacy_features.append(f.cpu().numpy()[0])
            legacy_probs.append(legacy.head(f).softmax(1).cpu().numpy()[0])
    features = np.array(legacy_features)
    archived_preds = {r['review_id']: r['predicted'] for key in ('train', 'assisted_validation_diagnostic') for r in archived[key]['predictions']}
    mismatches = [r['review_id'] for r, p in zip(all_rows, legacy_probs) if CLASSES[int(p.argmax())] != archived_preds[r['review_id']]]
    write_json(out/'legacy-reproduction.json', {'argmax_mismatches': mismatches, 'singleton_inference': True})
    if mismatches:
        raise ValueError('legacy argmax reproduction failed; preserve and investigate')
    n = len(train); y = np.array([CLASSES.index(r['observed_stage']) for r in train])
    history = fit_sanity(legacy, features[:n], y)
    write_json(out/'sanity-history.json', history)
    with torch.no_grad():
        sanity_probs = legacy.head(torch.from_numpy(features.astype(np.float32))).softmax(1).numpy()
    torch.save(legacy.head.state_dict(), out/'sanity-head.pth')
    del legacy
    backbone, _ = load_backbone(cfg['backbone_dir'], device)
    dino_features = extract_features(backbone, whole, centers, device)
    del backbone
    np.savez_compressed(out/'features.npz', legacy=features, **dino_features)
    heads, fitting = {}, {}
    for mode in MODES:
        heads[mode], fitting[mode] = fit_linear(dino_features[mode][:n], y)
        weight_path = out/(mode+'.pth'); torch.save(heads[mode], weight_path)
        write_json(weight_path.with_suffix('.model-card.json'), {
            'architecture': 'frozen_dinov2_vits14_linear_stage', 'feature_mode': mode, 'classes': list(CLASSES),
            'experiment_kind': cfg['experiment_kind'], 'model_version': out.name+'-'+mode,
            'weights_sha256': digest(weight_path), 'backbone_weights_sha256': artifact['weights_sha256'],
            'backbone_artifact_sha256': plan['backbone_artifact_sha256'], 'backbone_revision': artifact['revision'],
            'label_source': 'human_confirmed_crop_review', 'training_count': n, 'diagnostic_count': len(diagnostic),
            'independent_test_evaluated': False, 'physical_tray_identity_confirmed': False,
            'stage_confidence_calibrated': False, 'automatic_app_replacement': False,
            'backbone_stated_license': 'Apache-2.0', 'delivery_license_reviewed': False,
            'center_is_verified_head': False, 'growth_age_available': False})
    write_json(out/'fit.json', fitting)
    write_json(out/'fitting-complete.json', {'all_candidates_fitted': True, 'diagnostic_scoring_started': False})
    all_probs = {'legacy': np.asarray(legacy_probs), 'training_fit_sanity': sanity_probs,
                 **{mode: probabilities(dino_features[mode], heads[mode]) for mode in MODES}}
    results = {name: {'train': evaluate(train, p[:n]), 'diagnostic': evaluate(diagnostic, p[n:])}
               for name, p in all_probs.items()}
    write_json(out/'metrics.json', results)
    with (report/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file); writer.writerow(['model', 'cohort', 'review_id', 'truth', 'predicted', 'score', 'emitted_0_60'])
        for name, sets in results.items():
            for role, result in sets.items():
                for row in result['predictions']:
                    writer.writerow([name, role, row['review_id'], row['truth'], row['predicted'], row['stage_score'], row['stage_score'] >= .6])
    after = {path: digest(Path(path)) for path in before}
    write_json(out/'preservation.json', {'unchanged': before == after, 'before': before, 'after': after,
                                        'source_images_checked': len(checked), 'human_records_retained': len(document['records'])})
    if before != after:
        raise ValueError('protected original artifact changed')
    lines = ['# 생육단계 고정 특징 개발 비교', '',
             '사람 판정 학습 61개 / 진단 29개를 고정했다. 실제 개체 독립성이 확인되지 않았고 AI 보조 판정이 포함된다. 독립 검증 정확도가 아니다.', '',
             '| 모델 | 학습 정답 | 진단 정답 | 진단 macro-F1 | VG recall | HI recall | HE recall | .60 출력/정답 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, sets in results.items():
        tr, d = sets['train'], sets['diagnostic']; t = d['threshold_0_60']
        recalls = [f"{d['per_class'][s]['recall']:.1%}" for s in CLASSES]
        lines.append(f"| {name} | {tr['correct']}/{tr['count']} | {d['correct']}/{d['count']} ({d['accuracy']:.1%}) | {d['macro_f1']:.4f} | "+' | '.join(recalls)+f" | {t['emitted']}/{t['correct_emitted']} |")
    lines += ['', '.60 출력/정답은 출력한 개수 / 그중 정답 개수다. 출력 일부 정확도를 전체 성능으로 표시하지 않는다. 점수는 보정되지 않았다.', '',
              '중앙 ROI는 bbox 중심의 고정 영역이며 결구부 정답이 아니다. 조각 마스크와 가림 한계가 남는다. 전체+중앙 입력은 특징 수와 패널 수가 함께 증가하므로 개선을 중앙 생리 특징의 증명으로 해석하지 않는다.', '',
              '500회 학습 적합 진단은 기존 backbone을 고정하고 증강/Dropout 없이 기존 head를 추가 최적화한 것이다. 학습 사례 암기 가능성과 일반화 성능은 구분한다.', '',
              '모든 후보의 학습을 마친 뒤 같은 진단 자료를 비교했다. 날짜·폴더·bed·카메라는 예측 입력에서 제외했다. 기존 원본·판정·일차 정답·가중치는 해시가 유지됐다. 앱 기본 모델은 교체하지 않았다.', '',
              '추론: lettuce_ai.dino_stage.DinoStagePredictor(head_path, backbone_dir, allow_research=True). 공식 로컬 vendor와 모델 파일을 함께 보관해야 하며 최초 준비 외에는 네트워크가 필요 없다.', '',
              '표본 전체의 전체/중앙 입력은 whole-center-1.jpg ~ whole-center-6.jpg, 개별 예측은 predictions.csv, 고정 계획·모델 카드·학습 기록은 run 폴더에 보존했다.']
    (report/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({name: {role: {k: result[k] for k in ('correct', 'count', 'accuracy', 'macro_f1', 'threshold_0_60')}
                                 for role, result in sets.items()} for name, sets in results.items()}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    run(parser.parse_args().config)


if __name__ == '__main__':
    main()

"""Validate and archive human mask-quality observations without changing training data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .data import digest, inside, write_json

FIELDS = ['review_id', 'batch_sha256', 'season_id', 'image_id', 'annotation_id',
          'image_sha256', 'truth_DAT_day1', 'predicted_DAT', 'quality_verdict',
          'human_confirmed', 'notes']
VERDICTS = {'usable_whole_plant', 'partial_fragment', 'occluded_or_border', 'image_quality', 'unsure'}
LABELS = {'usable_whole_plant': '개체 전체', 'partial_fragment': '잎·일부분 조각',
          'occluded_or_border': '가림·경계 잘림', 'image_quality': '흐림·조명 등 사진 품질',
          'unsure': '판정 유보'}


def validate_csv(payload, cases):
    reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig'), newline=''))
    if reader.fieldnames != FIELDS:
        raise ValueError('quality CSV header mismatch')
    expected = {r['review_id']: r for r in cases['records']}
    if not expected or len(expected) != len(cases['records']):
        raise ValueError('empty or duplicate source cases')
    seen, result = set(), []
    for row in reader:
        rid = row['review_id']
        if None in row or any(v is None for v in row.values()) or rid not in expected or rid in seen:
            raise ValueError('unknown/duplicate/malformed CSV row')
        source = expected[rid]
        fixed = {'batch_sha256': cases['batch_sha256'], 'season_id': source['season_id'],
                 'image_id': source['image_id'], 'annotation_id': str(source['annotation_id']),
                 'image_sha256': source['image_sha256']}
        if any(row[k] != value for k, value in fixed.items()):
            raise ValueError(f'{rid}: source identity mismatch')
        for column, key in [('truth_DAT_day1', 'truth'), ('predicted_DAT', 'predicted')]:
            value = float(row[column])
            if not math.isfinite(value) or value != source[key]:
                raise ValueError(f'{rid}: truth or archived prediction changed')
        verdict = row['quality_verdict']
        if verdict not in VERDICTS | {''} or row['human_confirmed'] not in {'true', 'false'}:
            raise ValueError(f'{rid}: invalid verdict or confirmation')
        confirmed = row['human_confirmed'] == 'true'
        if confirmed and not verdict:
            raise ValueError(f'{rid}: confirmation without verdict')
        # Draft choices remain drafts. Formula-safe exported notes are preserved verbatim.
        result.append({**source, 'quality_verdict': verdict, 'human_confirmed': confirmed,
                       'notes_csv': row['notes'], 'training_action': 'none'})
        seen.add(rid)
    if seen != set(expected):
        raise ValueError('CSV must include every source case, including pending rows')
    return sorted(result, key=lambda r: r['review_id'])


def verify_sources(records, config):
    """Bind observations to prepared COCO, manifest and actual read-only image bytes."""
    specs = {s['season_id']: s for s in config['datasets']}
    checked = []
    for season in sorted({r['season_id'] for r in records}):
        spec = specs[season]
        manifest = json.loads(Path(spec['manifest']).read_text(encoding='utf-8'))
        if digest(Path(spec['coco'])) != manifest['coco_sha256']:
            raise ValueError('COCO digest changed')
        coco = json.loads(Path(spec['coco']).read_text(encoding='utf-8'))
        images = {r['image_id']: r for r in manifest['images']}
        annotations = {r['id']: r for r in coco['annotations']}
        for row in records:
            if row['season_id'] != season:
                continue
            image = images[row['image_id']]
            ann = annotations[row['annotation_id']]
            if ann['image_id'] != image['coco_image_id'] or image['sha256'] != row['image_sha256']:
                raise ValueError('annotation/image binding changed')
            path = inside(Path(spec['root']), image['relative_path'])
            if digest(path) != row['image_sha256']:
                raise ValueError('original image bytes changed')
        checked.append({'season_id': season, 'manifest_sha256': digest(Path(spec['manifest'])),
                        'coco_sha256': manifest['coco_sha256']})
    return checked


def summarize(records):
    confirmed = [r for r in records if r['human_confirmed']]
    def group(rows):
        return {'count': len(rows), 'verdict_counts': dict(Counter(r['quality_verdict'] for r in rows)),
                'selected_crop_mae_days': (sum(abs(r['predicted'] - r['truth']) for r in rows) / len(rows)
                                           if rows else None)}
    return {'total': len(records), 'confirmed': len(confirmed), 'pending': len(records) - len(confirmed),
            'draft_count': sum(bool(r['quality_verdict']) and not r['human_confirmed'] for r in records),
            'verdict_counts': dict(Counter(r['quality_verdict'] for r in confirmed)),
            'by_selection_role': {role: group([r for r in confirmed if r['selection_role'] == role])
                                  for role in sorted({r['selection_role'] for r in records})},
            'by_verdict': {verdict: group([r for r in confirmed if r['quality_verdict'] == verdict])
                           for verdict in sorted(VERDICTS)},
            'automatic_training_changes': False,
            'scope': 'post_test_selected_cases_only_not_population_accuracy_or_causal_evidence'}


def archive(csv_path, cases_path, dataset_config, output):
    csv_payload, case_payload = Path(csv_path).read_bytes(), Path(cases_path).read_bytes()
    cases = json.loads(case_payload)
    records = validate_csv(csv_payload, cases)
    sources = verify_sources(records, json.loads(Path(dataset_config).read_text(encoding='utf-8')))
    summary = summarize(records)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'original.csv').write_bytes(csv_payload)
    (output / 'source-cases.json').write_bytes(case_payload)
    write_json(output / 'judgments.json', {'batch_sha256': cases['batch_sha256'], 'records': records})
    write_json(output / 'summary.json', summary)
    text = ['# 마스크 품질 사람 판정 보존', '',
            f"전체 {summary['total']}개 · 확정 {summary['confirmed']}개 · 미확정 {summary['pending']}개.", '',
            '| 사람 판정 | 수량 | 선정 crop MAE |', '|---|---:|---:|']
    for verdict, values in summary['by_verdict'].items():
        mae = values['selected_crop_mae_days']
        text.append(f"| {LABELS[verdict]} | {values['count']} | {mae:.2f}일 |" if mae is not None
                    else f"| {LABELS[verdict]} | 0 | — |")
    text += ['', '오차·기하 신호·대조 사례를 골라 확인한 사후 표본이다. 전체 자료의 결함 비율이나 독립 성능이 아니다.',
             '사진 품질 판정은 흐림·조명 등 관찰을 묶은 값이며 실제 오차 원인을 확정하지 않는다.',
             '판정 유보·미확정·draft는 제외 정답이 아니다. 정상 판정도 단계 정답이나 마스크 픽셀 정확성을 보장하지 않는다.',
             '기존 105개 단계 판정·DAT 정답·마스크·모델·완료된 평가를 변경하지 않았다. 학습 적용·자동 제외는 수행하지 않았다.',
             '동일 출력 폴더로 다시 가져오면 거부한다. 후속 수정은 새 버전으로 보존한다.', '']
    (output / 'README.md').write_text('\n'.join(text), encoding='utf-8')
    write_json(output / 'audit.json', {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
               'batch_sha256': cases['batch_sha256'], 'csv_sha256': hashlib.sha256(csv_payload).hexdigest(),
               'source_cases_sha256': hashlib.sha256(case_payload).hexdigest(),
               'verified_sources': sources, 'summary': summary})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('csv', 'cases', 'dataset-config', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    print(json.dumps(archive(args.csv, args.cases, args.dataset_config, args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

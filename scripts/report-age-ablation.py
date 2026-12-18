"""Private paired development report for explicit-geometry DAT ablations."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lettuce_ai.data import digest


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def csv_file(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = read(args.config)
    source, out = Path(cfg['run_dir']), Path(cfg['report_dir'])
    result, plan = read(source/'metrics.json'), read(source/'plan.json')
    if (result['plan_sha256'] != digest(source/'plan.json') or not read(source/'preservation-check.json')['unchanged']
        or digest(Path(cfg['quality_judgments'])) != plan['protected_inputs']['quality_human']):
        raise ValueError('completed preserved-source development result required')
    out.mkdir(parents=True, exist_ok=False)
    variants = result['variants']
    names = {'baseline': '기존 v002', 'no_size': '크기 3개 제거·채움비 유지', 'rgb_only': '기하 4개 제거·RGB만'}
    brief, photos, crops, dates, cameras, quality_rows = [], [], [], [], [], []
    human = {(r['image_id'], r['annotation_id']): r for r in read(cfg['quality_judgments'])['records']}
    base = variants['baseline']
    for name, metric in variants.items():
        brief.append({'variant': name, 'photo_count': metric['covered_photos'], 'crop_count': metric['polygon_crop_count'],
                      'photo_MAE_days': metric['metrics']['photo_mean']['mae_days'],
                      'equal_date_photo_MAE_days': metric['equal_date_mean_mae_days'],
                      'photo_RMSE_days': metric['metrics']['photo_mean']['rmse_days'],
                      'photo_bias_days': metric['metrics']['photo_mean']['bias_days'],
                      'crop_MAE_days': metric['metrics']['photo_balanced_crop']['mae_days'],
                      'raw_predictions_below_DAT1': metric['raw_predictions_below_DAT1'],
                      'raw_prediction_min': metric['raw_prediction_range'][0],
                      'raw_prediction_max': metric['raw_prediction_range'][1],
                      'change_equal_date_MAE_from_baseline': metric['equal_date_mean_mae_days']-base['equal_date_mean_mae_days']})
        rows = [json.loads(line) for line in (source/(name+'-predictions.jsonl')).read_text(encoding='utf-8').splitlines()]
        if len(rows) != metric['total_photos']:
            raise ValueError('photo journal count mismatch')
        by_day, by_cam = defaultdict(list), defaultdict(list)
        for row in rows:
            mean = float(np.mean([c['predicted'] for c in row['crops']]))
            p = {'variant': name, 'image_id': row['image_id'], 'camera_id': row['camera_id'],
                 'capture_date': row['capture_date'], 'truth_DAT_day1': row['truth'],
                 'prediction_photo_mean': mean, 'absolute_error_days': abs(mean-row['truth'])}
            photos.append(p)
            by_day[row['capture_date']].append(p)
            by_cam[row['camera_id']].append(p)
            for c in row['crops']:
                item = {'variant': name, 'image_id': row['image_id'], 'annotation_id': c['annotation_id'],
                        'truth_DAT_day1': row['truth'], 'prediction_DAT': c['predicted'],
                        'absolute_error_days': abs(c['predicted']-row['truth'])}
                crops.append(item)
                judgment = human.get((row['image_id'], c['annotation_id']))
                if judgment:
                    quality_rows.append({**item, 'review_id': judgment['review_id'], 'selection_role': judgment['selection_role'],
                                         'quality_verdict': judgment['quality_verdict'], 'human_confirmed': judgment['human_confirmed']})
        for day, values in sorted(by_day.items()):
            dates.append({'variant': name, 'capture_date': day, 'truth_DAT_day1': values[0]['truth_DAT_day1'],
                          'photo_count': len(values), 'mean_prediction': float(np.mean([v['prediction_photo_mean'] for v in values])),
                          'photo_MAE_days': metric['per_date'][day]['mae_days'],
                          'photo_bias_days': metric['per_date'][day]['bias_days']})
        for cam, values in sorted(by_cam.items()):
            day_errors = defaultdict(list)
            for value in values:
                day_errors[value['capture_date']].append(value['absolute_error_days'])
            cameras.append({'variant': name, 'camera_id': cam, 'photo_count': len(values), 'date_count': len(day_errors),
                            'photo_MAE_days': float(np.mean([v['absolute_error_days'] for v in values])),
                            'equal_date_MAE_days': float(np.mean([np.mean(v) for v in day_errors.values()]))})
    for filename, rows in [('comparison.csv', brief), ('photo_predictions.csv', photos), ('polygon_predictions.csv', crops),
                           ('daily_errors.csv', dates), ('camera_errors.csv', cameras), ('selected_quality_cases.csv', quality_rows)]:
        csv_file(out/filename, rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'baseline': '#666666', 'no_size': '#167a68', 'rgb_only': '#ac6027'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    labels = ['Baseline', 'Remove 3 size', 'RGB only']
    values = [v['equal_date_photo_MAE_days'] for v in brief]
    bars = axes[0].bar(labels, values, color=[colors[v['variant']] for v in brief])
    axes[0].bar_label(bars, fmt='%.2f', padding=3)
    axes[0].set(ylabel='Equal-date photo MAE (days)', title='Same 2,366 photos / 9,464 crops', ylim=(0, max(values)*1.2))
    for name, label in zip(variants, labels):
        rows = [r for r in dates if r['variant'] == name]
        x = [r['truth_DAT_day1'] for r in rows]
        axes[1].plot(x, [r['photo_MAE_days'] for r in rows], '-o', ms=3, color=colors[name], label=label)
        axes[2].plot(x, [r['mean_prediction'] for r in rows], '-o', ms=3, color=colors[name], label=label)
    axes[1].set(xlabel='True DAT (day 1 origin)', ylabel='Photo MAE (days)', title='Errors across chronological age')
    axes[2].plot([11, 46], [11, 46], '--', color='#bbbbbb', label='Ideal')
    axes[2].set(xlabel='True DAT (day 1 origin)', ylabel='Mean predicted DAT', title='Mean predictions by date')
    for ax in axes:
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    fig.suptitle('Post-test development ablation | same first-season fit | no new independent accuracy claim', fontsize=12)
    fig.savefig(out/'comparison.png', dpi=180)
    fig.savefig(out/'comparison.svg')
    plt.close(fig)
    text = ['# 일차 회귀의 크기 특징 제거 비교', '',
            '이미 완료된 2작기 시험 결과를 본 뒤 설계한 개발 실험입니다. 새 독립 성능이 아닙니다.', '',
            '## 비교 조건', '',
            '1작기 941장·3,764개 crop의 기존 RGB 특징·정답으로만 회귀식을 학습했습니다. 날짜별 균등 가중치·ridge alpha 10을 유지했습니다. CNN·RGB 전처리·밝기·crop 선택은 바꾸지 않았습니다. 2작기 2,366장·9,464개 crop을 같은 배치로 비교했습니다.', '',
            '기존은 RGB 128개+기하 4개입니다. 크기 제거는 상대 면적·bbox 가로/세로의 3개를 제거하고 채움비는 유지합니다. RGB만 사용 조건은 기하 4개 전부 제거합니다. 제거한 입력의 계수는 0이며 정규화는 각 후보의 1작기 학습 특징으로만 계산했습니다.', '',
            '| 조건 | 사진 MAE | 날짜 균등 MAE | 기존 대비 날짜 균등 MAE 변화 |', '|---|---:|---:|---:|']
    for row in brief:
        text.append(f"| {names[row['variant']]} | {row['photo_MAE_days']:.2f}일 | {row['equal_date_photo_MAE_days']:.2f}일 | {row['change_equal_date_MAE_from_baseline']:+.2f}일 |")
    text += ['', '차이가 음수이면 기존보다 오차가 작습니다. 반복 촬영·표본 연관성이 있어 독립 개체 수나 통계적 유의성을 뜻하지 않습니다. 원시 예측은 clipping하거나 정답 범위로 걸러내지 않았습니다. DAT 1 미만 출력 수와 전체 예측 범위도 comparison.csv에 보존했습니다.', '',
             '## 구간별 사진 MAE', '', '| 조건 | 초기 11~14 | 학습 범위 15~42 | 후기 43~46 |', '|---|---:|---:|---:|']
    for name, metric in variants.items():
        ranges = metric['range_breakdown']
        errors = [ranges[k]['photo_mean']['mae_days'] for k in ('below_training_range', 'within_training_range', 'above_training_range')]
        text.append(f'| {names[name]} | {errors[0]:.2f}일 | {errors[1]:.2f}일 | {errors[2]:.2f}일 |')
    text += ['', '![개발 비교 차트](comparison.png)', '', '## 해석과 후속', '',
             '기하 특징 제거는 RGB crop 자체에 남은 모양·배율 단서를 없애지 않습니다. 물리적 크기 보정이나 촬영 거리 불변 모델로 해석하지 않습니다.',
             '검수 48개를 포함해 어떤 crop도 사람 판정이나 오차를 근거로 제외하지 않았습니다. 부분 조각 13·가림/경계 7·사진 품질 26·유보 2개는 원본 annotation 관찰로 보존했습니다. selected_quality_cases.csv는 선택된 사례의 참고 비교이며 전체 대표 성능이 아닙니다.',
             f"기존 학습 회귀식과 학습 예측은 재현됐습니다. 위 표의 대조는 동일한 재추출 특징에 기존 회귀식을 적용한 값입니다. 과거 저장 예측과의 최대 차이는 {result['baseline_max_abs_difference_days']:.8f}일이며 0.001일을 넘는 사진은 {len(result['historical_drift_photos'])}장입니다. 해당 사진은 현재 특징을 재추출해 정확한 반복 일치를 확인했습니다. 차이 원인은 확정하지 않았습니다.",
             f"과거 고정 시험의 사진 MAE {result['historical_photo_MAE_days']:.8f}일·날짜 균등 MAE {result['historical_equal_date_MAE_days']:.8f}일은 원래 기록으로 유지했습니다. 재현 차이로 중지된 최초 실행은 별도로 보존했고 허용 오차를 늘려 통과시키지 않았습니다. 새 계획에 현재 특징을 공유하는 비교 방식을 명시했습니다.",
             '기존 모델·원본·정답·단계 105개·품질 48개·고정 평가 기록의 해시는 동일했습니다.',
             '기본 시연 앱에는 후보를 자동 적용하지 않았습니다. 이 비교만으로 최종 모델을 확정하지 않습니다. 다음 실험은 같은 특징 구성을 유지하고 밝기 증강만 추가해 비교한 뒤, CNN 일부 미세조정을 별도로 진행하는 것입니다. 새 독립 작기/자료 확보 전까지 후속 점수는 개발 진단입니다.', '',
             '모든 산출물과 가중치는 로컬 전용이며 GitHub·외부 서비스에 업로드하지 않았습니다.', '']
    if all(row['change_equal_date_MAE_from_baseline'] >= 0 for row in brief if row['variant'] != 'baseline'):
        position = text.index('## 해석과 후속') + 2
        text[position:position] = ['두 후보 모두 전체 날짜 균등 MAE가 줄지 않아 기존 모델을 유지합니다. 크기 3개 제거는 후기 오차를 줄였지만 초기 오차를 키웠습니다. 기하 특징을 단순히 제거하는 방법으로는 이번 전체 오차가 개선되지 않았습니다.', '']
    (out/'README.md').write_text('\n'.join(text), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'scope': result['scope'], 'comparison': brief}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

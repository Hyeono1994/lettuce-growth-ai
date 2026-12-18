"""Local report of crop-count aggregation and photo-feature training experiments."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from lettuce_ai.data import digest, write_json
from lettuce_ai.photo_consensus import LABELS, METHODS, csv_file, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = read(args.config)
    source, group, out = Path(cfg['run_dir']), Path(cfg['group_run_dir']), Path(cfg['report_dir'])
    result, grouped = read(source/'metrics.json'), read(group/'metrics.json')
    if not read(source/'preservation-check.json')['unchanged'] or not read(group/'preservation-check.json')['unchanged']:
        raise ValueError('completed preserved-source experiments required')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('photo_scores.csv', 'daily_errors.csv', 'range_errors.csv', 'camera_errors.csv', 'shared_error_signs.csv'):
        shutil.copyfile(source/name, out/name)
    for name in ('existing_crop_fit_mean-photo-scores.csv', 'photo_mean_feature_fit-photo-scores.csv', 'daily-errors.csv'):
        shutil.copyfile(group/name, out/('group-training-'+name))
    csv_file(out/'aggregation-summary.csv', [{'method': name, **result['metrics'][name]} for name in METHODS])
    csv_file(out/'group-training-summary.csv', [{'method': name, **metric} for name, metric in grouped['metrics'].items()])
    csv_file(out/'group-training-ranges.csv', grouped['range_metrics'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout='constrained')
    primary = METHODS[:4]
    bars = axes[0].bar(['1 crop\nall choices', '2 mean\nall pairs', '4 mean', '4 median'],
                       [result['metrics'][m]['equal_date_MAE_days'] for m in primary],
                       color=['#b5c3ca', '#6593a0', '#176b68', '#9b764c'])
    axes[0].bar_label(bars, fmt='%.2f', padding=3)
    axes[0].set(ylabel='Equal-date MAE (days)', title='Aggregation of stored predictions', ylim=(0, 10))
    ranges = ['DAT11_14', 'DAT15_42', 'DAT43_46']
    x = np.arange(3)
    for i, (method, label, color) in enumerate([('existing_crop_fit_mean', 'Existing crop fit', '#176b68'),
                                              ('photo_mean_feature_fit', 'Photo-feature fit', '#b27642')]):
        values = [next(r['photo_MAE_days'] for r in grouped['range_metrics'] if r['method'] == method and r['range'] == key) for key in ranges]
        bars = axes[1].bar(x+(i-.5)*.34, values, width=.34, color=color, label=label)
        axes[1].bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
    axes[1].set(xticks=x, xticklabels=['DAT 11–14', 'DAT 15–42', 'DAT 43–46'], ylabel='Photo MAE (days)',
                title='Training on pooled features', ylim=(0, 18))
    axes[1].legend(fontsize=8)
    sign = {r['range']: r for r in result['shared_errors']}
    bottom = np.zeros(3)
    for key, label, color in [('all_under', 'All 4 underestimate', '#597ba1'),
                              ('all_over', 'All 4 overestimate', '#c28253'),
                              ('mixed_or_contains_exact', 'Mixed / contains exact', '#b8c5b8')]:
        heights = np.array([100*sign[k][key]/sign[k]['photo_count'] for k in ranges])
        axes[2].bar(x, heights, bottom=bottom, color=color, label=label)
        bottom += heights
    axes[2].set(xticks=x, xticklabels=['DAT 11–14', 'DAT 15–42', 'DAT 43–46'], ylabel='Photos (%)',
                ylim=(0, 122), title='Shared error direction survives averaging')
    axes[2].legend(fontsize=8, loc='upper center')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('Within-photo development experiments | same 2,366 photos | no individual-stage reassignment', fontsize=12)
    fig.savefig(out/'comparison.png', dpi=180)
    fig.savefig(out/'comparison.svg')
    plt.close(fig)
    text = ['# 여러 개체를 함께 사용하는 일차 추정 비교', '',
            '2작기 평가 결과를 본 뒤 수행한 개발 실험입니다. 새 독립 시험 성능이 아닙니다. 모든 조건에서 같은 2,366장·25개 날짜·사진당 4개 YOLO crop을 유지했습니다. crop이 서로 다른 완전한 개체인지는 보장하지 않습니다.', '',
            '## 1. 개체 수와 집계 방식', '', '| 조건 | 사진 MAE | 날짜 균등 MAE |', '|---|---:|---:|']
    for name in primary:
        m = result['metrics'][name]
        text.append(f"| {LABELS[name]} | {m['photo_MAE_days']:.2f}일 | {m['equal_date_MAE_days']:.2f}일 |")
    text += ['', '1개는 4가지 선택, 2개는 6가지 조합의 오차를 사진 안에서 균등 평균했습니다. 예측부터 평균한 뒤 오차를 재면 1개/2개도 4개 평균과 같아지는 오류가 생기므로 각 조합의 손실을 먼저 계산했습니다. 2개 중앙값은 평균과 같아 별도 방법으로 세지 않았습니다. 고정 hash 순서의 첫 1개/2개는 보조 결과로 CSV에 보존했습니다.',
             '고정된 네 예측의 모든 부분 조합을 비교하면 절댓값과 평균의 수학적 성질로 평균 집계의 기대 MAE가 감소할 수 있습니다. 이 결과는 새 정보 학습이나 8개/16개 성능의 증명이 아닙니다. 감소 폭과 남은 공통 편향을 확인하는 진단입니다.',
             '현재 데이터에서 4개 중앙값은 평균보다 오차가 커 기존 평균 방식을 유지합니다.', '', '## 2. 여러 개체 특징을 묶어 학습', '',
             '기존은 개체별 특징으로 회귀식을 학습한 뒤 출력 4개를 평균합니다. 새 후보는 사진 안 4개 특징을 먼저 평균하고 사진 단위로 회귀식을 학습합니다. 1작기 941장·날짜 균등 가중치·alpha 10·RGB 128개+기하 4개·동일 CNN을 유지했습니다. 표준화도 사진별 평균 특징의 학습 자료에서만 계산했습니다.',
             '같은 선형 회귀식이라면 특징을 먼저 평균하는 것과 예측을 평균하는 것은 같습니다. 이번 후보는 특징 평균 순서만 바꾼 것이 아니라, 사진 단위의 손실과 정규화로 회귀식을 다시 학습한 모델입니다. 비선형 개체 상호작용·attention·전체 사진 문맥을 학습한 모델은 아닙니다.', '',
             '| 학습 방식 | 사진 MAE | 날짜 균등 MAE | 사진 RMSE | 사진 bias |', '|---|---:|---:|---:|---:|']
    labels = {'existing_crop_fit_mean': '기존 개체별 학습 후 평균', 'photo_mean_feature_fit': '사진 평균 특징으로 학습'}
    for name, m in grouped['metrics'].items():
        text.append(f"| {labels[name]} | {m['photo_MAE_days']:.2f}일 | {m['equal_date_MAE_days']:.2f}일 | {m['photo_RMSE_days']:.2f}일 | {m['photo_bias_days']:+.2f}일 |")
    text += ['', '| 학습 방식 | 초기 11~14 | 15~42 | 후기 43~46 |', '|---|---:|---:|---:|']
    for name in labels:
        values = [next(r['photo_MAE_days'] for r in grouped['range_metrics'] if r['method'] == name and r['range'] == key) for key in ranges]
        text.append(f'| {labels[name]} | {values[0]:.2f}일 | {values[1]:.2f}일 | {values[2]:.2f}일 |')
    text += ['', '사진 단위 학습은 초기 오차를 줄였지만 15~42일차 오차와 전체 RMSE를 키웠고 후기 오차는 거의 같았습니다. 전체 날짜 균등 MAE 개선은 약 0.09일로, 바로 전면 교체할 근거로 삼지 않습니다. 기본 시연 모델은 유지하고 후보를 별도로 보존했습니다.',
             '집계 비교는 과거 저장 예측 그대로이며, 사진 단위 학습 비교는 v003b에서 보존한 동일 재추출 특징의 대조입니다. 과거와 현재 특징의 수치 차이는 v003b 보고서에 분리 기록했고 두 비교의 대조를 섞어 정밀 수치 개선을 주장하지 않았습니다.', '',
             '## 3. 여러 개체를 봐도 해결되지 않은 오류', '']
    for key, label, direction in [('DAT11_14', '초기 11~14일차', 'all_over'), ('DAT43_46', '후기 43~46일차', 'all_under')]:
        r = sign[key]
        text.append(f"- {label}: {r['photo_count']}장 중 {r[direction]}장({100*r[direction]/r['photo_count']:.1f}%)에서 4개 모두 {'과대' if direction == 'all_over' else '과소'}추정했습니다.")
    text += ['', '이처럼 모든 예측이 같은 방향으로 치우치면 평균으로 상쇄되지 않습니다. 음영·조각·촬영 조건·특징 학습의 한계 중 무엇이 원인인지는 이 집계 실험만으로 확정할 수 없습니다.', '',
             '![비교 차트](comparison.png)', '', '## 보존·적용 범위', '',
             '이번에는 동일 사진의 네 crop만 사용했습니다. 8개/16개 확장과 여러 사진 묶음, 비선형 특징 결합, 전체 사진 문맥은 아직 평가하지 않았습니다. bed 번호를 실제 트레이 ID로 간주하지 않았고 VG/HI/HE 라벨을 그룹 단계로 덮어쓰지 않았습니다. 실제 DAT 계산값과 영상 기반 추정값도 구분합니다.',
             '신규 후보는 PhotoAgePredictor 전용이며 사진 그룹 출력입니다. 기존 개체용 추론기로 불러오는 것은 거부합니다. 학습·비교된 네 crop 이외의 그룹 크기도 거부하며 별도 검증 없이 배포 범위를 넓히지 않습니다.',
             '원본·과거 모델·DAT·사람 단계 105건·품질 48건·완료된 평가 기록을 유지했습니다. 원격 업로드는 수행하지 않았습니다. 사진 수를 독립 식물 수로 표시하거나 단계 분류·자동 검출 정확도로 해석하지 않습니다.', '']
    (out/'README.md').write_text('\n'.join(text), encoding='utf-8')
    write_json(out/'summary.json', {'aggregation': result, 'photo_feature_training': grouped})
    write_json(group/'report-integrity.json', {'files': {p.name: digest(p) for p in out.iterdir() if p.is_file()}, 'published': False})
    print('Saved local consensus report and charts.')


if __name__ == '__main__':
    main()

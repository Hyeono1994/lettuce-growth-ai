"""Export a local report of fixed layer4/illumination DAT development experiments."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from lettuce_ai.data import digest, write_json
from lettuce_ai.photo_consensus import csv_file, read, summarize


def interpretation(result):
    metrics = result['metrics']
    def age_error(name, span):
        return next(r['photo_MAE_days'] for r in result['range_metrics'] if r['method'] == name and r['range'] == span)
    a, b = metrics['frozen_parent'], metrics['layer4_illumination']
    return (f"이번 고정 조건에서 조명 증강 후보의 날짜 균등 MAE는 {a['equal_date_MAE_days']:.2f}→{b['equal_date_MAE_days']:.2f}일, "
            f"사진 RMSE는 {a['photo_RMSE_days']:.2f}→{b['photo_RMSE_days']:.2f}일입니다. "
            f"후기 MAE는 {age_error('frozen_parent', 'DAT43_46'):.2f}→{age_error('layer4_illumination', 'DAT43_46'):.2f}일로 줄었지만 "
            f"초기는 {age_error('frozen_parent', 'DAT11_14'):.2f}→{age_error('layer4_illumination', 'DAT11_14'):.2f}일로 커졌습니다. "
            "미세조정만의 추가 효과는 작았고, 개선과 악화 구간이 함께 있어 기존 앱을 전면 교체하지 않습니다. 후보와 결과를 별도로 보존합니다.")


def probe_section(source):
    path = source/'illumination-probe-v001/summary.json'
    if not path.exists():
        return []
    probe = read(path)['methods']
    lines = ['## 선정 사례의 밝기 민감도', '',
             '기존 오차·기하 신호·대조 48개 사진을 그대로 재사용하고 사진당 네 crop으로 묶었습니다. 가중치·마스크·geometry를 고정한 채 밝기만 0.75/1/1.25배로 바꿨습니다. 전체 대표 성능이나 예측 신뢰구간이 아닙니다.', '',
             '| 조건 | 예측 변화 폭 중앙값 | 최대 |', '|---|---:|---:|']
    labels = {'frozen_parent': '부모 대조', 'head_only': '회귀부 대조', 'layer4': '미세조정', 'layer4_illumination': '미세조정+조명 증강'}
    for name, r in probe.items():
        lines.append(f"| {labels[name]} | {r['median_span_days']:.2f}일 | {r['max_span_days']:.2f}일 |")
    lines += ['', '선정 사례에서 증강 후보의 밝기 민감도는 줄었지만 초기 오차 악화가 함께 남았습니다. 밝기·대비·국소 음영을 함께 증강했으므로 각 요소의 기여나 실제 촬영 오류의 원인을 따로 확정하지 않습니다. 여기서의 사진 그룹 결과를 과거 단일 crop 밝기 진단과 직접 비교하지 않습니다.',
              '진단은 사진당 네 crop의 동일 batch로 수행했습니다. 원 밝기와 본 비교의 큰 batch 출력 사이 최대 약 0.019일 차이도 별도로 기록했으며 과거 평가 수치를 덮어쓰지 않았습니다.', '']
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = read(args.config)
    source, out = Path(cfg['run_dir']), Path(cfg['report_dir'])
    result, plan = read(source/'metrics.json'), read(source/'plan.json')
    if not read(source/'preservation-check.json')['unchanged']:
        raise ValueError('completed preserved-source experiment required')
    out.mkdir(parents=True, exist_ok=False)
    labels = {'frozen_parent': '고정 CNN·사진 단위 회귀 대조', 'head_only': '회귀부만 추가 학습',
              'layer4': 'CNN 마지막 블록+회귀부', 'layer4_illumination': '같은 미세조정+조명 증강'}
    names = list(result['metrics'])
    rows = [{'method': name, **result['metrics'][name]} for name in names]
    csv_file(out/'comparison.csv', rows)
    csv_file(out/'range-comparison.csv', result['range_metrics'])
    camera_rows = []
    for name in names:
        shutil.copyfile(source/(name+'-photo-scores.csv'), out/(name+'-photo-scores.csv'))
        with (source/(name+'-photo-scores.csv')).open(encoding='utf-8-sig', newline='') as file:
            photo_rows = list(csv.DictReader(file))
        for row in photo_rows:
            for key in ('mae_days', 'mse_days2', 'bias_days'):
                row[key] = float(row[key])
        cameras = sorted({r['camera_id'] for r in photo_rows})
        common = set.intersection(*({r['capture_date'] for r in photo_rows if r['camera_id'] == cam} for cam in cameras))
        for scope in ('all_available_dates', 'common_dates_only'):
            for cam in cameras:
                subset = [r for r in photo_rows if r['camera_id'] == cam and (scope == 'all_available_dates' or r['capture_date'] in common)]
                camera_rows.append({'method': name, 'camera_id': cam, 'scope': scope, **summarize(subset)})
    csv_file(out/'camera-comparison.csv', camera_rows)
    shutil.copyfile(source/'daily-errors.csv', out/'daily-errors.csv')
    shutil.copyfile(source/'augmentation-preview.jpg', out/'augmentation-preview.jpg')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'frozen_parent': '#68747a', 'head_only': '#b48d55', 'layer4': '#267a70', 'layer4_illumination': '#4e6cb0'}
    short = ['Frozen parent', 'Head only', 'Layer4 + head', '+ illumination']
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), layout='constrained')
    values = [result['metrics'][name]['equal_date_MAE_days'] for name in names]
    bars = axes[0].bar(np.arange(4), values, color=[colors[name] for name in names])
    axes[0].bar_label(bars, fmt='%.2f', padding=3)
    axes[0].set(xticks=np.arange(4), xticklabels=['Frozen\nparent', 'Head\nonly', 'Layer4\n+ head', '+ illumination'],
                ylabel='Equal-date photo MAE (days)', ylim=(0, max(values)*1.2), title='Same 2,366 development photos')
    ranges = ['DAT11_14', 'DAT15_42', 'DAT43_46']
    x = np.arange(3)
    for i, name in enumerate(names):
        errors = [next(r['photo_MAE_days'] for r in result['range_metrics'] if r['method'] == name and r['range'] == key) for key in ranges]
        axes[1].bar(x+(i-1.5)*.19, errors, width=.19, color=colors[name], label=short[i])
    axes[1].set(xticks=x, xticklabels=['DAT 11–14', 'DAT 15–42', 'DAT 43–46'], ylabel='Photo MAE (days)', title='Check all age ranges')
    axes[1].legend(fontsize=8)
    for name in names[1:]:
        history = read(source/name/'history.json')
        axes[2].plot([r['epoch'] for r in history], [r['train_weighted_MSE_during_updates'] for r in history],
                     '-o', ms=3, color=colors[name], label=short[names.index(name)])
    axes[2].set(xlabel='Fixed epoch', ylabel='Date-weighted training MSE (days²)', title='Training fit only; no test selection')
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    fig.suptitle('Frozen trunk / four crops / first-season training | post-test development comparison', fontsize=12)
    fig.savefig(out/'comparison.png', dpi=180)
    fig.savefig(out/'comparison.svg')
    plt.close(fig)
    text = ['# 사진 그룹 일차 모델의 CNN·조명 증강 실험', '',
            '이 결과는 이미 사용한 2작기의 사후 개발 비교이며 새 독립 시험 성능이 아닙니다. 기존 앱·원본·모델·정답·사람 판정은 보존했습니다.', '',
            '## 고정한 조건', '',
            '1작기 941장·사진당 기존 네 crop으로만 학습했습니다. 날짜별 총 가중치를 균등하게 유지하고 같은 원본 사진·annotation ID·초기 모델·seed 44·12 epochs·batch 8사진을 사용했습니다. 모든 후보의 마지막 epoch를 고정한 뒤 2작기 2,366장·9,464개 crop을 비교했습니다. 2작기 결과로 checkpoint를 고르지 않았습니다.',
            '고정 CNN 앞부분(conv1~layer3)의 float32 출력을 cache로 저장했습니다. BatchNorm running 통계는 모든 블록에서 고정했습니다. 기존 사진 단위 회귀의 투영·학습 정규화와 초기 계수/절편을 유지했습니다. 날짜 가중 사진 DAT 제곱오차와 기존 alpha 10에 대응하는 회귀 계수 L2 항을 사용했습니다. 학습률은 회귀부 1e-4·layer4 1e-6이고 gradient norm은 5로 제한했습니다.',
            '회귀부만 학습하는 조건은 같은 최적화 과정의 대조입니다. layer4와 조명 증강 조건은 같은 부모 모델에서 각각 시작했으며 앞 후보의 최종 모델에서 이어 학습하지 않았습니다.', '',
            '## 전체 결과', '', '| 조건 | 사진 MAE | 날짜 균등 MAE | 사진 RMSE | bias |', '|---|---:|---:|---:|---:|']
    for name in names:
        m = result['metrics'][name]
        text.append(f"| {labels[name]} | {m['photo_MAE_days']:.2f}일 | {m['equal_date_MAE_days']:.2f}일 | {m['photo_RMSE_days']:.2f}일 | {m['photo_bias_days']:+.2f}일 |")
    text += ['', '대조는 이번 동일 frozen-trunk cache로 계산한 부모 모델입니다. 과거 7.18일 기록을 덮어쓰지 않았습니다. GPU 계산 방식·분할 실행의 수치 차이가 있을 수 있어 모든 후보를 같은 cache·batch 조건으로 비교했습니다. 원시 예측을 정답 범위로 clipping하거나 불리한 사진을 제거하지 않았습니다. DAT 1 미만 출력 수·예측 범위는 comparison.csv에 포함했습니다.', '',
             '| 조건 | 초기 11~14 | 15~42 | 후기 43~46 |', '|---|---:|---:|---:|']
    for name in names:
        errors = [next(r['photo_MAE_days'] for r in result['range_metrics'] if r['method'] == name and r['range'] == key) for key in ranges]
        text.append(f'| {labels[name]} | {errors[0]:.2f}일 | {errors[1]:.2f}일 | {errors[2]:.2f}일 |')
    text += ['', '카메라별 전체 구성 및 세 카메라의 공통 촬영일만 맞춘 결과는 camera-comparison.csv에 분리했습니다. cam2는 초기 일차에 집중되어 있어 카메라 사이 전체 평균의 순위로 원인을 단정하지 않습니다.', '',
             '![실험 비교](comparison.png)', '', '학습 곡선은 각 조건이 실제로 본 입력 뷰가 달라 서로의 검증 성능으로 비교하지 않습니다.', '', '## 조명 증강', '',
             '사진마다 원본·전체 밝기/대비·전체 변화+부드러운 타원형 국소 음영의 세 고정 뷰를 준비했습니다. 밝기는 0.75~1.25, 대비는 0.85~1.15이며 국소 음영의 중심 밝기 감소는 25~50%입니다. 같은 사진은 3 epoch마다 세 뷰를 한 번씩 사용해 12 epoch 동안 각 뷰를 네 번 봅니다. 평가에는 원본 뷰만 사용합니다.',
             '증강 후 마스크 밖을 같은 중립색으로 복원했고 geometry·정답·마스크는 유지했습니다. 이는 두 개의 고정 합성 조명 뷰이며 실제 모든 음영·가림을 재현하는 모델은 아닙니다. 보이지 않는 결구 구조를 복원했다고 해석하지 않습니다.', '',
             '![증강 입력 확인](augmentation-preview.jpg)', '', '## 적용 범위', '',
             '각 후보는 네 crop의 사진 그룹 DAT 추정 모델입니다. 개체별 생육단계·개체별 일차·자동 검출 성능으로 표시하지 않습니다. 기본 시연 앱에 자동 적용하지 않았습니다. 8/16개·여러 사진·전체 사진 문맥은 이번 실험에 포함하지 않았습니다.',
             '고정한 한 seed·한 학습 일정의 결과입니다. 개선 또는 악화를 해당 방법 전체의 보편적 결론으로 확대하지 않습니다. 후보·optimizer checkpoint·cache·계획·보존 감사 기록은 로컬에 저장했으며 신규 외부 사전학습 가중치·라이선스·원격 업로드를 추가하지 않았습니다.', '']
    index = text.index('## 고정한 조건')
    text[index:index] = [interpretation(result), '']
    index = text.index('## 적용 범위')
    text[index:index] = probe_section(source)
    if (source/'illumination-probe-v001/summary.json').exists():
        for name in ('predictions.csv', 'photo-spans.csv'):
            shutil.copyfile(source/'illumination-probe-v001'/name, out/('brightness-probe-'+name))
    (out/'README.md').write_text('\n'.join(text), encoding='utf-8')
    probe_path = source/'illumination-probe-v001/summary.json'
    write_json(out/'summary.json', {'plan_sha256': digest(source/'plan.json'), 'result': result,
                                    'selected_brightness_probe': read(probe_path) if probe_path.exists() else None})
    write_json(source/'report-integrity.json', {'files': {p.name: digest(p) for p in out.iterdir() if p.is_file()}, 'published': False})
    print(json.dumps(result['metrics'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

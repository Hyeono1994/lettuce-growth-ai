"""Export local CSV, a Korean report, and Matplotlib charts for the locked DAT test."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def csv_file(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir',required=True)
    parser.add_argument('--out-dir',required=True)
    args = parser.parse_args()
    source,out = Path(args.evaluation_dir),Path(args.out_dir)
    if out.exists():raise ValueError('preserve existing report; use a new output folder')
    m = json.loads((source/'metrics.json').read_text(encoding='utf-8'))
    records = [json.loads(line) for line in (source/'photos.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(records)!=m['total_photos'] or not m['metrics']:
        raise ValueError('completed evaluation with matching photo journal required')
    out.mkdir(parents=True)
    photos,by_date = [],defaultdict(list)
    for r in records:
        values = [c['predicted'] for c in r['crops']]
        p = float(np.mean(values)) if values else None
        photos.append({'image_id':r['image_id'],'capture_date':r['capture_date'],'truth_DAT_day1':r['truth'],
                       'prediction_photo_mean':p,'error_days':p-r['truth'] if p is not None else None,
                       'absolute_error_days':abs(p-r['truth']) if p is not None else None,
                       'polygon_crop_count':len(values),'status':r['status']})
        by_date[r['capture_date']].append(photos[-1])
    csv_file(out/'photo_predictions.csv',photos,list(photos[0]))
    polygons = [{'image_id':r['image_id'],'capture_date':r['capture_date'],'annotation_id':c['annotation_id'],
                 'truth_DAT_day1':r['truth'],'prediction_DAT':c['predicted'],
                 'error_days':c['predicted']-r['truth']} for r in records for c in r['crops']]
    if polygons:csv_file(out/'polygon_predictions.csv',polygons,list(polygons[0]))
    days = []
    for date,rows in sorted(by_date.items()):
        metric = m['per_date'].get(date,{})
        predicted = [r['prediction_photo_mean'] for r in rows if r['prediction_photo_mean'] is not None]
        days.append({'capture_date':date,'truth_DAT_day1':rows[0]['truth_DAT_day1'],'photos_total':len(rows),
                     'photos_covered':len(predicted),'prediction_mean':float(np.mean(predicted)) if predicted else None,
                     'mae_days':metric.get('mae_days'),'rmse_days':metric.get('rmse_days'),'bias_days':metric.get('bias_days')})
    csv_file(out/'daily_errors.csv',days,list(days[0]))
    ranges = []
    names = {'below_training_range':'학습보다 이른 일차','within_training_range':'학습 일차 범위 안','above_training_range':'학습보다 늦은 일차'}
    for name,value in m['range_breakdown'].items():
        if value:ranges.append({'range':name,**value['photo_mean'],'photo_balanced_crop_mae_days':value['photo_balanced_crop']['mae_days']})
    if ranges:csv_file(out/'range_errors.csv',ranges,list(ranges[0]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig,axes = plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    covered = [r for r in photos if r['prediction_photo_mean'] is not None]
    truth = np.array([r['truth_DAT_day1'] for r in covered])
    pred = np.array([r['prediction_photo_mean'] for r in covered])
    low,high = m['training_target_range']
    for mask,color,label in [(truth<low,'#ca7823','Earlier than training'),((truth>=low)&(truth<=high),'#256f99','Within training range'),(truth>high,'#a8445a','Later than training')]:
        axes[0].scatter(truth[mask],pred[mask],s=10,alpha=.25,color=color,label=label,rasterized=True)
    limits = [min(float(truth.min()),float(pred.min()))-1,max(float(truth.max()),float(pred.max()))+1]
    axes[0].plot(limits,limits,'--',color='#555555',linewidth=1,label='Perfect prediction')
    axes[0].set(xlim=limits,ylim=limits,xlabel='True DAT (transplant day = 1)',ylabel='Predicted DAT (photo mean)',title='Held-out second season')
    axes[0].legend(fontsize=8,loc='best')
    valid_days = [r for r in days if r['mae_days'] is not None]
    x = [r['truth_DAT_day1'] for r in valid_days]
    axes[1].plot(x,[r['mae_days'] for r in valid_days],'-o',ms=3,color='#256f99',label='Image model')
    for (name,b),color in zip(m['baselines'].items(),['#777777','#ba762e']):
        axes[1].plot(x,[abs(d-b['constant_days']) for d in x],'--',lw=1.2,color=color,label=f"Constant {b['constant_days']:g} days")
    axes[1].set(xlabel='True DAT',ylabel='Mean absolute error (days)',title='Error by capture date')
    axes[1].legend(fontsize=8)
    bias = [r['bias_days'] for r in valid_days]
    axes[2].bar(x,bias,color=['#a8445a' if y>=0 else '#256f99' for y in bias],width=.7)
    axes[2].axhline(0,color='#555555',lw=1)
    axes[2].set(xlabel='True DAT',ylabel='Mean prediction minus truth (days)',title='Daily bias: positive = older')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18)
    fig.suptitle('Frozen v002 | annotated polygon crops | repeated photos are not independent plants',fontsize=12)
    fig.savefig(out/'results.png',dpi=200)
    fig.savefig(out/'results.svg')
    plt.close(fig)
    photo = m['metrics']['photo_mean'];crop = m['metrics']['photo_balanced_crop']
    best = min(b['equal_date_mean_mae_days'] for b in m['baselines'].values())
    verdict = ('모델의 날짜 균등 MAE가 두 상수 기준 모델보다 낮았습니다. 한 작기·주석 crop 조건의 결과이며 기업 전달 성능 확정은 아닙니다.'
               if m['equal_date_mean_mae_days']<best else
               '모델은 날짜 균등 MAE가 가장 작은 상수 기준 모델을 넘지 못했습니다. 현재 이미지 특징의 작기 간 일반화가 충분히 확인되지 않았습니다.')
    text = f'''# v002 · 2작기 생육일차 고정 평가

**{verdict}**

## 평가 범위

- 1작기로 학습한 모델의 가중치·표본 선택·기준 모델을 고정하고 2작기를 평가했습니다. 평가 중 모델을 학습하거나 조정하지 않았습니다.
- 전체 {m['total_photos']:,}장 중 {m['covered_photos']:,}장, {m['date_count']}개 촬영일, 주석 polygon crop {m['polygon_crop_count']:,}개를 사용했습니다. 사용 불가 사진 {m['unavailable_photos']}장은 coverage에 따로 기록합니다.
- 정식 당일 1일차(DAT)입니다. 날짜·파일명·폴더 단계는 예측 입력에 넣지 않았습니다.
- **주석 마스크 입력 일차 회귀 결과**입니다. 자동 검출 통합 성능·mask AP·VG/HI/HE 분류 결과가 아닙니다. YOLO 조각과 반복 촬영이 있어 crop 수를 독립 개체 수로 해석하지 않습니다.

## 결과

| 지표 | 오차(일) |
|---|---:|
| 날짜마다 같은 비중으로 평균한 MAE | {m['equal_date_mean_mae_days']:.2f} |
| 사진별 crop 평균 예측의 MAE | {photo['mae_days']:.2f} |
| 사진별 crop 평균 예측의 RMSE | {photo['rmse_days']:.2f} |
| 사진별 평균 bias | {photo['bias_days']:+.2f} |
| 개별 polygon crop MAE · 사진 균등 가중 | {crop['mae_days']:.2f} |

MAE는 평균 절대오차이며 정확도(%)나 모든 사진의 오차 보장 범위가 아닙니다. bias 양수는 실제보다 오래 자랐다고, 음수는 더 어리다고 추정한 것입니다. 날짜 균등 지표는 특정 날짜에 사진이 많은 영향을 줄인 평균이며 독립 개체 신뢰구간은 아닙니다.

| 고정 기준 모델 | 사진 MAE(일) | 날짜 균등 MAE(일) |
|---|---:|---:|
'''
    for name,b in m['baselines'].items():text+=f"| 항상 {b['constant_days']:g}일차로 답함 | {b['mae_days']:.2f} | {b['equal_date_mean_mae_days']:.2f} |\n"
    text+='\n## 학습 일차 범위별 결과\n\n| 구간 | 평가 사진 | 사진 평균 MAE(일) | bias(일) |\n|---|---:|---:|---:|\n'
    for name,value in m['range_breakdown'].items():
        if value:
            v=value['photo_mean'];text+=f"| {names[name]} | {v['count']:,} | {v['mae_days']:.2f} | {v['bias_days']:+.2f} |\n"
    text+=f'''
학습 정답 범위는 {low}~{high}일차입니다. 범위 안과 밖을 사전 계획대로 나눴습니다. 평가에서는 원래 회귀 출력을 자르거나 큰 오차를 빼지 않았습니다. 개별 crop의 DAT 1 미만 출력은 {m['raw_predictions_below_DAT1']}개이며, 앱은 이런 출력을 유보할 수 있어 앱 출력률과 이 표의 평가 표본이 다를 수 있습니다.

![고정 평가 차트](results.png)

## 해석과 후속 작업

동일 날짜에 같은 트레이·개체가 반복 촬영됐을 수 있어 사진 수를 독립 개체 수로 간주하지 않습니다. 한 번의 작기 간 평가로 다른 시설·품종·재배 조건의 성능을 확정하지 않습니다. 오류 원인은 색상·크기·촬영 조건·생장 차이 등을 추가 진단해야 하며, 현재 수치만으로 어느 하나가 원인이라고 확정하지 않습니다.

2작기는 이제 평가에 사용한 자료입니다. 이 결과를 보고 모델·표본·입력을 바꾼다면 후속 2작기 결과는 개발용이며 새로운 독립 시험 자료가 필요합니다. 이번 평가에서는 가중치·정답·원본을 바꾸지 않았습니다.

- [사진별 예측 CSV](photo_predictions.csv)
- [polygon crop별 예측 CSV](polygon_predictions.csv)
- [촬영일별 오차 CSV](daily_errors.csv)
- [학습 범위별 오차 CSV](range_errors.csv)
- [차트 PNG](results.png) · [차트 SVG](results.svg)

가중치 SHA-256: `{m['weights_sha256']}`
고정 평가 계획 SHA-256: `{m['test_plan_sha256']}`
'''
    (out/'README.md').write_text(text,encoding='utf-8')
    print(json.dumps({'photo_csv_rows':len(photos),'daily_csv_rows':len(days),'report':str(out/'README.md')},ensure_ascii=False))


if __name__=='__main__':main()

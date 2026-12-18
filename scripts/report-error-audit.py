"""Summarize local post-test error diagnostics without changing model/data."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    cfg=json.loads(Path(p.parse_args().config).read_text(encoding='utf-8'))
    source,out=Path(cfg['audit_dir']),Path(cfg['report_dir'])
    s=json.loads((source/'audit.json').read_text(encoding='utf-8'))
    light=json.loads((source/'lighting-probe.json').read_text(encoding='utf-8'))
    if (out/'README.md').exists():raise ValueError('preserve existing report')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    cameras=s['camera_diagnostics'];names=[r['camera_id'] for r in cameras['all_photos']]
    x=np.arange(len(names))
    axes[0].bar(x-.18,[r['equal_DAT_mae_days'] for r in cameras['all_photos']],width=.36,label='All available DAT')
    axes[0].bar(x+.18,[r['equal_DAT_mae_days'] for r in cameras['common_DAT_comparison']],width=.36,label='Common DAT only')
    axes[0].set(xticks=x,xticklabels=names,ylabel='Equal-DAT photo MAE (days)',title='Camera coverage changes rankings')
    axes[0].legend(fontsize=8)
    matched=s['matched_DAT_camera_geometry']
    for cam,color in [('cam0','#256f99'),('cam1','#b86b32')]:
        rows=[r for r in matched if r['camera_id']==cam]
        axes[1].plot([r['DAT_day1'] for r in rows],[100*r['first_median_mask_fraction'] for r in rows],'-o',ms=3,color=color,label=f'1st {cam}')
        axes[1].plot([r['DAT_day1'] for r in rows],[100*r['second_median_mask_fraction'] for r in rows],'--o',ms=3,color=color,label=f'2nd {cam}')
    axes[1].set(xlabel='Same true DAT',ylabel='Median mask / image area (%)',title='Matched DAT-camera geometry')
    axes[1].legend(fontsize=8)
    spans=[r['prediction_span_days'] for r in light['records']]
    axes[2].hist(spans,bins=10,color='#4c8065',edgecolor='white')
    axes[2].axvline(np.median(spans),ls='--',color='#9c3745',label=f'Median {np.median(spans):.2f} days')
    axes[2].set(xlabel='Prediction span at brightness x0.75 / x1 / x1.25',ylabel='Selected cases',title='Brightness sensitivity (48 selected crops)')
    axes[2].legend(fontsize=8)
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    fig.suptitle('Exploratory diagnosis | frozen weights | no automatic mask rejection or accuracy correction',fontsize=12)
    fig.savefig(out/'diagnostics.png',dpi=200);fig.savefig(out/'diagnostics.svg');plt.close(fig)
    text='''# v002 일차 오차·마스크 품질 진단

모델과 원본·기존 판정을 바꾸지 않고, 이미 완료한 2작기 평가의 저장 예측을 분석했습니다. 이번 결과는 사후 탐색 진단이며 새로운 독립 검증 성능이 아닙니다.

## 카메라 비교

| 카메라 | 사진 | 일차 범위 | 전체 사진 MAE(일) | 세 카메라 공통 일차의 날짜 균등 MAE(일) |
|---|---:|---|---:|---:|
'''
    common={r['camera_id']:r for r in cameras['common_DAT_comparison']}
    for r in cameras['all_photos']:
        text+=f"| {r['camera_id']} | {r['count']:,} | {r['DAT_min']}~{r['DAT_max']} | {r['mae_days']:.2f} | {common[r['camera_id']]['equal_DAT_mae_days']:.2f} |\n"
    text+='''
공통 일차는 11~14·18~23·28~29일차, 총 12개 일차입니다. cam2는 1작기 학습에 없으며 2작기에서도 11~29일차까지만 있습니다. 전체 평균과 공통 일차 비교의 카메라 순위가 달라, 한 카메라를 일괄 제외할 근거가 없습니다. 이 비교도 카메라 자체의 인과 효과나 독립 식물 성능을 확정하지 않습니다.

## 같은 일차·카메라의 크기 표현 차이

'''
    for cam in ('cam0','cam1'):
        rows=[r for r in matched if r['camera_id']==cam]
        ratio=float(np.median([r['second_median_mask_fraction']/r['first_median_mask_fraction'] for r in rows]))
        text+=f"- {cam}: 공통 일차 {len(rows)}개에서 2작기/1작기 상대 마스크 면적 중앙값 비율의 중앙값 **{ratio*100:.1f}%**.\n"
    text+='''
이는 영상에서 차지하는 면적 비율의 비교이며 실제 길이·무게를 뜻하지 않습니다. 촬영 거리·원근·생장 차이·마스크 범위가 함께 영향을 줄 수 있습니다. 폴더 단계나 날짜를 형태 정답으로 사용하지 않았습니다.

## 자동 검수 신호

| 자료 | polygon crop | 신호가 있는 crop | 신호가 있는 사진 |
|---|---:|---:|---:|
'''
    for label,key in [('1작기 학습','first_geometry'),('2작기 평가','second_geometry')]:
        r=s[key];text+=f"| {label} | {r['polygon_crop_count']:,} | {r['flagged_crop_count']:,} | {r['flagged_photo_count']:,} |\n"
    r=s['second_geometry']
    text+='\n2작기 신호 수량(중복 가능): '+', '.join(f'{k} {v:,}개' for k,v in r['flag_counts'].items())+'.\n'
    text+='''
기준은 사진 경계 1px 이내 접촉, 상대 면적 0.1% 미만/10% 초과, bbox 종횡비 3 초과, bbox 채움비 0.35 미만입니다. **자동 신호는 결함 정답이나 삭제 기준이 아닙니다.** 작은 초기 식물이나 가려진 정상 개체도 신호가 생길 수 있습니다. 기준에 안 걸린 개체도 마스크가 완전하다는 뜻은 아닙니다. 모델 오차로 마스크 정답을 바꾸지 않았습니다.

## 밝기만 바꾼 입력 민감도

'''
    text+=f"같은 사진·마스크·형태·크기·가중치를 유지하고 밝기만 x0.75 / x1 / x1.25로 바꿨습니다. 48개 선정 사례의 예측 변화 폭은 중앙값 **{light['median_prediction_span_days']:.2f}일**, 최대 **{light['max_prediction_span_days']:.2f}일**입니다. 원래 밝기의 출력은 원 평가와 같은 crop 배치를 사용해 재현을 확인했습니다.\n"
    text+='''
이 48개는 오류·신호·대조 사례를 골라 만든 집합입니다. 전체 자료를 대표하는 오차 분포나 보정된 예측구간이 아닙니다. 원본 파일은 바꾸지 않았고, 실제 촬영 조명이 원래 오류의 유일한 원인이라고 확정하지 않습니다. 밝기를 한 방향으로 조정하면 해결된다는 결론도 내리지 않습니다.

![진단 차트](diagnostics.png)

## 확인 자료

11~14 / 15~28 / 29~42 / 43~46일차마다 12개씩, 총 48개 서로 다른 원본 사진의 crop을 준비했습니다. 오차 큰 사례·자동 신호·같은 일차/카메라의 오차 작은 대조를 포함합니다. 같은 사진을 반복 선택하지 않았지만 실제 동일 트레이의 반복 촬영까지 구분한 것은 아닙니다.

- [품질 확인 화면](http://127.0.0.1:8770/): 전체 사진·원본 crop·배경 제거 crop 비교. 사람 확인은 0건에서 시작합니다.
- [전체 crop 진단 CSV](all_polygon_diagnostics.csv)
- [카메라별 전체 오차](camera_overall.csv) · [공통 일차 비교](camera_common_DAT.csv) · [일차별 카메라 비교](camera_by_DAT.csv)
- [동일 일차·카메라의 작기별 형태 통계](matched_season_geometry.csv)
- [밝기 진단 CSV](lighting_probe.csv) · [차트 PNG](diagnostics.png) · [SVG](diagnostics.svg)

품질 화면의 판정은 브라우저 임시 저장이며 CSV 내보내기로 보존합니다. 확정하지 않은 선택은 사람 정답으로 취급하지 않습니다. 확인 후 수정하면 다시 확정해야 합니다. 기존 105개 생육단계 판정과 단계 라벨은 변경하지 않습니다.

## 다음 보완 우선순위

1. 경계에 잘린 잎·부분 조각 등 모호한 사례만 확인하고, 자동 신호 전체를 일괄 삭제하지 않습니다.
2. 조명 정규화·밝기 증강을 비교하고 자체 CNN의 일부 층을 일차 예측용으로 학습하는 실험을 설계합니다. 현재 진단은 그 비교의 근거이며 성능 개선을 보장하지 않습니다.
3. 상대 면적의 작기 차이를 고려해 촬영 배율 보정 또는 크기 특징 구성 변경을 검토합니다. 실제 치수 기준이 없으면 cm 단위 크기를 임의 생성하지 않습니다.
4. 1·2작기를 함께 사용해 개선하면 이후 점수는 개발용이며, 최종 성능 확인에는 새 독립 자료가 필요합니다. 이번 진단에서는 학습하지 않았습니다.
'''
    (out/'README.md').write_text(text,encoding='utf-8')
    print(json.dumps({'report':str(out/'README.md'),'review_cases':s['review_count']},ensure_ascii=False))


if __name__=='__main__':main()

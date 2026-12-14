"""Render existing paired stage diagnostics; never train or change labels."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lettuce_ai.data import write_json
from lettuce_ai.stage import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', help='New report directory; existing report is preserved')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    run, report = Path(cfg['run_dir']), Path(args.out or cfg['report_dir'])
    target = report/'COMPARISON.md'
    if target.exists():
        raise ValueError('preserve existing report')
    report.mkdir(parents=True, exist_ok=True)
    results = json.loads((run/'metrics.json').read_text(encoding='utf-8'))
    diag_count = results['legacy']['diagnostic']['count']
    class_counts = results['legacy']['diagnostic']['per_class']
    names = {'legacy': 'Legacy', 'training_fit_sanity': 'Head fit diagnostic',
             'whole': 'DINO whole', 'whole_center': 'DINO whole + center'}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), constrained_layout=True)
    for ax, (name, sets) in zip(axes, results.items()):
        m = sets['diagnostic']; matrix = np.array(m['confusion_matrix'])
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=12)
        for (y, x), value in np.ndenumerate(matrix):
            ax.text(x, y, str(value), ha='center', va='center', color='white' if value >= 7 else 'black')
        ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel='Predicted', ylabel='Human label', title=f"{names[name]}\n{m['correct']}/{m['count']}, macro-F1 {m['macro_f1']:.3f}")
    fig.suptitle(f'Paired development diagnostics ({diag_count} crops); plant independence unverified')
    fig.savefig(report/'confusion.png', dpi=180, bbox_inches='tight', pad_inches=.15); plt.close(fig)
    legacy = {r['review_id']: r for r in results['legacy']['diagnostic']['predictions']}
    paired = {}
    for name, sets in results.items():
        current = sets['diagnostic']['predictions']
        paired[name] = {'corrected': [r['review_id'] for r in current if legacy[r['review_id']]['predicted'] != r['truth'] and r['predicted'] == r['truth']],
                        'regressed': [r['review_id'] for r in current if legacy[r['review_id']]['predicted'] == r['truth'] and r['predicted'] != r['truth']],
                        'remaining_wrong': [r['review_id'] for r in current if r['predicted'] != r['truth']]}
    common = sorted(set(paired['whole']['remaining_wrong']) & set(paired['whole_center']['remaining_wrong']))
    write_json(report/'paired-errors.json', {'comparison': paired, 'common_dino_errors': common,
                                            'new_truth_generated': False, 'labels_changed': False})
    lines = ['# 단계 분류 비교 상세', '', '![동일 진단 자료 혼동 행렬](confusion.png)', '',
             f'전체 {diag_count}개 crop의 내부 개발 비교다. 실제 개체 독립성은 확인되지 않았고 AI 보조 판정이 포함된다.', '',
             '| 모델 | 정답 | macro-F1 | VG recall | HI recall | HE recall | .60 출력 | 그중 정답 | 유보 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, sets in results.items():
        m = sets['diagnostic']; t = m['threshold_0_60']
        lines.append(f"| {names[name]} | {m['correct']}/{m['count']} ({m['accuracy']:.1%}) | {m['macro_f1']:.4f} | "+
                     ' | '.join(f"{m['per_class'][s]['recall']:.1%}" for s in CLASSES)+
                     f" | {t['emitted']} | {t['correct_emitted']} | {t['abstained']} |")
    sanity = results['training_fit_sanity']
    whole, center = results['whole']['diagnostic'], results['whole_center']['diagnostic']
    lines += ['', '·'.join(f"{s} {class_counts[s]['support']}개" for s in CLASSES)+
              '여서 한 사례의 영향이 크다. recall은 해당 단계 정답 중 맞힌 비율이며 precision과 다르다.', '',
              '## 해석', '',
              f"- 기존 head 추가 적합은 학습 {sanity['train']['correct']}/{sanity['train']['count']}, 진단 {sanity['diagnostic']['correct']}/{diag_count}다. 증강·최적화량 등 여러 조건을 함께 바꿨으므로 과거 실패 원인 하나를 확정하지 않는다.",
              f"- 고정 DINO 특징의 전체/전체+중앙 정답은 {whole['correct']}/{diag_count}, {center['correct']}/{diag_count}다. 전체 입력은 기존 오류 {len(paired['whole']['corrected'])}개를 고치고 기존 정답 {len(paired['whole']['regressed'])}개를 새로 틀렸으며, 중앙 추가는 각각 {len(paired['whole_center']['corrected'])}/{len(paired['whole_center']['regressed'])}개다. backbone과 분류 방식이 함께 달라져 개선을 사전학습 하나의 인과 효과로 확정하지 않는다.",
              '- 중앙 추가의 recall 변화: '+', '.join(f"{s} {whole['per_class'][s]['recall']:.1%}→{center['per_class'][s]['recall']:.1%}" for s in CLASSES)+'. 단계 간 상충을 확인하고 작은 차이로 최종 선택하지 않는다.',
              '- DINO 학습 정확도는 일반화 검증이 아니다. .60은 기존 고정 기준이고 새 점수는 보정되지 않아 이전 모델의 같은 점수와 확률 의미를 비교하지 않는다.', '',
              '## 다음 확인 대상', '',
              '두 후보의 공통 오류: '+', '.join(common)+'. 이는 모델의 사람 판정 불일치이며 사람이 틀렸다는 뜻이 아니다.', '',
              '추가 판정은 새 사진/촬영 조건의 VG·HI·HE 경계 사례를 확보하고 AI 초안을 보기 전에 기록한다. 기존 29개를 수정해 새 독립 시험으로 사용하지 않는다. 가림·조각·중심 위치 문제와 HI/HE 형태 경계를 분리해 확인한다.', '',
              '기본 시연 앱은 기존 모델을 유지한다. 후보의 주석 crop 지표는 자동 검출 마스크를 포함한 최종 앱 성능이 아니다. 후보를 연결하기 전 전체 개체 대응과 새로운 독립 자료 평가가 필요하다.']
    target.write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

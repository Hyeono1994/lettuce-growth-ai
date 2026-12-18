# 단계 라벨과 분리한 단일 양상추 분할

**후속 정정:** 트레이 회전·번호 노출 문제로 파일명의 bed는 지속적인 물리 트레이 ID로 확정할 수 없다. 아래 내부 지표는 독립 개체 검증 성능이 아니다. 과거 모델과 수치는 보존하고 [분할 점검](SPLIT_AUDIT.md)의 새 프로토콜과 제한을 적용한다.

날짜·폴더 기반 VG/HI/HE를 개체별 생육단계 정답으로 사용하지 않기 위해, 현재 분할 학습은 `training_task=lettuce_instance_segmentation`으로 분리한다. 같은 이미지와 마스크를 읽되 loss의 foreground label은 모두 1(lettuce)로 매핑한다. 원본 COCO의 기간 참조 category는 수정하지 않는다. 생육단계·생육일차를 생성하지 않는다.

초기값은 프로젝트에서 직접 학습한 2 epoch 예비 가중치다. Backbone/RPN/공유 mask 층과 기존 foreground 3의 box·mask 층을 binary foreground 1로 옮긴다. 이는 형상을 재사용하기 위한 명시적 초기화이며 ‘HE를 양상추의 실제 단계로 판정’하는 기능이 아니다. 외부 사전학습 가중치는 사용하지 않았다. split·데이터 해시·가중치 SHA-256이 기존 기록과 일치해야 한다.

분할과 데이터는 기존 예비 실험과 동일하다. train 276장, validation 25장. 2작기 2,366장은 평가하지 않았다. 동일 베드·날짜 분리와 기존의 시야 중첩 미검수 제한도 유지한다.

| 동일 binary 모델 내부 검증 | Mask AP@[.50:.95] |
|---|---:|
| head 초기화 직후 | 25.48% |
| 추가 1 epoch | 38.72% |
| 추가 2 epoch | 41.89% |
| 추가 3 epoch | 44.39% |

최종 AP50 91.88%, score 0.5 / IoU 0.5 기준 precision 90.56%, recall 86.31%, F1 0.8838. 이는 예비 validation 25장에 대한 분할 수치이며 성장단계 정확도가 아니다. 3개 기간 범주의 macro AP 8.16%와 직접 비교해 성능이 몇 배 좋아졌다고 해석하지 않는다. 성장단계 정답이 검증되지 않은 상태도 바뀌지 않았다.

실행 예:

```powershell
.\.venv\Scripts\python.exe -m lettuce_ai.train train --config config/local-lettuce-mask.json
.\.venv\Scripts\python.exe -m lettuce_ai.web --port 8767 --weights runs/lettuce-mask-v001/best.pth --device cuda --research
```

연구용 등록은 명시적 `--research`가 필요하고 model card의 납품 승인 false를 유지한다. 생육단계 정답 미검증인 기존 3단계 가중치는 앱의 실제 단계 예측 모델로 등록할 수 없다. binary 앱은 `class_name=lettuce`, `stage=null`, 미제공 사유를 반환한다. 화면은 단계 ‘검수 후 제공’, 일차 ‘미제공’을 표시한다. CSV도 실제 단계·일차 칸을 비워 둔다.

## 개체별 단계 검수

로컬 검수 화면은 기존 마스크에서 고른 30개 예시를 제공한다. 기간·날짜·폴더 라벨은 숨기고, 보라색 대상 윤곽선과 전체 사진에서의 위치를 제공한다. 관찰 단계는 빈칸으로 시작하며 VG/HI/HE/판정 유보 중 사람이 선택한다. 검수 CSV는 review ID로 기존 매핑과 연결하며 train/validation 역할을 유지한다. 기존에 열린 초기 검수 화면과 사용자 저장 파일은 보존한다.

이 예시는 판별 기준 합의용이며 30개만으로 정식 3단계 학습과 검증을 완료했다고 볼 수 없다. 원본 마스크의 분리 조각, 날짜 라벨의 의미, 가려진 개체와 모호한 경계 사례를 검토하고 검증용 개체 정답을 확보한 뒤 별도 단계 분류를 개발한다.

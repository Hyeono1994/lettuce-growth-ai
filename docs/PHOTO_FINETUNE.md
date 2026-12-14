# 사진 그룹 DAT 모델의 CNN 미세조정·조명 증강

사진 단위 평균 특징 회귀 뒤 수행하는 사후 개발 실험이다. 같은 1작기 학습 자료와 사진당 네 crop을 유지하고, layer4의 일차 목표 학습과 조명 증강의 효과를 분리한다. 이미 사용한 2작기는 개발 비교이며 새 독립 시험이 아니다. 개체별 단계·일차·자동 검출 성능으로 해석하지 않는다.

## 고정한 조건

| 조건 | 회귀부 학습 | layer4 학습 | 학습 영상 |
|---|---|---|---|
| frozen_parent | 부모 모델 그대로 | 고정 | 원본 |
| head_only | 동일 optimizer로 추가 학습 | 고정 | 원본 |
| layer4 | 학습 | 학습 | 원본 |
| layer4_illumination | 학습 | 학습 | 원본·전체 조명·국소 음영 |

모든 학습 후보는 같은 photo-age-v001 가중치에서 각각 시작한다. 앞 후보를 학습한 가중치로 다음 후보를 시작하지 않는다. 1작기 941장·3,764개 기존 crop·28개 촬영일·DAT 15~42만 학습한다. 날짜별 총 가중치를 균등하게 유지한다. 12 epoch·8사진/batch·seed 44, 회귀부 학습률 1e-4·layer4 1e-6, Adam weight_decay=0, gradient norm 5를 고정한다. 마지막 epoch만 사용하며 2작기 성능에 따라 checkpoint를 고르지 않는다.

손실은 날짜 가중 사진 DAT 제곱오차와 10/N×회귀 계수 제곱합이다. 기존 사진 단위 ridge의 alpha 10과 같은 사진 수준 목적에 대응한다. 평균 4개 RGB 투영 128개+기하 4개를 유지하며 투영과 정규화는 부모 모델의 학습 전용 값을 고정한다. head_only는 optimizer에 의한 회귀부 변화와 CNN 변경의 효과를 구분하는 대조다.

conv1~layer3 가중치와 모든 BatchNorm running 통계는 고정한다. layer4에서는 convolution·BatchNorm affine 가중치와 회귀부에 gradient를 전달한다. eval 모드는 running 통계를 고정하며 gradient 계산을 끄는 설정은 아니다. 실제 학습 후 앞부분과 BN buffers의 동일성, layer4 변화량을 검사한다.

## 조명 뷰

사진마다 원본·전체 밝기/대비 변화·전체 변화+부드러운 타원형 국소 음영의 세 고정 뷰를 만든다. 전체 변화는 사진 안 네 crop에 같은 배율을 적용하고 국소 음영은 crop별 고정 seed로 정한다. 밝기 0.75~1.25·대비 0.85~1.15, 음영 중심 밝기 감소 25~50%를 사용한다. 증강 후 마스크 밖 중립 배경을 복원한다. 마스크·bbox·geometry·정답은 바꾸지 않는다.

각 사진은 매 3 epoch 동안 세 뷰를 한 번씩 보고 12 epoch 동안 각 뷰를 네 번 본다. epoch당 사진 수·optimizer step 수는 비증강 조건과 같다. 매번 새 조명을 생성하는 증강이나 실제 모든 그림자를 재현하는 모형은 아니다. 평가에는 원본 뷰만 쓴다. 학습 곡선은 입력 뷰가 달라 검증 성능의 우열로 비교하지 않는다.

## 실행·재개

```powershell
python -m lettuce_ai.photo_finetune --config config/local-photo-finetune-v001.json
python -m lettuce_ai.photo_finetune --config config/local-photo-finetune-v001.json --resume
python scripts/report-photo-finetune.py --config config/local-photo-finetune-v001.json
```

로컬 설정에는 base_group_config·새 run_dir·report_dir·device와 위 고정 학습 값을 지정한다. 새 설정을 자동으로 튜닝하지 않으며 다른 조건은 별도 버전의 실험으로 기록한다. plan.json에 config·원본 manifest/COCO·부모/과거 가중치·정답·사람 판정·과거 평가·구현·환경 해시와 표본 목록 해시를 기록한다. 완료 실행은 덮어쓰지 않고 중단된 동일 계획만 재개한다.

고정된 앞부분 출력은 학습 941장×3뷰×4crop, 비교 2,366장×1뷰×4crop의 float32 layer3 maps로 cache한다. half precision으로 압축하지 않는다. crop을 만든 뒤 마스크 배경을 처리하는 빠른 구현은 기존 전체 프레임 구현과 픽셀 동일성 테스트를 거쳤으며 실제 train/dev 앞 두 사진에서도 대조한다. cache에는 완료 위치·형상·해시를 보존하고 실험 종료 시 해시를 재검사한다. cache가 크므로 로컬 저장 공간을 사용하지만 원본에는 쓰지 않는다.

모든 후보의 학습을 마친 다음 2작기 원본 뷰 cache를 만들고 같은 maps·photo batch 조건에서 대조와 후보를 계산한다. 과거 GPU 수치와 bit 단위 일치를 가정하지 않는다. 이번 공통 cache로 계산한 부모 대조를 사용하고 과거 평가 기록은 유지한다. 모든 2,366장·9,464개 crop을 포함하며 불리한 표본/원시 예측을 제외하거나 정답 범위로 clipping하지 않는다.

## 산출물과 추론

각 후보 폴더에 final.pth·모델 카드·history.json·freeze-check.json·checkpoint-last.pth를 보존한다. 최종 가중치는 기존 PhotoAgePredictor의 네 crop 그룹 계약을 유지한다. 모델 카드에 encoder_updated·encoder_trainable_blocks·augmentation·학습 전략과 부모 가중치를 명시한다. optimizer checkpoint는 재개용이며 추론 전달용 final.pth와 구분한다. 신규 외부 사전학습 가중치를 추가하지 않는다. 기업 납품 라이선스 승인은 계속 별도다.

전역 metrics.json과 사진별·날짜별 CSV, 범위별 지표·학습 곡선·증강 예시·한국어 보고서를 로컬에 보존한다. 사진 MAE·날짜 균등 MAE·RMSE·bias, 초기 11~14·학습 범위 15~42·후기 43~46을 함께 본다. 학습 밖 초기/후기 자료를 학습에 추가하는 것은 이번 실험에 포함하지 않는다. 같은 정식일을 같은 VG/HI/HE로 취급하지 않으며 기존 단계·품질 판정과 앱은 자동 변경하지 않는다.

한 seed·한 학습 일정의 개발 결과이므로 새 독립 작기/자료 없이 일반화 성능을 확정하지 않는다. 8/16개·여러 사진·전체 사진 문맥 역시 별도 실험이다. 관련 테스트는 crop 픽셀 동일성·증강 배경/원본 보존·3뷰 순환·날짜 균형·손실·회귀식 warm start·gradient 흐름·BN 고정을 검증한다.

## 2026-11-04 완료 결과

| 조건 | 사진 MAE | 날짜 균등 MAE | RMSE | bias |
|---|---:|---:|---:|---:|
| 부모 대조 | 6.64일 | 7.18일 | 8.41일 | -2.97일 |
| 회귀부 대조 | 6.62일 | 7.15일 | 8.37일 | -2.83일 |
| layer4+회귀부 | 6.63일 | 7.14일 | 8.36일 | -2.96일 |
| 같은 미세조정+조명 증강 | 6.48일 | 6.85일 | 7.92일 | -1.03일 |

| 조건 | DAT 11~14 | DAT 15~42 | DAT 43~46 |
|---|---:|---:|---:|
| 부모 | 5.21일 | 6.14일 | 14.66일 |
| 회귀부 | 5.31일 | 6.09일 | 14.55일 |
| 미세조정 | 5.53일 | 6.04일 | 14.66일 |
| 미세조정+조명 증강 | 7.65일 | 5.52일 | 12.70일 |

미세조정만의 추가 개선은 작다. 조명 증강 후보는 전체·중기·후기와 RMSE가 줄었지만 초기 MAE가 늘었고 후기 오차도 약 12.7일로 남는다. 기존 앱은 유지하며 후보만 별도 보존한다. 부모 대조·회귀부에는 raw DAT 1 미만 예측이 각 1개 있으며 제거하지 않고 성능 집계에 포함했다. 두 미세조정 후보에서는 없었다. 이것을 최종 검증이나 일반화 보장으로 해석하지 않는다.

실제 사진 한 장으로 세 후보를 PhotoAgePredictor에서 CPU 추론했다. 반올림한 CPU 출력과 저장 GPU 값 차이는 각 0.05일 미만이었다. freeze-check에서 앞부분·BN running 통계는 그대로이며 head_only의 layer4 변화는 0, 두 미세조정의 layer4 변화는 0이 아님을 확인했다. 전체 테스트 137개 통과.

## 사후 밝기 민감도 진단

```powershell
python scripts/probe-photo-finetune.py --config config/local-photo-finetune-v001.json --cases reports/age-error-audit-v001/selected-cases.json
```

과거 오차·기하 신호·대조로 선정된 48개 사진을 그대로 사용한다. 그룹 크기는 네 crop이고 원본·가중치·mask/geometry를 고정해 밝기 0.75/1/1.25배만 비교한다. 새 독립 성능·전체 대표값·예측구간이 아니다. 진단 계획·모델/선정 목록 해시·원시 예측·범위를 별도 illumination-probe-v001에 보존한다. 원래 비교용 큰 batch와의 수치 차이도 기록한다.

예측 변화 폭 중앙값/최대는 부모 6.13/13.38일, 회귀부 6.17/13.33일, 미세조정 6.28/14.19일, 미세조정+조명 증강 4.55/9.77일이다. 원 밝기와 본 비교 batch 출력의 최대 차이는 약 0.019일이다. 선정 사례의 밝기 민감도 감소와 초기 정확도 악화를 함께 기록한다. 밝기·대비·국소 음영의 개별 기여나 실제 오류 원인을 분리해 증명한 것은 아니다.

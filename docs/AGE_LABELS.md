# 정식 후 일차 정답 준비

후속 분할 정정 후에도 이 정답 sidecar와 생성 당시 `split_role`은 보존한다. 현재 학습 역할은 별도 [작기 단위 목록](SPLIT_AUDIT.md)에서 관리하며, 날짜 정답을 다시 계산하거나 과거 역할을 덮어쓰지 않는다.

사용자가 작기별 정식일·1작기 종료일과 파일명 날짜의 의미를 제공하고, 정식 당일을 1일차로 확정했다. 실제 날짜·확인 기록은 Git 제외 파일 `config/local-age.json`에 저장한다. 공유용 `config/age.example.json`은 미확정 템플릿이며 그대로 실행하면 생성을 차단한다.

계산식은 **촬영일 − 확인된 정식일 + 1**이다. `ground_truth_age_days`는 사용자가 정한 1부터 시작하는 정식 일차이며 `age_basis=DAT`, `day_origin=1`을 함께 기록한다. 순수한 날짜 차이는 `elapsed_days_after_transplant`에 따로 둔다. 파종일 기준 DAS나 사진 형태만으로 추정한 생리적 나이가 아니다. 같은 정식 차수의 개체들은 촬영일이 같으면 정식 일차가 같을 수 있다.

## 생성과 보존

```powershell
python -m lettuce_ai.age --config config/local-age.json --manifest data/processed/yolo-pilot-v001/1st/manifest.json --manifest data/processed/yolo-pilot-v001/2nd/manifest.json --manifest reports/1st-inventory.json --split reports/yolo-pilot-split-v001.json --review-manifest data/reviewed/stage-combined-v001.json --out-dir data/age/age-v001
```

- 파일명 자체에서 날짜·시간을 읽고 image ID 및 기존 capture_date와 대조한다. 폴더 날짜는 사용하지 않는다.
- 기준일 전 사진·확인된 종료일 후 사진·미확정 작기·중복 역할·충돌하는 이미지 사본을 차단한다.
- 원본 inventory·COCO·split·기존 단계 판정·학습 가중치를 변경하지 않는다. 새 출력 폴더만 허용한다.
- 같은 작기·image ID가 inventory와 export에 함께 있으면 SHA-256과 촬영일이 일치할 때만 한 건으로 합친다. annotation 미포함 사진은 자동으로 학습에 넣지 않는다.
- `age-labels.json`, UTF-8 CSV, 검수 개체 연결 JSON, 출처 해시·수량 보고서를 로컬 전용으로 저장한다. 자료 구조는 `schemas/age-labels.schema.json`을 따른다.

현재 정답 수량은 1작기 inventory 942장과 2작기 export 2,366장, 총 3,308장이다. 1작기 942장 중 export에 포함된 것은 941장이며 나머지 1장은 기존 pilot split 밖에 보존한다. 기존 split의 train 276·validation 25·test 2,366·제외 640을 유지하고, 사람이 검수한 105개 polygon에도 별도 일차 정답을 연결했다. 이는 마스크 품질 검수 완료를 뜻하지 않는다.

## 단계 및 추론과 구분

사용자가 제공한 결구일은 작기 이력으로 보존한다. 결구 시작/완료의 의미나 모든 개체의 HI/HE 경계를 자동으로 확정하지 않는다. 촬영일·폴더로 VG/HI/HE를 다시 일괄 부여하지 않는다.

정답은 `ground_truth_age_days`이고 이 불변 정답 sidecar의 `age_prediction_days`는 계속 null이다. 날짜를 계산한 숫자를 이미지 모델의 예측값으로 표시하지 않는다. 별도로 [이미지 기반 DAT 회귀](AGE_REGRESSION.md)를 학습했으며 앱에 해당 가중치를 지정할 때만 `age_days` 추정값을 제공한다. RGB·마스크/개체 형태 특징만 입력하고 파일명·촬영일·폴더·image ID·정식일은 입력에서 제외한다. 실제 식별 자료의 한계를 기록하고 작기 단위 분리로 MAE·RMSE·bias를 평가한다. 같은 사진의 여러 crop은 독립 표본으로 세지 않는다. 후속 [v002 고정 2작기 평가](AGE_TEST.md)를 완료했으며 예측은 원본 정답 sidecar와 별도 저장한다. 이번 평가에서 모델을 튜닝하지 않았다.

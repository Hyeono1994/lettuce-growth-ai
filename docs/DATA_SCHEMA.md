# 데이터 스키마 v1

**식별 정정:** 기존 `leakage_group_id=작기:bed`는 과거 명목 그룹 기록이다. 사용자 후속 설명상 회전 트레이·부분 번호 노출로 실제 트레이 ID와 일치함을 확인할 수 없다. 새 실제 트레이 ID를 임의 생성하지 않는다. 과거 manifest는 보존하고 `physical-identity-status.json`으로 가정 정정을 기록한다. 새 일차 학습은 [작기 단위 프로토콜](SPLIT_AUDIT.md)을 따른다.

## 입력과 식별

원본 metadata CSV의 필수 열은 `image_id,file_name,season_id,bed_id,camera_id,date,image_path`이다. 파일명은 `bed01_20301210_101530_cam2.jpg` 형태다. 날짜·시간·카메라·bed·ID와 실제 경로를 교차 확인한다. 절대경로와 `..` 경로는 상대 이미지 경로에 허용하지 않는다. SHA-256과 이미지 크기를 검수하며 원본을 변경하지 않는다.

사용자가 `bed_id`를 고정 재배 위치라고 확인했다. 이를 개체 ID나 동일 식물 추적 ID로 간주하지 않는다. 파일명/촬영일/폴더명은 일차 예측 모델의 입력 특징에서 제외한다.

## 검수 및 학습 manifest

| 필드 | 의미 / 규칙 |
|---|---|
| schema_version | `1.0` |
| image_id / season_id | 이미지 ID / 작기, 두 필드의 조합이 고유 |
| relative_path | 원본 루트 기준 경로, 로컬 전용 |
| captured_at / capture_date | 파일명에서 검수한 촬영 시각 / 날짜, 생육일차와 구분 |
| bed_id / camera_id | 파일명과 metadata 일치 여부 확인 |
| width / height / sha256 | 원본 크기 및 SHA-256 |
| folder_stage_hint | 폴더/metadata 단계, 개체 정답으로 사용 금지 |
| annotation_complete | 전체 개체 어노테이션의 사람 검수 완료 여부 |
| pilot_annotation_included | 사용자 요청에 따라 예비 실험에 포함하는 polygon 라벨. 전체 개체 검수 완료와 구분 |
| leakage_group_id | 동일 식물·트레이·겹치는 카메라 시야를 묶은 실제 대상 그룹 |
| stage_counts | CVAT에서 읽은 VG/HI/HE 개체 수 |
| coco_image_id | 해당 작기 COCO 파일 내 이미지 키 |
| age_basis / age_days | 기존 manifest는 `null` 유지. 확인된 일차 정답은 별도 sidecar에 저장 |

`leakage_group_id`는 검수 CSV에 사람이 입력한다. 같은 작기의 같은 식물은 여러 날·카메라에서 촬영해도 같은 그룹이다. 작기가 달라도 동일한 원본이 중복되면 SHA-256으로 차단한다. 생물학적으로 독립한 작기는 다른 그룹이며, 카메라 위치가 같다는 이유만으로 다른 작기의 식물을 같은 개체로 간주하지 않는다. 그룹 확정 전 분할을 실행하지 않는다.

준비 manifest 최상위에 `coco_sha256`(저장한 COCO 파일), `export_sha256`, `review_sha256`을 기록한다. 학습 로더는 COCO와 manifest의 이미지·단계 수·해시를 교차 검사한다. JSON 저장 개행은 운영체제와 무관하게 LF로 고정한다.

YOLO 예비 변환은 `pilot_only=true`와 `instance_semantics`를 추가한다. 이 경우 `annotation_complete=false`, `pilot_annotation_included=true`를 유지하며 원본 개체 ID를 복원했다고 주장하지 않는다. `export_sha256`의 범위는 `export_hash_scope`에 명시한 해당 작기 라벨 파일들의 경로와 내용 해시다. 원본 XML 검수 CSV를 사용하지 않은 예비 변환에는 `review_sha256`을 만들지 않는다. 근접 중복/시야 검수가 미완료인 예비 실행은 명시적 사용자 승인 기록과 `experiment_kind=pilot` 설정을 요구하며 정식 실행으로 사용할 수 없다.

검수 CSV 열: `image_id,annotation_complete,empty_confirmed,leakage_group_id`. 기본값은 false/빈칸이다. 모든 식물 마스크를 검수한 경우에만 `annotation_complete=true`, 실제 음성 이미지에만 `empty_confirmed=true`. export에 없는 이미지는 제외하며 자동 음성 라벨로 만들지 않는다.

## COCO 출력

클래스 ID는 **1 VG / 2 HI / 3 HE**, 0은 모델 내부 배경이다. 기존 metadata의 0/1/2 ID와 구분한다. `images`, `annotations`, `categories`로 구성하며 개체별 `segmentation`은 `size:[H,W]`와 열 우선 uncompressed `counts`다. `bbox`는 `[x,y,width,height]`, `area`는 실제 마스크 픽셀 수, `iscrowd=0`이다. CVAT의 행 우선 Mask RLE와 COCO의 열 우선 RLE를 구분한다. 서로 다른 작기 파일의 숫자 image ID는 독립적이다. 학습 로더 개발 시 작기 키와 함께 사용하거나 병합 시 재번호를 부여한다.

## 생육일차: 확인된 DAT 정답과 추론 분리

사용자가 정식 후 DAT, 작기별 연도 포함 정식일, 정식 당일 1일차를 확인했다. 해당 확인은 로컬 `config/local-age.json`에 보존한다. 별도 정답 생성 도구와 스키마는 [일차 정답 준비](AGE_LABELS.md)를 따른다. 최초 촬영일이나 단계별 고정 일수를 기준일로 대신 쓰지 않는다. 예전 manifest와 회귀 모델이 없는 앱의 예측값은 계속 `null`이다.

현재 계산식은 `촬영일 - 확인된 정식일 + 1`이다. 기준일 전 촬영, 확인된 종료일 후 촬영, 촬영일 불일치는 차단한다. `ground_truth_age_days`와 `elapsed_days_after_transplant`를 나눠 기록하고, `age_prediction_days`는 미학습 상태에서 null로 유지한다.

## 추론과 CSV

`status`는 `model_not_ready` 또는 `ok`, `model_version`, `instances`, `age_status`, 표시용 `overlay`, CSV를 반환한다. 개체별 `instance_id,stage,score,mask_area_px,x1,y1,x2,y2,age_days,age_basis,age_status,model_version`을 제공한다. 좌표는 EXIF 회전 반영 입력 이미지 기준이다. `score`는 모델 점수이며 확률 보정을 검증한 신뢰구간이 아니다. 현재 API는 시각화 PNG를 제공하고, 원시 개체 마스크 파일 내보내기는 후속 구현한다.

# 양상추 개체별 생육 분석

RGB 이미지에서 양상추 개체를 분할하고 VG(생장기)·HI(결구개시기)·HE(결구비대기)를 분류한다. 이미지 특징 기반 생육일차 추정과 기업 시연용 로컬 웹 앱을 별도 모듈로 개발한다.

**현재: 로컬 GPU 예비 모델을 앱에 연결한 개발 단계.** 개체 분할·사람 검수 기반 단계 분류·이미지 기반 DAT 회귀를 별도로 학습했다. DAT는 사용자 확인 후 정식 당일 1일차로 정답을 준비했다. 초기 생육 일차 오차, YOLO polygon의 개체 분리 한계와 미완료 시야 검수를 기록하며 기업 납품 성능으로 확정하지 않는다. 모델 미등록 앱에서는 업로드·화면 점검만 가능하다.

**분할 가정 정정:** 트레이 회전·부분 번호 노출과 실제 식별 로그 부재로 파일명의 bed가 지속적인 트레이/개체 ID임을 확인할 수 없다. 과거 1작기 내부 지표는 독립 개체 검증 성능이 아니다. [분할 점검과 새 프로토콜](docs/SPLIT_AUDIT.md)에 따라 1작기 전체 941장으로 학습·개발하고 고정 모델로 2작기 2,366장을 평가했다. 날짜 균등 v002 일차 회귀의 학습 실행에는 1작기 validation이 없으며 별도 2작기 평가 기록과 구분한다.

**v002 작기 간 평가 완료:** [고정된 2작기 주석 crop 평가](docs/AGE_TEST.md)는 사진 평균 MAE 6.82일·날짜 균등 MAE 7.27일이다. 두 상수 기준보다 낮지만 43~46일차 MAE가 14.65일로 커 후기 생육 추정에 한계가 있다. 자동 검출 통합 성능이나 단계 분류 결과가 아니다. 2작기는 이제 평가에 사용했으며 결과를 보고 모델을 바꾸면 새 독립 시험 자료가 필요하다. 연구 앱은 이 오차와 범위를 함께 표시한다.

[사후 오차·품질 진단](docs/ERROR_AUDIT.md)에서 카메라 일차 구성과 작기별 면적비 차이, 밝기 민감도를 점검했다. 선정 48개는 새 독립 검증이 아니며 자동 기하 신호도 결함 정답이 아니다. 별도 로컬 품질 화면에서 먼저 자동 신호 12개를 확인할 수 있다. 원본·기존 단계 판정·모델을 자동으로 변경하지 않는다.

**로컬 학습 절차는 [로컬 PC GPU 학습](docs/LOCAL_TRAINING.md)을 따른다.** 이 PC의 가상환경에는 GPU 학습 패키지를 설치했다. 원본과 학습 산출물은 PC에 보관하며 학습 코드가 자동 업로드하지 않는다.

**라벨 기준 정정:** 사용자가 기존 VG/HI/HE를 촬영일·폴더 기준으로 일괄 부여했다고 확인했다. 기존 예비 수치는 촬영 시기 참조 라벨과의 일치도를 포함하며 개체별 실제 생육단계 성능으로 해석하지 않는다. [라벨 출처와 평가 정정](docs/STAGE_LABEL_PROVENANCE.md)에 따라 개체별 형태 검수 전 3단계 추가 학습을 차단하고 마스크 성능을 분리해 확인한다.

현재 [단일 양상추 분할 모델](docs/BINARY_SEGMENTATION.md)을 로컬 연구용 앱에 연결했다. 추가 단계·일차 모델을 지정하지 않으면 해당 값은 비워 둔다. 분할 모델의 내부 validation Mask AP는 44.39%, AP50은 91.88%이며 개체별 생육단계 정확도를 뜻하지 않는다.

[개체별 단계 검수](docs/AI_STAGE_REVIEW.md)는 형태를 보고 작성한 AI 초안·근거·관찰 한계를 제공한다. 사람의 명시적 확인 전에는 관찰 정답을 내보내지 않는다. 검증용 예시는 AI 초안을 접어 두고 최초 판정과 AI를 먼저 본 여부를 별도 기록한다. 초안과 검수 CSV는 자동으로 학습에 반영되지 않는다.

1·2차 사람 판정 완료 후 [개체 crop 단계 분류 예비 모델](docs/CROP_STAGE_PILOT.md)을 로컬 학습했다. 학습 61개·validation 29개·유보 15개를 분리했고, 전체 validation 진단은 15/29 정답(51.72%)이다. 최초 독립 판정 일치 부분집합의 8/10 결과는 작은 선택 표본의 결과다. 로컬 연구용 앱에서 마스크와 단계 예비 추정·유보를 함께 제공하며, 통합 검출·단계 성능과 독립 test는 후속 검증한다.

[고정 DINOv2 단계 특징 비교](docs/DINO_STAGE.md)에서는 같은 학습 61개·진단 29개로 전체 개체/전체+중앙 후보가 모두 23/29(79.3%)였다. 중앙 추가의 HE 개선과 VG 악화가 함께 있어 최종 선택과 앱 기본 교체는 보류했다. 이는 실제 개체 독립성이 확인되지 않은 내부 개발 진단이며, 주석 마스크를 사용하는 후보의 오프라인 추론 코드를 별도로 제공한다.

정식일과 당일 1일차 기준을 사용자 확인 후 [DAT 일차 정답](docs/AGE_LABELS.md)을 별도로 준비했다. 1·2작기 총 3,308장의 촬영일에서 계산하고 검수한 105개 개체에도 연결했다. [이미지 기반 일차 예비 회귀](docs/AGE_REGRESSION.md)의 v001 내부 25장 점수는 표본 편중과 트레이 식별 한계가 있는 과거 기록이다. 현재는 v002의 작기 간 고정 평가 결과를 기준으로 범위와 한계를 설명한다. 파일명·날짜를 입력하지 않는 이미지 추정값과 계산 정답을 구분한다. 로컬 통합 앱은 `scripts/start-research-demo.ps1`로 실행한다.

## 설치와 실행

[CNN 미세조정·조명 증강 개발 비교](docs/PHOTO_FINETUNE.md)를 완료했다. 날짜 균등 MAE는 부모 7.18일·미세조정 7.14일·미세조정+증강 6.85일이다. 증강 후보는 중기/후기를 개선했지만 초기 오차가 늘어 기본 앱은 유지한다. 선정 사례의 밝기 민감도도 분리 기록했으며 새 독립 성능으로 확정하지 않는다.

[여러 crop 집계·사진 단위 학습](docs/PHOTO_CONSENSUS.md)을 비교했다. 4개 평균이 중앙값보다 좋았고, 사진 단위 학습 후보는 날짜 균등 MAE 7.18일로 조금 줄었지만 중기 오차·RMSE가 늘어 기본 앱은 유지한다. 사진 그룹용 모델과 개체 단계 판정을 구분하며 여러 사진·8/16개 확장 성능은 아직 확인하지 않았다.

[크기 특징 제거 개발 비교](docs/AGE_ABLATION.md)를 완료했다. 동일 표본의 날짜 균등 MAE는 기존 7.27일·크기 3개 제거 7.35일·RGB만 7.58일로, 기존 모델을 유지한다. 후기 일부 개선과 초기 악화를 함께 기록했으며 다음은 밝기 증강 비교다. 새 독립 시험 성능은 아니다.

Windows PowerShell / Python 3.11~3.13. 기본 앱은 GPU 없이 실행된다.

```powershell
cd <이 프로젝트 폴더>
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m lettuce_ai.web
```

브라우저에서 http://127.0.0.1:8765 접속. JPG·PNG·WEBP 업로드와 미리보기가 가능하다. 학습 모델을 등록하면 개체 마스크·단계·신뢰도·면적 표와 CSV 내보내기가 활성화된다. 업로드 이미지는 메모리에서만 처리하며 자동 저장하지 않는다. 종료는 `Ctrl+C`. 실행 도우미는 `scripts/start-demo.ps1`.

새 PC의 기본 앱 설치에는 모델 패키지가 포함되지 않는다. GPU용 패키지는 로컬 학습 문서의 공식 설치 조합을 사용한다. 앱 실행 시 사전학습 가중치를 자동 다운로드하지 않는다.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[model]"
.\.venv\Scripts\python.exe -m lettuce_ai.web --weights models/stage.pth --device cpu
```

`stage.model-card.json`의 필수 항목은 [기업 전달·모델 등록](docs/DELIVERY.md)을 따른다. 실제 양상추 예비 모델은 연구 모드에서만 사용하며 기업 납품 승인은 아직 아니다. 의존성 범위는 초기 개발용이며, 기업 전달 시 시험한 전체 버전·체크섬을 잠근다.

## 데이터 준비

원본은 프로젝트 밖에 둔다. 실제 경로·목록·라벨·결과는 Git에서 제외되는 `config/local.json`, `data/`, `reports/`에만 저장한다.

```powershell
# 1작기: metadata의 season_id와 일치하는 값을 사용
.\.venv\Scripts\python.exe -m lettuce_ai.data inventory --metadata <image_metadata.csv> --root <원본_루트> --season 1st --out reports/1st-inventory.json
.\.venv\Scripts\python.exe -m lettuce_ai.data review-template --inventory reports/1st-inventory.json --out data/review-1st.csv
# CVAT export 후 전체 개체 누락 여부를 사람이 점검한 이미지만 true로 변경
.\.venv\Scripts\python.exe -m lettuce_ai.data prepare --export <CVAT_XML_또는_ZIP> --inventory reports/1st-inventory.json --reviewed-csv data/review-1st.csv --out-dir data/processed/1st-v001
# 2작기도 별도 inventory/prepare. 작기 구분은 원본 metadata 확인 후 사용
```

정식 준비 경로는 **CVAT for images 1.1 XML 또는 annotations.xml을 포함한 ZIP**이다. Mask RLE·polygon을 개체별 COCO uncompressed RLE로 변환하며 동일 group_id의 여러 조각은 하나로 합친다. **Ultralytics YOLO Segmentation 1.0 폴더/ZIP의 검사와 예비 변환**도 지원한다. [YOLO 예비 학습](docs/YOLO_PILOT.md)의 개체 ID 한계와 별도 실행 조건을 따른다. ZIP을 디스크에 풀지 않는다. COCO·Segmentation Mask export 입력은 아직 지원하지 않는다.

검수 오류가 있으면 검사 보고서만 쓰고 학습용 파일 생성을 중단한다. 미완료·미포함 이미지는 음성 사례로 취급하지 않는다. 폴더 단계는 참고 정보이며 개체 정답은 CVAT의 VG/HI/HE 라벨에서만 읽는다. [데이터 스키마](docs/DATA_SCHEMA.md), [CVAT 검수 절차](docs/CVAT_CHECKLIST.md) 참조.

## 분할과 평가

`config/project.json`은 미확정 설정이다. 실제 촬영 대상 그룹, 검증 날짜, 날짜 간격을 검토한 뒤 `config/local-split.json`으로 작성한다. 첫 작기로 개발하고 둘째 작기는 독립 테스트로 보존한다.

```powershell
.\.venv\Scripts\python.exe -m lettuce_ai.data split --manifest data/processed/1st-v001/manifest.json --manifest data/processed/2nd-v001/manifest.json --config config/local-split.json --out reports/split-v001.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/check_publish.py
```

작기·실제 재배 대상 그룹·촬영 날짜·동일 이미지 해시를 분리한다. 촬영 대상이 카메라 간 중복되는 경우 하나의 그룹으로 묶는다. 근접 중복 이미지와 시야 중첩을 사람이 점검하기 전 분할은 **잠정 상태**다. 단순 파일별 무작위 분할은 사용하지 않는다. [실행 계획과 평가](docs/PLAN.md)에 확정 조건을 명시했다.

## 저장소 구성과 공유 범위

- `src/lettuce_ai/`: 검수·변환·분할·추론 연결·로컬 웹 앱
- `config/project.json`, `schemas/`: 비식별 설정과 자료 구조
- `docs/`, `tests/`, `scripts/`: 문서·합성 테스트·실행 및 공유 점검
- `data/`, `models/`, `reports/`, `config/local*.json`: 로컬 전용, Git 제외

GitHub에는 코드·비식별 설정·문서·코드로 생성하는 합성 테스트만 공유한다. **원본 농기원 이미지, CVAT 라벨, 실제 metadata/파일 목록, 개인정보, 모델 가중치, 비밀키는 업로드하지 않는다.** `.gitignore`는 이미 추적된 파일이나 강제 추가를 막지 못하므로 `scripts/check_publish.py`도 실행한다. 저장소 생성·업로드·공개 여부·협업자 초대는 사용자 확인 후 진행한다.

프로젝트 자체 코드의 공개 라이선스는 권리자 확인 전 지정하지 않는다. 기본 모델 후보는 Torchvision Mask R-CNN이며 사전학습 가중치는 기본 사용하지 않는다. [의존성과 납품 라이선스](docs/LICENSE_REVIEW.md)를 확인한다.

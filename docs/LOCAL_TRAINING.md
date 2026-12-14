# 로컬 PC GPU 학습

이 프로젝트는 사용자의 Windows PC에서 데이터 준비·학습·평가·시연을 수행한다. 원본은 기존 저장 위치를 참조하고, 학습 가중치와 기록은 로컬 `runs/`에 저장한다. 기본 학습 코드에는 클라우드 학습이나 자동 업로드가 없다. GPU 런타임 설치 시에만 공식 배포처에서 패키지를 내려받는다.

## 이 PC에서 확인한 환경

2026-10-29 기준 RTX 5090 32GB, 드라이버 610.88, Python 3.12.14. 프로젝트 `.venv`에 **torch 2.11.0+cu128 / torchvision 0.26.0+cu128 / pycocotools 2.0.11**을 설치했다. CUDA 행렬 연산·역전파, Torchvision GPU 연산, Mask R-CNN 순전파·역전파·추론 검사를 통과했다. 합성 데이터로 학습 1 epoch → 가중치 저장·재로딩 → 독립 평가 경로도 확인했다. 이 검사는 농기원 모델 학습 또는 정확도 검증이 아니다. 시험 가중치는 보존하지 않았다.

이후 사용자가 YOLO Segmentation export로 예비 학습을 요청하고 고정 bed ID를 확인했다. 해당 자료는 별도 `pilot` 경로로 검수·변환·분할하며, 정식 원본 개체 대응 검수는 아직 완료되지 않았다. [YOLO 예비 학습](YOLO_PILOT.md)의 제한과 로컬 실행 기록을 함께 확인한다.

## 같은 환경 설치

현재 PC에는 아래 설치를 완료했다. 새 PC에서 재현할 때만 실행한다. Python 3.12와 프로젝트 가상환경을 먼저 준비한다.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install pycocotools==2.0.11 --index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m lettuce_ai.gpu_check
```

공식 CUDA wheel로 확인했으며 별도 시스템 CUDA Toolkit 설치나 드라이버 변경은 수행하지 않았다. 새 PC에서는 드라이버/GPU 호환 여부를 다시 검사한다. 기본 의존성은 NumPy 2.3.5·Pillow 12.3.0으로 시험했다. 전체 납품용 버전 잠금과 라이선스 고지는 납품 전 별도로 확정한다.

근거: [공식 2.11.0 설치 조합](https://pytorch.org/get-started/previous-versions/), [pycocotools 배포·라이선스](https://pypi.org/project/pycocotools/).

## 학습 전 순서

1. CVAT에서 작기별 **CVAT for images XML/ZIP**을 내보낸다. 서버 작업 내용은 보존한다.
2. README의 inventory → 완료 검수표 → prepare 절차로 `coco.json`, `manifest.json`을 생성하고 실제 마스크를 시각 점검한다.
3. bed ID 의미와 실제 동일 식물/트레이/중복 시야를 확인하고 그룹·촬영일·작기 분할을 만든다. 이미지와 COCO 라벨 해시를 기록한다.
4. 근접 중복과 카메라 시야 검수 후, 검수 기록을 로컬 `reports/split-review-v001.json`에 작성한다. 확인 전 true를 임의로 입력하지 않는다.
5. `config/train.example.json`을 `config/local-train.json`으로 복사하고 작기별 `root`와 준비 파일 경로를 채운다. 이 PC용 파일은 원본 1작기 위치를 연결해 두었으며, 2작기 root는 metadata 구조 확인 전 비워 두었다.
6. 데이터 사전검사를 통과한 뒤 파일럿 학습을 시작한다. 처음에는 1~2 epoch로 실행 시간·메모리·라벨 상태를 보고 새 run 이름으로 본 실험을 구성한다.

검수 기록 구조:

```json
{
  "split_sha256": "검수한 split 파일의 실제 SHA-256",
  "reviewed_by": "검수자 식별값: 로컬 보관",
  "reviewed_at": "실제 검수일",
  "near_duplicate_reviewed": false,
  "camera_overlap_reviewed": false,
  "group_identity_confirmed": false
}
```

현재 이 검수 기록을 만들어 승인한 상태가 아니다. 코드가 검수 기록·해시·그룹/날짜/작기 분리·단계 범위를 재확인하며, 미준비 상태에서 자동으로 무작위 분할하거나 폴더 단계 라벨로 학습하지 않는다.

## 학습과 평가 실행

아래는 실제 데이터 준비가 완료된 뒤 실행한다. 명령은 프로젝트 루트에서 수행한다.

```powershell
# 원본 해시, 검수 기록, 마스크·box·면적 정합성 검사
.\.venv\Scripts\python.exe -m lettuce_ai.train train --config config/local-train.json --check-data

# Windows / RTX 5090 로컬 GPU 학습
.\.venv\Scripts\python.exe -m lettuce_ai.train train --config config/local-train.json

# 최적 validation checkpoint를 고정한 뒤 2작기 독립 평가
.\.venv\Scripts\python.exe -m lettuce_ai.train evaluate --config config/local-train.json --weights runs/stage-baseline-v001/best.pth --split test --out reports/test-stage-v001.json
```

학습 실행 도우미는 `scripts/train-local.ps1`, 사전검사는 `scripts/train-local.ps1 -CheckData`다. PowerShell 실행 정책에 따라 도우미가 제한되면 위 Python 명령을 사용한다.

초기 설정은 batch 2, Windows worker 0, FP32, 20 epoch 예시다. 확정 학습 조건이나 예상 소요 시간이 아니다. `amp=true`는 RTX 5090에서 시험한 BF16 혼합정밀도를 뜻한다. FP16 초기 gradient overflow가 발생해 BF16으로 수정했으며 비유한 손실·gradient는 중단하도록 유지했다. 메모리 부족 시 batch를 1로 줄여 새 실험으로 기록한다.

현재 baseline은 사전학습 가중치 없이 시작한다. 942장 규모에서 충분한 성능이 나온다고 보장하지 않는다. 기업 납품 권리가 확인된 사전학습 가중치가 확보되면 별도 설정으로 전이학습을 비교한다. 현재 코드는 임의 사전학습 경로와 구조 변경을 차단한다.

## 저장 결과와 평가 구분

- `runs/<run>/last.pth`: 최근 완료 epoch의 연구용 가중치.
- `best.pth`, `best.model-card.json`: validation mask AP로 고른 가중치와 데이터/설정 해시·검증 기록.
- `history.jsonl`, `best-validation.json`, `environment.json`, `config.json`: 손실·검증·GPU 메모리·설정 기록.
- `reports/test-stage-v001.json`: 별도 실행한 2작기 평가. 2작기 HE 후반은 미검증 범위다.

Mask AP와 단계별 AP, mask IoU로 일대일 매칭한 단계 macro-F1/confusion matrix를 구분한다. 미검출·오검출을 포함한 단계 지표와 매칭 개체에서만 본 지표도 나누어 기록한다. 매칭은 클래스와 무관하게 IoU 내림차순의 일대일 greedy 방식이다. 미존재 클래스의 AP는 null, 단계 F1은 0으로 기록되므로 실제 클래스별 표본 수를 함께 해석한다. 모델의 기본 score floor와 최대 100개 검출 설정을 사용하며 더 밀집된 장면은 후속 검토가 필요하다.

학습 중에는 test 성능으로 checkpoint를 고르지 않는다. 2작기 테스트를 반복 확인하며 튜닝하면 독립 평가의 의미가 사라진다. 현재 자동 재개는 지원하지 않는다. 중단 시 마지막 완료 epoch 가중치는 남지만 재개용 optimizer/RNG 상태는 없으므로, 새 run으로 다시 시작하는 파일럿 버전이다.

생육일차 회귀는 이 명령에 포함하지 않는다. 파종일/정식일과 일수 규칙 확인 후 별도 학습·평가한다. 앱 등록용 model card의 `delivery_license_reviewed`는 자동으로 false다. 학습 완료가 기업 전달 권리나 정확도 승인까지 의미하지 않는다.

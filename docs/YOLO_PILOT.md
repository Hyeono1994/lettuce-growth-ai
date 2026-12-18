# YOLO export 검수와 예비 학습

사용자가 Ultralytics YOLO Segmentation 1.0 자료로 우선 예비 학습할 것을 요청했고, 파일명의 bed ID는 날짜가 달라도 같은 재배 위치라고 확인했다. 원본 export는 읽기 전용으로 사용한다. Ultralytics 모델 패키지를 설치하거나 사전학습 가중치를 내려받지 않고, YOLO polygon을 현재 Mask R-CNN baseline의 입력으로 변환한다.

## 지원 범위

`yolo_audit`는 `data.yaml`, `images/`, `labels/`를 포함한 폴더 또는 ZIP을 읽는다. 클래스 이름으로 0 기반 ID를 확인하고, 이미지/라벨 대응·좌표 범위·점 수·면적·동일 윤곽선 중복·동일 이미지 SHA-256을 검사한다. YAML의 download 명령이나 경로를 실행하지 않는다. ZIP은 디스크에 풀지 않는다.

```powershell
.\.venv\Scripts\python.exe -m lettuce_ai.yolo_audit --export <내보낸_폴더_또는_ZIP> --inventory reports/1st-inventory.json --out reports/yolo-audit.json
```

검사 통과는 전체 개체의 마스크 완전성이나 개체 ID 보존을 뜻하지 않는다. 특히 CVAT에서 한 마스크의 떨어진 조각이 여러 YOLO polygon 행으로 바뀔 수 있다. 해당 정리본의 메모에 이런 사례가 기록되어 있어, 사용자 요청에 따라 **YOLO 한 행을 임시 개체로 사용하는 예비 학습**으로 한정한다. 조각을 임의로 합치거나 CVAT 원본 개체 수를 복원했다고 주장하지 않는다.

```powershell
.\.venv\Scripts\python.exe -m lettuce_ai.yolo_prepare --export <내보낸_폴더_또는_ZIP> --audit reports/yolo-audit.json --out-dir data/processed/yolo-pilot-v001
```

변환은 bbox 내부에서 마스크를 만든 뒤 원본 해상도의 열 우선 COCO RLE를 구성한다. 이미지와 원본 라벨은 수정하지 않는다. export의 0/1/2 클래스는 모델용 1/2/3으로 바꾼다. 파종일·정식일·생육일차를 추론하거나 생성하지 않는다.

## 예비 데이터의 제한을 보존하는 방법

- manifest의 `pilot_only=true`, `annotation_complete=false`, `pilot_annotation_included=true`를 기록한다. 형식 검사만으로 사람이 전체 개체를 검수했다고 표시하지 않는다.
- 같은 작기·bed의 모든 카메라와 날짜를 하나의 `leakage_group_id`로 묶는다. 2작기는 별도 test로 보존한다.
- 학습/검증 베드 집합과 촬영일을 분리하고 검증일 전후 2일은 학습에서 제외한다. 베드 번호의 중간 구간도 제외하되, 번호 차이를 실제 공간거리로 해석하지 않는다.
- `experiment_kind=pilot`과 사용자의 예비 학습 승인 기록이 있어야 미완료 시야/근접 중복 검수 상태로 실행할 수 있다. 미검수 항목은 false로 남긴다. 정식 실험은 기존의 전체 검수 조건을 요구한다.
- 예비 manifest나 split은 일반 정식 학습 설정으로 사용할 수 없다. model card의 기업 전달 확인과 정식 평가 승인은 자동으로 true가 되지 않는다.
- 동일 이미지 해시·동일 베드·가까운 촬영일 분리를 확인해도, 서로 다른 베드의 시야 중첩까지 자동 보장하지 않는다. 이번 validation 수치는 내부 점검용이다.

실행은 `lettuce_ai.train`의 기존 train/evaluate 명령을 사용한다. 로컬 예비 설정은 `config/local-yolo-pilot.json`, 보고서는 `reports/`, 가중치는 `runs/`에 저장하며 Git에서 제외한다. 실제 데이터 경로·파일 목록·가중치를 저장소에 추가하지 않는다.

정식 성능 평가 전에는 CVAT 원본 개체와 polygon의 대응, 작은 조각 제거의 영향, 누락 개체, 인접 베드의 시야 중첩을 점검한다. 공식 참고: [CVAT YOLO export](https://docs.cvat.ai/docs/dataset_management/formats/format-yolo-ultralytics/), [YOLO segmentation 라벨 사양](https://docs.ultralytics.com/datasets/segment/).

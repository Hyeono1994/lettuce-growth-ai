# 생육단계 고정 사전학습 특징 비교

## 결과 · 2026-11-04

기존 사람 판정 105개는 보존했다. UNSURE 15개를 제외한 과거 학습 61개·진단 29개를 그대로 비교했다. 두 cohort의 원본 사진은 44장/13장으로 정확히 같은 사진은 겹치지 않지만 실제 개체 독립성은 확인되지 않았다. AI 보조 판정도 포함돼 아래 수치는 **내부 개발 비교**다. 새로운 독립 검증이나 자동 분할부터의 최종 앱 정확도가 아니다.

| 모델 | 학습 정답 | 진단 정답 | macro-F1 | VG recall | HI recall | HE recall |
|---|---:|---:|---:|---:|---:|---:|
| 기존 crop-stage-v001 | 40/61 | 15/29 (51.7%) | 0.4903 | 5/10 | 8/12 | 2/7 |
| 기존 특징+head 추가 적합 | 61/61 | 17/29 (58.6%) | 0.5416 | 4/10 | 11/12 | 2/7 |
| 고정 DINOv2 전체 개체 | 61/61 | 23/29 (79.3%) | 0.7880 | 9/10 | 9/12 | 5/7 |
| 고정 DINOv2 전체+중앙 | 61/61 | 23/29 (79.3%) | 0.7963 | 8/10 | 9/12 | 6/7 |

추가 head 적합은 학습 사례를 구분할 수 있음을 보여주지만 진단 개선은 작다. 원래의 증강·최적화량·학습 조건 중 한 가지를 실패 원인으로 확정하지 않는다. DINO 후보는 backbone과 분류 방식이 함께 바뀌었으므로 사전학습 단독의 인과 효과를 측정한 실험은 아니다. 두 후보 모두 과거 오류 11개를 고쳤고 과거 정답 3개를 새로 틀렸다.

중앙 입력은 HE 한 개를 더 맞히고 VG 한 개를 더 틀렸다. 29개 결과와 작은 F1 차이로 최종 모델을 결정하지 않는다. 학습 100%와 보정되지 않은 출력 점수도 일반화 성능이 아니다. 기존 .60 기준의 출력/그중 정답/유보는 기존 4/3/25, 추가 적합 28/16/1, DINO 전체 27/22/2, 전체+중앙 25/22/4다. 일부 출력의 정확도를 전체 정확도로 표시하지 않는다.

## 고정한 조건

- 학습 전에 run/plan.json에 ID·라벨/모델/원본 기록 해시·후보·최적화 조건을 저장했다. 모든 후보를 적합한 뒤 진단 지표를 계산했다. 원래 예측은 singleton 순전파로 90개 모두 argmax가 재현됐다.
- 추가 적합: 기존 encoder 고정, 기존 head 초기값, 증강/Dropout 없이 61개 전체 batch 500회, AdamW lr .001·weight decay .01·클래스 가중 CE. 200회부터 학습 정답 61개였으나 고정 500회 결과를 사용했다.
- DINO: 표준 ViT-S/14 encoder 고정·eval, 224 RGB 입력, CLS 384차원. 기존 masked_crop/tensor_image 전처리를 공유한다. 중앙은 bbox 중심·긴 변의 절반인 정사각형을 영상 경계로 제한하고 마스크 밖을 중립색으로 바꾼다. 중심이 가려지거나 빗나갈 수 있으며 실제 결구부 정답이 아니다. 원본 이상의 해상도를 복원하지 않는다.
- 전체 384차원 / 전체+중앙 768차원. 학습 자료만으로 채널 평균·표준편차를 구한다. 0 분산 scale은 1이다. float64 CPU 선형 softmax, 클래스 균형 가중 CE + .5×.01×weight 제곱합, bias 패널티 없음. 가중치/절편 0 초기화, LBFGS lr1·max_iter300·max_eval600·strong_wolfe, tolerance_grad 1e-7·tolerance_change 1e-9.
- 모든 설정과 마지막 결과를 고정하고 29개에서 정규화 강도·횟수·유보 기준을 탐색하지 않았다. 파일명·날짜·폴더·bed·카메라·일차는 예측 입력에 없다. 2작기 이미지는 이번 학습/단계 진단에 사용하지 않았다. 이전 2작기 일차 시험은 이미 소비된 상태다.

실제 코드 해시를 계획에 자동 기록하는 필드는 최초 실행 후 추가됐다. v001의 계획은 덮어쓰지 않고 별도 execution-provenance.json에 사후 기록임을 명시했다. 숫자를 바꾸는 추가 학습·진단 재선택은 하지 않았다.

## 로컬 재현과 추론

기존 model 의존성인 torch/torchvision과 기본 numpy/Pillow를 사용했다. 기존 패키지는 변경하지 않았고 xFormers 없이 공식 fallback이 작동했다. 보고서 그림에는 report 추가 의존성을 사용한다. 새 PC의 깨끗한 환경 설치는 별도 확인이 필요하다.

```powershell
python scripts/prepare-dino-backbone.py --out models/dinov2-vits14-20231201
python -m lettuce_ai.stage_development --config config/local-stage-pretrained-v001.json
python scripts/check-dino-stage.py --config config/local-stage-pretrained-v001.json
python scripts/report-stage-development.py --config config/local-stage-pretrained-v001.json
```

준비 스크립트는 공식 코드/가중치를 내려받기만 한다. 기존 다운로드·run·보고서는 덮어쓰지 않는다. 새 실험은 새 폴더로 지정한다. 로컬 설정은 Git 제외하며 다음 필드를 채운다.

```json
{
  "experiment_kind": "post_test_stage_development",
  "source_config": "config/local-stage-v001.json",
  "run_dir": "runs/stage-pretrained-v001",
  "report_dir": "reports/stage-pretrained-v001",
  "backbone_dir": "models/dinov2-vits14-20231201",
  "device": "cuda",
  "additional_protected_files": []
}
```

실제 v001 설정에는 기존 일차 모델과 정답 파일도 보호 목록으로 넣었다. 새 개발 어댑터는 과거 cohort를 보존하면서 독립성 없음·단계 개발 목적을 명시한다. 기존 학습 함수의 실제 개체 식별 guard는 변경하지 않았다. 중복 ID/개체, 사람 라벨/역할 변경, 정확히 같은 사진의 역할 중복, 원본 해시·COCO 연결 오류를 거부한다.

```python
from lettuce_ai.dino_stage import DinoStagePredictor

predictor = DinoStagePredictor(
    "runs/stage-pretrained-v001/whole.pth",
    "models/dinov2-vits14-20231201",
    device="cpu", allow_research=True,
)
outputs = predictor.predict(image, masks, boxes_xyxy)
```

모델 카드·head·backbone·vendor 소스 해시를 확인하고 로컬 코드에서 pretrained=False로 생성한 뒤 weights_only=True로 가중치를 읽는다. 재추론 중 네트워크가 필요 없다. .60 미만은 stage=None과 candidate를 따로 반환하며 점수는 미보정이다. 두 후보 각각 첫 VG/HI/HE 진단 사례에서 다운로드 함수를 차단한 CPU 재추론을 수행했다. GPU 실험과 예측 단계가 모두 같고 최대 점수 차이는 약 3.36e-6이다. 이는 정확도 추가 평가가 아닌 저장/로드 계약 검사다.

## 라이선스와 보관

일반 DINOv2 ViT-S/14만 사용한다. 공식 코드 revision은 `2302b6bf46953431b969155307b9bed152754069`이며 [고정 LICENSE](https://github.com/facebookresearch/dinov2/blob/2302b6bf46953431b969155307b9bed152754069/LICENSE)와 [고정 모델 카드](https://github.com/facebookresearch/dinov2/blob/2302b6bf46953431b969155307b9bed152754069/MODEL_CARD.md)는 코드/가중치에 Apache License 2.0을 명시한다. XRay/Cell 등의 별도 모델은 사용하지 않는다. 공식 URL·코드·가중치 SHA-256·소스/고지 해시는 로컬 artifact.json에 있다. 기업 전달 시 해당 vendor LICENSE/NOTICE/모델 카드, 변경 사항 고지와 의존성 조건을 함께 보관하고 기관 데이터·전체 프로젝트의 재배포 권리는 별도 확인한다. delivery_license_reviewed는 false다.

다운로드와 모든 이미지 처리는 로컬에서 수행했다. 이미지·라벨·가중치·CSV·보고서는 Git 제외다. 원격 저장소 변경과 앱 기본 모델 교체는 하지 않았다.

## 다음 단계

고정 DINO 특징을 후속 후보로 유지한다. 두 방식의 공통 오류 5개를 포함해 HI/HE 경계·가림·조각·중심 위치 문제를 구분하되 기존 사람 판정을 자동 변경하지 않는다. 새 촬영 조건과 경계 형태에서 필요한 라벨을 선별 확장하고 AI 제안 보기 전 판정을 기록한다. 기존 진단 자료를 수정해서 독립 시험이라고 부르지 않는다. 자동 검출 마스크의 실제 개체 대응과 신규 독립 사진의 단계 성능을 확인한 뒤 시연 앱 후보 연결을 판단한다.

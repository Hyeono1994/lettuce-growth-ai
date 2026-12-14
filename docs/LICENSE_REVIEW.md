# 의존성·기업 납품 라이선스 검토

## 2026-11-04 · 일반 DINOv2 단계 분류 후보

단계 분류용 고정 특징 후보로 일반 DINOv2 ViT-S/14를 검토했다. [공식 모델 카드](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)·[README](https://github.com/facebookresearch/dinov2/blob/main/README.md)·[LICENSE](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)에서 일반 DINOv2 코드/가중치의 Apache 2.0 표기를 확인했다. 같은 저장소의 XRay-DINO·Cell-DINO 등 별도 모델의 비상업 조건과 구분한다. 아직 다운로드·설치·실행하지 않았다. 실제 사용 시 선택한 코드 revision·모델 파일·해시·고지·의존성을 고정하며 이 확인만으로 프로젝트 전체의 납품 권리가 승인된 것은 아니다. [단계 개선 계획](STAGE_IMPROVEMENT_PLAN.md)을 따른다.

확인일: 2026-10-29. 아래는 공식 원문을 기준으로 작성한 기술 도입 기록이다. 프로젝트·데이터 권리와 계약 조건까지 승인되었다는 뜻은 아니다.

| 항목 | 확인 내용 | 현재 결정 |
|---|---|---|
| Torchvision 구현 | BSD 3-Clause. 소스/바이너리 재배포 시 저작권·조건·면책 고지 보존 | Mask R-CNN baseline 후보 |
| Torchvision 사전학습 모델 | 공식 문서가 학습 데이터에서 파생한 별도 사용 조건 검토를 요구 | `weights=None`, `weights_backbone=None`, 자동 다운로드 비활성 |
| pycocotools 평가 도구 | 공식 PyPI metadata의 FreeBSD 라이선스, Windows wheel 지원 | 평가용 2.0.11 설치. 납품 시 라이선스 고지 포함 |
| Ultralytics YOLO | 공식 안내에서 AGPL-3.0 공개 조건과 비공개 배포를 위한 Enterprise 옵션 제시 | 의존성에 추가하지 않음. 채택 전 기업 배포 범위·라이선스 확인 |
| 프로젝트 자체 코드 | 사용자·기관·기업의 권리 및 공개 허용 범위 미확정 | 오픈소스 LICENSE를 임의 부여하지 않음 |
| 원본·CVAT·학습 가중치 | 기관/기업의 이용·가공·전달 권리 확인 필요 | 로컬 보존, GitHub 제외 |

공식 근거:

- [Torchvision LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE)
- [Torchvision 모델과 사전학습 가중치 조건](https://docs.pytorch.org/vision/stable/models.html)
- [Mask R-CNN 모델 사양](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html)
- [Ultralytics 라이선스 안내](https://www.ultralytics.com/license)
- [CVAT Mask RLE 사양](https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/)
- [pycocotools 공식 배포·라이선스 metadata](https://pypi.org/project/pycocotools/)

납품 전 고정해야 할 항목: 실제 설치 패키지·버전과 전체 의존성 고지, 사전학습 가중치 이름·출처·체크섬·조건, 학습 데이터 사용 근거, 모델 재배포 범위, CPU/GPU 런타임 조건. 현재 프로젝트의 의존성 범위는 개발용이며 최종 납품 라이선스 심사를 대체하지 않는다.

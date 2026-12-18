# 설치·모델 등록·기업 전달 초안

현재 로컬에는 단일 양상추 분할 연구용 가중치가 있다. `--research`로 pilot 모델을 연결하되 납품 승인은 false로 유지한다. 해당 앱은 실제 단계·일차를 생성하지 않는다. 성장단계 모델 등록에는 `individual_growth_stage_verified=true`가 필요하며 날짜·폴더 라벨 모델은 사용할 수 없다. [현재 단일 분할 모델과 실행](BINARY_SEGMENTATION.md)을 확인한다. 아래 3단계 등록 구조는 향후 개체별 정답 검수 후 적용한다.

현재 버전은 실행 가능한 앱 골격이며 학습 모델은 포함하지 않는다. 앱 설치·실행은 README를 따른다. 모델 없이 사진을 업로드하면 원본 미리보기와 ‘학습 모델 미등록’ 안내만 보인다. 이 상태에서 검출 개체 수 0을 실제 분석값으로 표시하거나 빈 CSV를 실제 분석 결과로 내려받게 하지 않는다.

모델 등록은 로컬 `models/stage.pth`와 `models/stage.model-card.json`을 함께 준비한다. 가중치는 `torch.save(model.state_dict(), path)` 형식의 해당 Mask R-CNN 4클래스 state_dict여야 한다. 전체 Python 객체를 저장한 pickle checkpoint는 받지 않는다. 신뢰할 수 있는 내부 학습 산출물만 사용한다.

model card 필수 구조(빈 항목은 실제 학습 후 작성):

```json
{
  "architecture": "torchvision_maskrcnn_resnet50_fpn",
  "classes": {"1": "VG", "2": "HI", "3": "HE"},
  "trained": false,
  "delivery_license_reviewed": false,
  "weights_sha256": "",
  "model_version": ""
}
```

`trained`와 납품 라이선스 확인이 true이고 체크섬·구조가 일치해야 앱이 가중치를 불러온다. 이는 등록 누락 방지용이며 권리·정확성을 자동 인증하는 기능은 아니다. 후속 학습 파이프라인이 데이터 버전·split 해시·패키지 버전·seed·하이퍼파라미터·평가 결과·제한사항을 model card에 추가해야 한다.

납품 구성: stage model / age model(학습 후) / 추론 코드 / 앱 / 설치 버전 잠금 / 모델 카드 / 단계·일차 별도 성능표 / 제3자 라이선스 고지 / 담당자용 매뉴얼. ONNX 내보내기는 대상 기업의 연동 규격을 확인한 뒤 구현·동등성 시험한다. 현재 ONNX 지원을 보장하지 않는다.

동작 확인 순서: 모델 미등록 안내 → 이미지 미리보기 → 실제 검증 모델 등록 → 마스크/단계/신뢰도 표시 → 결과 표와 CSV 행 일치 → 일차 미제공 표시 → 회귀 모델 연결 후 기준·오차 확인. 실제 농기원 이미지가 포함된 시연 자료의 외부 공유는 별도 확인한다.

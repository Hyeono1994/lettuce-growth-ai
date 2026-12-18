# AI 초안과 개체별 형태 검수

기존 날짜·폴더 라벨을 개체별 정답으로 쓰지 않기 위한 검수 도구다. 제공된 형태 기준에 따라 crop의 중앙 어린잎·컵 모양·결구 형태를 읽어 작성한 AI 초안을 사람이 확인한다. 이 초안은 학습된 생육단계 모델의 예측값이 아니며 불확실성 낮음·중간·높음은 보정된 확률이 아니다. 사진으로 단단함·생체중·생육일차를 확정하지 않는다.

## 화면 사용

1. 보라색 윤곽선 안의 개체를 보고 필요하면 전체 사진에서 위치를 확인한다.
2. 학습용 후보는 초안·근거·관찰 한계가 표시된다. 다르면 단계를 수정한다.
3. 독립판정 권장 예시는 AI 초안이 접혀 있고 단계가 비어 있다. 먼저 선택하면 최초 판정이 별도 기록된다. AI 초안은 버튼으로 볼 수 있으며 먼저 본 사실도 기록한다.
4. 중앙부가 가렸거나 어둠·과노출로 불명확하면 `UNSURE`(판정 유보)를 선택한다. 네 번째 생육단계가 아니다.
5. 각 개체에서 **이 판정 확인**을 눌러야 관찰 정답 칸을 내보낸다. 판정이나 메모를 수정하면 다시 확인한다.
6. **검수 결과 CSV 저장**으로 결과를 저장한다. 브라우저 임시 저장은 같은 브라우저에서만 유지되며 CSV를 대신하지 않는다. 결과 CSV를 화면으로 가져오는 기능은 아직 없다.

AI 초안만 선택된 초기 상태에서는 `observed_stage`가 비어 있고 `human_confirmed=false`다. 화면의 유보 수는 사람이 확인한 유보 수이며 AI 초안 유보 수와 다르다. CSV는 화면 필터와 관계없이 미확인 항목을 포함한 전체 개체를 저장한다.

## 생성과 검증

실제 이미지·초안 JSON·검수 CSV·source mapping은 Git에 넣지 않는다. 입력은 `review_id`로 일치하는 원본 검수 목록, `crops/`, `contexts/` 및 별도 초안 JSON이다. 기존 출력 폴더나 사람 판정이 있는 원본으로는 새 화면을 만들지 않는다.

```powershell
python -m lettuce_ai.review build --source-dir <기존_검수_폴더> --proposals-json <로컬_초안.json> --out-dir <새_검수_폴더>
python -m http.server 8766 --bind 127.0.0.1 --directory <검수_상위_폴더>
python -m lettuce_ai.review validate --csv <내보낸_검수.csv> --mapping <새_검수_폴더/source_mapping.csv>
```

초안 JSON의 `proposals` 배열에는 `review_id`, `ai_proposed_stage`(VG/HI/HE/UNSURE), `ai_uncertainty`(낮음/중간/높음), `ai_reason`, `ai_limits`를 기록한다. 관찰 정답이나 사람 확인을 초안에서 지정할 수 없다. 화면에는 촬영일·폴더 참조 라벨을 전달하지 않는다. 이미지·위치 사진·원본 ID·초안이 바뀌면 임시 저장 식별자도 달라진다.

CSV 검증기는 원본 ID 및 고정 train/validation 역할, 중복·누락, 명시적 확인, 최초 판정 기록의 일관성을 검사한다. 확인된 VG/HI/HE **후보**, 확인된 유보, 미확인을 따로 센다. CSV 형식 검증은 생물학적 정답 검증이나 학습 승인이 아니다. 원본 마스크와 개체 ID 대응·형태 기준 합의가 추가로 필요하다.

## 학습과 평가의 분리

AI 초안과 사람이 AI를 보고 동의한 최종 판정을 독립 평가 정답으로 자동 사용하지 않는다. 검증용 최초 판정은 별도 보존하되, 평가에 쓰기 전에 충분한 표본과 독립 전문가 판정·경계 사례 합의를 준비한다. 화면 사용 기록만으로 독립성이나 전문성을 보장할 수는 없다. 기존 train/validation 역할은 바꾸지 않으며 2작기 test는 계속 보존한다.

이 도구는 데이터를 학습 파일로 변환하거나 모델을 재학습하지 않는다. 실제 검수 결과를 확인한 뒤 별도 버전의 개체 라벨과 출처를 만들고, 분할 검수 후 단계 분류 학습을 진행한다. 마스크 품질·단계 분류·일차 회귀는 계속 따로 평가한다.

이번 기능은 Python 합성 테스트와 Node.js의 합성 화면 상태 시험으로 확인했다. Node.js가 없으면 화면 상태 시험만 건너뛰므로 개발 검증 기록에 해당 여부를 남긴다.

## 후속 검수 묶음

`review_batch`는 고정 split의 train/validation에서 새 polygon을 고른다. 과거 검수 기록의 이미지·polygon 조합과 review ID를 재사용하지 않는다. 작기 1만 허용하며 같은 재배 그룹이 train/validation에 있거나 이전 소속이 달라지면 중단한다. 원본 이미지 해시를 검사하고, 너무 작거나 사진 경계에서 잘린 bbox를 우선 제외한다. 가림·마스크 완전성은 여전히 사람의 확인이 필요하다.

```powershell
python -m lettuce_ai.review_batch --config config/local-yolo-pilot.json --previous data/reviewed/stage-human-v001/reviewed-instances.json --out-dir reports/new-review-assets --train-per-period 20 --val-per-period 5 --id-start 31
python -m lettuce_ai.review build --source-dir reports/new-review-assets --proposals-json reports/new-visual-proposals.json --out-dir <새_검수_폴더> --reference-manifest data/reviewed/stage-human-v001/reviewed-instances.json --reference-images <이전_검수_사진_폴더>
```

위 수량은 촬영 기간별 **추출 수량**이다. 실제 VG/HI/HE 개체 수량을 뜻하지 않는다. 서로 다른 polygon이 같은 사진에 있을 수 있어 crop 수를 독립 사진 수로 보고하지 않는다. 추출 도구는 AI 초안을 생성하지 않는다. 초안은 새 개체의 실제 사진을 읽어 별도 JSON에 작성한다. 이전 개체의 정답을 같은 날짜·폴더·베드의 다른 개체로 전파하지 않는다.

참고 사례는 이전 기록에서 사람이 확인한 학습용 VG/HI/HE만 단계별 최대 2개를 사용한다. 평가용 판정은 참고 화면에 표시하지 않는다. 참고 이미지까지 새 화면의 저장 식별자에 연결한다. 새 CSV는 `dataset_id`와 파일명 구분값을 포함하고 원래 묶음과 다르면 검증이 실패한다. 과거 v3의 식별자 없는 CSV도 기존 검증 경로에서 읽을 수 있으나 새 묶음과 혼용하지 않는다.

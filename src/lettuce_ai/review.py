"""Build AI-assisted review pages without turning proposals into training truth."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import shutil
from pathlib import Path

from .data import digest, read_csv, write_json

STAGES = {"VG", "HI", "HE", "UNSURE"}
UNCERTAINTY = {"낮음", "중간", "높음"}


def validate_proposals(proposals, mapping):
    rows = proposals["proposals"]
    expected = {r["review_id"] for r in mapping}
    found = set()
    for row in rows:
        key = row["review_id"]
        if not re.fullmatch(r"review_\d{3,}", key) or key in found:
            raise ValueError("invalid or duplicate review id")
        found.add(key)
        if row["ai_proposed_stage"] not in STAGES or row["ai_uncertainty"] not in UNCERTAINTY:
            raise ValueError("invalid proposal stage/uncertainty")
        if not row.get("ai_reason", "").strip() or not row.get("ai_limits", "").strip():
            raise ValueError("visual reason and observation limits are required")
        if row.get("observed_stage") or row.get("human_confirmed"):
            raise ValueError("AI proposals must not contain confirmed human labels")
    if found != expected or len(expected) != len(mapping):
        raise ValueError("proposal/source review ids do not match")
    if any(r.get("observed_stage") or r.get("review_status") not in {"", "pending"} for r in mapping):
        raise ValueError("source contains human work; preserve it instead of rebuilding")
    if any(r["split_role"] not in {"train", "val"} for r in mapping):
        raise ValueError("review examples must keep their train/validation roles")


def build(source_dir, proposals_path, out_dir, reference_manifest=None, reference_images=None):
    source, out = Path(source_dir).resolve(), Path(out_dir).resolve()
    if out.exists():
        raise ValueError("output exists; existing human review must be preserved")
    mapping = read_csv(source / "source_mapping.csv")
    proposals = json.loads(Path(proposals_path).read_text(encoding="utf-8"))
    validate_proposals(proposals, mapping)
    reference_rows = []
    if bool(reference_manifest) != bool(reference_images):
        raise ValueError('both reference manifest and image folder are required')
    if reference_manifest:
        previous = json.loads(Path(reference_manifest).read_text(encoding='utf-8'))['records']
        original = {r['review_id']: r for r in read_csv(Path(reference_images) / 'source_mapping.csv')}
        targets = {(r.get('image_id'), str(r.get('polygon_annotation_id'))) for r in mapping}
        for stage in ('VG', 'HI', 'HE'):
            eligible = sorted((r for r in previous if r['split_role'] == 'train' and r['human_confirmed'] is True and r['observed_stage'] == stage), key=lambda r: r['review_id'])
            for row in eligible[:2]:
                key = row['review_id']
                if not re.fullmatch(r'review_\d{3,}', key):
                    raise ValueError('invalid reference id')
                ref = original[key]
                identity = (row['image_id'], str(row['polygon_annotation_id']))
                if identity in targets or identity != (ref['image_id'], str(ref['polygon_annotation_id'])) or ref['split_role'] != 'train':
                    raise ValueError('reference identity/role mismatch or current target overlap')
                path = Path(reference_images) / 'crops' / f'{key}.jpg'
                reference_rows.append({'review_id': key, 'stage': stage, 'path': path, 'sha256': digest(path)})
        if not reference_rows:
            raise ValueError('no confirmed training references available')
    by_id = {r["review_id"]: r for r in proposals["proposals"]}
    items = []
    for record in mapping:
        key = record["review_id"]
        for folder in ("crops", "contexts"):
            if not (source / folder / f"{key}.jpg").is_file():
                raise ValueError("review image/context missing")
        items.append({**by_id[key], "split_role": record["split_role"]})
    binding = [{"review_id": r["review_id"], "image_id": r.get("image_id"),
                "polygon_annotation_id": r.get("polygon_annotation_id"),
                "crop_sha256": digest(source / "crops" / f"{r['review_id']}.jpg"),
                "context_sha256": digest(source / "contexts" / f"{r['review_id']}.jpg")} for r in mapping]
    dataset_binding = {"items": items, "source_binding": binding}
    if reference_rows:
        dataset_binding['references'] = [{k: v for k, v in r.items() if k != 'path'} for r in reference_rows]
    dataset_hash = hashlib.sha256(json.dumps(dataset_binding, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    out.mkdir(parents=True)
    for folder in ("crops", "contexts"):
        (out / folder).mkdir()
        for row in mapping:
            shutil.copy2(source / folder / f"{row['review_id']}.jpg", out / folder / f"{row['review_id']}.jpg")
    shutil.copy2(source / "source_mapping.csv", out / "source_mapping.csv")
    cards = []
    labels = {"VG": "VG · 생장기", "HI": "HI · 결구개시기", "HE": "HE · 결구비대기", "UNSURE": "판정 유보"}
    references = ''
    if reference_rows:
        (out / 'references').mkdir()
        examples = []
        for row in reference_rows:
            key = row['review_id']
            shutil.copy2(row['path'], out / 'references' / f'{key}.jpg')
            examples.append(f'<figure><img src="references/{key}.jpg" alt="사람 확인 기준 사례 {key}"><figcaption>{labels[row["stage"]]} · {key}<br>사람이 확인한 학습용 사례</figcaption></figure>')
        references = '<details class="references"><summary>1차에서 확인한 기준 사례 보기</summary><p>이전에 사람이 확인한 학습용 사례입니다. 새 개체의 단계는 중앙 잎 형태를 보고 따로 판정해 주세요. 평가용 사례는 여기에 포함하지 않았습니다.</p><div class="reference-grid">' + ''.join(examples) + '</div></details>'
    for row in items:
        key = row["review_id"]
        blind = row["split_role"] == "val"
        options = '<option value="">판정을 선택해 주세요</option>' + ''.join(
            f'<option value="{value}">{label}</option>' for value, label in labels.items())
        cards.append(f'''<article id="{key}" data-role="{row['split_role']}"><h2>{key} <small>{'독립판정 권장 예시' if blind else '학습용 후보 검수'}</small></h2>
<img src="crops/{key}.jpg" alt="{key} 보라색 윤곽선 안 대상 개체"><a href="contexts/{key}.jpg" target="_blank" rel="noopener">전체 사진에서 위치 보기</a>
<div class="proposal" data-proposal="{key}"{' hidden' if blind else ''}><b>AI 초안: {labels[row['ai_proposed_stage']]}</b><span class="uncertainty">불확실성 {row['ai_uncertainty']}</span><p>{html.escape(row['ai_reason'])}</p><p class="muted">관찰 한계: {html.escape(row['ai_limits'])}</p></div>
<button class="hint" data-hint="{key}"{' hidden' if not blind else ''}>AI 초안 보기</button>
<p class="blind-note"{' hidden' if not blind else ''}>초안을 보기 전에 먼저 선택하면 최초 독립 판정이 별도로 기록됩니다.</p>
<label>최종 관찰 단계<select data-stage="{key}">{options}</select></label>
<label>판단 근거·수정 메모<input data-note="{key}" placeholder="필요한 경우 입력"></label>
<button data-confirm="{key}">이 판정 확인</button><span data-status="{key}" class="pending">확인 대기</span></article>''')
    template = (Path(__file__).parent / "static/stage_review.html").read_text(encoding="utf-8")
    payload = json.dumps({"items": items, "dataset_id": dataset_hash}, ensure_ascii=False).replace("<", "\\u003c")
    document = template.replace("{{CARDS}}", ''.join(cards)).replace("{{REFERENCES}}", references).replace("{{PAYLOAD}}", payload).replace("{{TOTAL}}", str(len(items)))
    (out / "index.html").write_text(document, encoding="utf-8")
    write_json(out / "ai_proposals.json", {**proposals, "dataset_id": dataset_hash, "human_confirmed_count": 0,
                                           "training_applied": False, 'references': dataset_binding.get('references', [])})
    with (out / "ai_proposals.csv").open("w", encoding="utf-8-sig", newline="") as file:
        fields = ["review_id", "ai_proposed_stage", "ai_uncertainty", "ai_reason", "ai_limits"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(items)
    (out / "README.md").write_text(
        "index.html에서 AI 초안과 대상 윤곽선을 확인하세요. 사람이 '이 판정 확인'을 누르기 전에는 observed_stage를 내보내지 않습니다. "
        "검증용 예시는 초안이 접혀 있으며 먼저 판정하면 최초 독립 판정이 기록됩니다. AI를 먼저 보면 그 사실을 CSV에 기록합니다. "
        "확인 후 수정하면 다시 확인해야 합니다. AI 초안·사람 판정·유보를 분리하며 이 파일만으로 학습 정답이 자동 승인되지 않습니다. "
        "원래 검수 화면과 파일은 변경하지 않았습니다. 결과 CSV를 저장하세요.\n", encoding="utf-8")
    return {"items": len(items), "human_confirmed": 0, "dataset_id": dataset_hash}


def validate_export(csv_path, mapping_path):
    expected = {r["review_id"]: r for r in read_csv(mapping_path)}
    rows = read_csv(csv_path)
    if any('dataset_id' in r for r in rows):
        metadata = json.loads((Path(mapping_path).parent / 'ai_proposals.json').read_text(encoding='utf-8'))
        if any(r.get('dataset_id') != metadata['dataset_id'] for r in rows):
            raise ValueError('CSV belongs to a different review dataset')
    seen, confirmed, unsure, blind, pending = set(), 0, 0, 0, 0
    for row in rows:
        key = row["review_id"]
        if key not in expected or key in seen or row["split_role"] != expected[key]["split_role"]:
            raise ValueError("review id or frozen train/validation role mismatch")
        seen.add(key)
        if row.get("human_confirmed") not in {"true", "false"}:
            raise ValueError("explicit human confirmation field required")
        if row.get("blind_first_choice_recorded") not in {"true", "false"} or row.get("ai_seen_before_first_choice") not in {"true", "false"}:
            raise ValueError("explicit AI-exposure and blind-first fields required")
        if row["human_confirmed"] == "false":
            if row.get("observed_stage"):
                raise ValueError("unconfirmed AI draft cannot be a human observed-stage label")
            pending += 1
            continue
        stage = row["observed_stage"]
        if stage not in STAGES:
            raise ValueError("invalid human observed stage")
        if row.get("draft_stage") != stage:
            raise ValueError("confirmed stage differs from selected draft")
        confirmed += 1
        unsure += stage == "UNSURE"
        if row["split_role"] == "val" and row.get("blind_first_choice_recorded") == "true":
            if row.get("first_human_stage") not in STAGES or row["ai_seen_before_first_choice"] != "false":
                raise ValueError("blind-first record requires a valid first stage")
            blind += 1
    if seen != set(expected):
        raise ValueError("CSV must include all review ids, including pending rows")
    return {"rows": len(rows), "human_confirmed": confirmed, "confirmed_unsure": unsure,
            "confirmed_stage_candidates": confirmed - unsure, "pending": pending,
            "validation_blind_first_records": blind, "training_applied": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("--source-dir", required=True)
    p.add_argument("--proposals-json", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument('--reference-manifest')
    p.add_argument('--reference-images')
    p = sub.add_parser("validate")
    p.add_argument("--csv", required=True)
    p.add_argument("--mapping", required=True)
    args = parser.parse_args()
    try:
        result = build(args.source_dir, args.proposals_json, args.out_dir, args.reference_manifest, args.reference_images) if args.command == "build" else validate_export(args.csv, args.mapping)
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Stage review stopped: {exc}\n")


if __name__ == "__main__":
    main()

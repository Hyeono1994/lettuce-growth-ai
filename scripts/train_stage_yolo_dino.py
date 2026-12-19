"""Train and evaluate a frozen DINOv2 ViT-S/14 stage classifier adapted to YOLO11s-seg auto-masks.

Strict rules:
- Uses ONLY explicit human-confirmed per-plant labels from data/reviews/stage-combined-v001.json.
  Date/folder bulk labels are NEVER used.
- Trains on train_ids (61) with paired annotation + matched YOLO auto-mask views (IoU >= 0.50).
- No handcrafted contour/outer-leaf heuristics; pure frozen DINOv2-S/14 384-d CLS embedding + L2 linear head.
- Reports full-pipeline denominator (all_reviewed: correct, wrong, abstain <0.60, unmatched) + human UNSURE (15).
- primary_validation_ids (10) is reported strictly as a development reference with photo-clustering/HE=1 caveats.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from lettuce_ai.data import digest, write_json
from lettuce_ai.dino_stage import encode_crops, fit_linear, load_backbone, probabilities, verify_artifact
from lettuce_ai.evaluation import greedy_mask_matches
from lettuce_ai.inference import Analyzer
from lettuce_ai.stage import CLASSES, masked_crop, partitions
from lettuce_ai.stage_mask_adaptation import paired_training_arrays
from lettuce_ai.stage_mask_audit import (
    BOX_KEYS,
    DETECTION_SCORE,
    MATCH_IOU,
    STAGE_SCORE,
    pipeline_console_summary,
    stage_outcome,
    summarize,
)
from lettuce_ai.training_data import decode_rle
from lettuce_ai.yolo_prepare import roi_rle


def exact_mask_ious(reference_masks: list[np.ndarray], detected_masks: list[np.ndarray]) -> np.ndarray:
    """Compute exact pixel mask IoU matrix without requiring pycocotools."""
    n_ref, n_det = len(reference_masks), len(detected_masks)
    if n_ref == 0 or n_det == 0:
        return np.zeros((n_ref, n_det), dtype=np.float64)
    ref_flat = np.stack([np.asarray(m, dtype=bool).reshape(-1) for m in reference_masks]).astype(np.float32)
    det_flat = np.stack([np.asarray(m, dtype=bool).reshape(-1) for m in detected_masks]).astype(np.float32)
    inter = ref_flat @ det_flat.T
    ref_area = ref_flat.sum(axis=1, keepdims=True)
    det_area = det_flat.sum(axis=1, keepdims=True).T
    union = ref_area + det_area - inter
    return np.where(union > 0, inter / np.maximum(union, 1.0), 0.0).astype(np.float64)


def index_target_polygons(records: list[dict], dataset_root: Path) -> dict[int, dict]:
    """Locate and decode exact annotated polygons for the reviewed 1st-season records."""
    pairs = []
    for sp in ("train", "val"):
        base_img = dataset_root / "images" / sp / "1st"
        base_lbl = dataset_root / "labels" / sp / "1st"
        if not base_img.is_dir():
            continue
        for img_p in base_img.rglob("*.jpg"):
            lbl_p = base_lbl / img_p.parent.name / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                raise ValueError(f"missing label file for {img_p}")
            pairs.append((img_p.parent.name, img_p.stem, img_p, lbl_p))
    pairs.sort(key=lambda item: (item[0], item[1]))
    if not pairs:
        raise ValueError(f"no 1st-season images found under {dataset_root}")

    needed = {r["polygon_annotation_id"]: r for r in records}
    resolved: dict[int, dict] = {}
    ann_id = 0
    size_cache: dict[Path, tuple[int, int]] = {}

    for coco_img_id, (_, stem, img_p, lbl_p) in enumerate(pairs, 1):
        lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        for ln in lines:
            ann_id += 1
            if ann_id not in needed:
                continue
            row = needed[ann_id]
            if img_p not in size_cache:
                with Image.open(img_p) as im:
                    size_cache[img_p] = im.size
            w, h = size_cache[img_p]
            pts = np.array([float(v) for v in ln.split()[1:]], dtype=np.float64).reshape(-1, 2)
            rle, area, bbox = roi_rle(pts, w, h)
            if (stem != row["image_id"] or coco_img_id != row["coco_image_id"]
                    or bbox != row["bbox"] or digest(img_p) != row["image_sha256"]):
                raise ValueError(f"annotation identity mismatch for {row['review_id']} (ann_id={ann_id})")
            resolved[ann_id] = {
                "image_path": img_p,
                "width": w,
                "height": h,
                "rle": rle,
                "area": area,
                "bbox": bbox,
            }

    if set(resolved) != set(needed):
        missing = sorted(set(needed) - set(resolved))
        raise ValueError(f"failed to resolve polygon annotations: {missing[:5]}")
    return resolved


def collect_paired_views(
    rows: list[dict],
    poly_index: dict[int, dict],
    detector: Analyzer,
    backbone,
    torch_device: str,
) -> tuple[list[dict], list[dict]]:
    """Run YOLO11s-seg once per photo, match IoU >= 0.50, and extract frozen DINOv2 embeddings."""
    by_photo: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_photo[row["coco_image_id"]].append(row)

    observations: dict[str, dict] = {}
    photo_stats: list[dict] = []

    for photo_num, (coco_id, photo_rows) in enumerate(sorted(by_photo.items()), 1):
        first_info = poly_index[photo_rows[0]["polygon_annotation_id"]]
        img_path = first_info["image_path"]
        with Image.open(img_path) as raw:
            if raw.getexif().get(274, 1) != 1:
                raise ValueError("unexpected EXIF orientation on reviewed source photo")
            image = ImageOps.exif_transpose(raw).convert("RGB")

        ref_masks, ref_boxes = [], []
        for row in photo_rows:
            info = poly_index[row["polygon_annotation_id"]]
            ref_masks.append(decode_rle(info["rle"], info["width"], info["height"]))
            x, y, w, h = info["bbox"]
            ref_boxes.append((float(x), float(y), float(x + w), float(y + h)))

        detections, auto_masks = detector.detect(image, DETECTION_SCORE)
        auto_boxes = [tuple(det[k] for k in BOX_KEYS) for det in detections]
        ious = exact_mask_ious(ref_masks, auto_masks)
        matches = dict(greedy_mask_matches(ious, MATCH_IOU))

        photo_stats.append({
            "photo_number": photo_num,
            "image_id": photo_rows[0]["image_id"],
            "reviewed": len(photo_rows),
            "matched": len(matches),
            "detected": len(auto_masks),
            "without_reviewed_match": len(auto_masks) - len(matches),
        })

        crops, keys = [], []
        for g_idx, row in enumerate(photo_rows):
            rid = row["review_id"]
            p_idx = matches.get(g_idx)
            entry = {
                "review_id": rid,
                "image_id": row["image_id"],
                "truth": row["observed_stage"],
                "detection_id": detections[p_idx]["instance_id"] if p_idx is not None else None,
                "detection_score": detections[p_idx]["score"] if p_idx is not None else None,
                "mask_iou": float(ious[g_idx, p_idx]) if p_idx is not None else None,
                "best_iou": float(ious[g_idx].max()) if len(auto_masks) else None,
                "features": {},
            }
            observations[rid] = entry
            crops.append(masked_crop(image, ref_masks[g_idx], ref_boxes[g_idx]))
            keys.append((entry, "annotation"))
            if p_idx is not None:
                crops.append(masked_crop(image, auto_masks[p_idx], auto_boxes[p_idx]))
                keys.append((entry, "automatic"))

        embeddings = encode_crops(backbone, crops, torch_device)
        for (entry, view_name), emb in zip(keys, embeddings, strict=True):
            entry["features"][view_name] = emb

    return [observations[r["review_id"]] for r in rows], photo_stats


def score_arm(records: list[dict], arm_key: str, head: dict, view_name: str) -> None:
    indices = [i for i, rec in enumerate(records) if view_name in rec["features"]]
    preds = {}
    if indices:
        feats = np.stack([records[i]["features"][view_name] for i in indices])
        for idx, probs in zip(indices, probabilities(feats, head), strict=True):
            cand = CLASSES[int(probs.argmax())]
            score = float(probs.max())
            preds[idx] = {
                "stage": cand if score >= STAGE_SCORE else None,
                "stage_candidate": cand,
                "stage_score": score,
                "probabilities": dict(zip(CLASSES, map(float, probs))),
            }
    for i, rec in enumerate(records):
        p = preds.get(i)
        rec[f"{arm_key}_outcome"] = stage_outcome(rec["truth"], p)
        rec[f"{arm_key}_predicted"] = p["stage"] if p else None
        rec[f"{arm_key}_candidate"] = p["stage_candidate"] if p else None
        rec[f"{arm_key}_score"] = p["stage_score"] if p else None


def full_pipeline_class_metrics(records: list[dict], arm_key: str) -> dict:
    """Compute 3x5 confusion matrix (GT x [VG, HI, HE, abstain, unmatched]) and per-stage P/R/F1."""
    cols = ("VG", "HI", "HE", "abstain", "unmatched")
    matrix = {gt: {c: 0 for c in cols} for gt in CLASSES}
    for r in records:
        gt = r["truth"]
        outcome = r[f"{arm_key}_outcome"]
        if outcome in ("abstain", "unmatched"):
            matrix[gt][outcome] += 1
        else:
            pred_stage = r[f"{arm_key}_predicted"]
            matrix[gt][pred_stage] += 1

    per_stage = {}
    for stage in CLASSES:
        tp = matrix[stage][stage]
        gt_total = sum(matrix[stage].values())
        emitted_as_stage = sum(matrix[g][stage] for g in CLASSES)
        precision_emitted = tp / emitted_as_stage if emitted_as_stage else 0.0
        recall_full_pipeline = tp / gt_total if gt_total else 0.0
        f1_pipeline = (
            2 * precision_emitted * recall_full_pipeline / (precision_emitted + recall_full_pipeline)
            if (precision_emitted + recall_full_pipeline)
            else 0.0
        )
        per_stage[stage] = {
            "gt_total": gt_total,
            "emitted_predicted": emitted_as_stage,
            "tp": tp,
            "wrong_emitted_from_gt": sum(matrix[stage][c] for c in CLASSES if c != stage),
            "abstain": matrix[stage]["abstain"],
            "unmatched": matrix[stage]["unmatched"],
            "precision_on_emitted": round(precision_emitted, 4),
            "recall_full_pipeline": round(recall_full_pipeline, 4),
            "f1_full_pipeline": round(f1_pipeline, 4),
        }
    macro_f1 = round(sum(v["f1_full_pipeline"] for v in per_stage.values()) / 3.0, 4)
    return {"columns": list(cols), "confusion": matrix, "per_stage": per_stage, "macro_f1_full_pipeline": macro_f1}


def write_stage_report(
    report_path: Path,
    diag_summary: dict,
    diag_class: dict,
    ann_only_summary: dict,
    primary_summary: dict,
    train_match_counts: dict,
    human_unsure_counts: dict,
    primary_photo_counts: dict,
    primary_stage_counts: dict,
) -> None:
    s = diag_summary
    a = ann_only_summary
    lines = [
        "# YOLO11s-seg 자동 마스크 + DINOv2 ViT-S/14 생육단계 파이프라인 평가 보고서 (`STAGE_YOLO_DINO_REPORT.md`)",
        "",
        "- **분할 모델**: 고정 `runs/yolo_seg/lettuce_seg/weights/best.pt` (`0: lettuce` 단일 클래스, `imgsz=1024`, 검출 임계값 `0.50`, 매칭 `IoU >= 0.50`)",
        "- **특징 및 분류기**: 고정 표준 DINOv2 ViT-S/14 (`2302b6bf46953431b969155307b9bed152754069`, 384d `whole` CLS 임베딩, 규칙 기반 윤곽/외엽 휴리스틱 미사용) + 학습 전용 표준화 + 클래스 균형 L2(`0.01`) 선형 분류기 + 고정 유보 임계값 `0.60`",
        "- **라벨 출처**: `data/reviews/stage-combined-v001.json` 사람 확정 개체 라벨만 사용 (기간/폴더 일괄 라벨 일절 미사용)",
        f"- **사람 유보 (`UNSURE`) 별도 집계**: 전체 105건 중 **`{human_unsure_counts['total']}`건** (`train` 역할 `{human_unsure_counts['train']}`건, `val` 역할 `{human_unsure_counts['val']}`건) — 확정 단계 90건(`train` 61건 + `diagnostic_val` 29건)과 분리 보존",
        f"- **학습 개체 자동 마스크 대응률**: 61건 중 **`{train_match_counts['matched']}`건 매칭** (`VG {train_match_counts['VG']}`, `HI {train_match_counts['HI']}`, `HE {train_match_counts['HE']}`)",
        "",
        "---",
        "",
        "## 1. 전체 파이프라인 성능 (`all_reviewed` 분모 = 29건) 및 기존 Mask R-CNN 대비 비교",
        "",
        "> [!IMPORTANT]",
        "> 아래 정확도는 매칭된 일부만 세지 않고 **자동 마스크 기준 전체 파이프라인 분모(`correct + wrong + abstain + unmatched = 29`)**를 사용합니다. 사람 유보(`UNSURE` 15건)도 함께 병기합니다.",
        "",
        "| 파이프라인 / 모델 | 전체 분모 (`total`) | 정답 (`correct`) | 진짜 오판 (`wrong`) | 모델 유보 (`abstain`, <0.60) | 자동 마스크 미대응 (`unmatched`) | 전체 파이프라인 정확도 | 매칭 건수 중 정답 | 사람 유보 (`UNSURE`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| 기존 Mask R-CNN + DINOv2 (적응 전, `STAGE_MASK_ADAPTATION.md`) | 29 | 17 | 10 | 0 | 2 | 58.6% (17/29) | 17/27 (63.0%) | 15 |",
        "| 기존 Mask R-CNN + DINOv2 (마스크 적응 후, `STAGE_MASK_ADAPTATION.md`) | 29 | 22 | 3 | 2 | 2 | 75.9% (22/29) | 22/27 (81.5%) | 15 |",
        f"| YOLO11s-seg + DINOv2 (주석만 학습 대조군, 자동 마스크 추론) | {a['total']} | {a['correct']} | {a['wrong']} | {a['abstain']} | {a['unmatched']} | {100*a['correct']/a['total']:.1f}% ({a['correct']}/{a['total']}) | {a['correct']}/{a['total']-a['unmatched']} ({100*a['correct']/max(1,a['total']-a['unmatched']):.1f}%) | {human_unsure_counts['total']} |",
        f"| **YOLO11s-seg + DINOv2 (마스크 도메인 적응, 확정)** | **{s['total']}** | **{s['correct']}** | **{s['wrong']}** | **{s['abstain']}** | **{s['unmatched']}** | **{100*s['correct']/s['total']:.1f}% ({s['correct']}/{s['total']})** | **{s['correct']}/{s['total']-s['unmatched']} ({100*s['correct']/max(1,s['total']-s['unmatched']):.1f}%)** | **{human_unsure_counts['total']}** |",
        "",
        "---",
        "",
        "## 2. 단계별(`VG`, `HI`, `HE`) 전체 파이프라인 혼동 행렬 및 정밀도/재현율",
        "",
        "### 2.1 혼동 행렬 (행: 사람 확정 단계, 열: 파이프라인 최종 상태)",
        "",
        "| 사람 확정 단계 (GT) | `VG` 예측 | `HI` 예측 | `HE` 예측 | 모델 유보 (`<0.60`) | 자동 마스크 미대응 | 합계 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    cm = diag_class["confusion"]
    for st in CLASSES:
        row_c = cm[st]
        tot = sum(row_c.values())
        lines.append(
            f"| **`{st}`** | {row_c['VG']} | {row_c['HI']} | {row_c['HE']} | {row_c['abstain']} | {row_c['unmatched']} | **{tot}** |"
        )

    lines += [
        "",
        "### 2.2 단계별 정밀도(출력 기준) 및 재현율(전체 파이프라인 분모 기준)",
        "",
        "| 단계 | GT 건수 | 출력 건수 | 정답 (`TP`) | 출력 정밀도 (`Precision`) | 전체 파이프라인 재현율 (`Recall = TP/GT`) | 파이프라인 F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for st in CLASSES:
        ps = diag_class["per_stage"][st]
        lines.append(
            f"| **`{st}`** | {ps['gt_total']} | {ps['emitted_predicted']} | {ps['tp']} "
            f"| {ps['precision_on_emitted']:.4f} | {ps['recall_full_pipeline']:.4f} ({ps['tp']}/{ps['gt_total']}) | {ps['f1_full_pipeline']:.4f} |"
        )
    lines.append(f"\n- **전체 파이프라인 3클래스 Macro-F1**: `{diag_class['macro_f1_full_pipeline']:.4f}`")

    p = primary_summary
    lines += [
        "",
        "---",
        "",
        "## 3. `primary_validation_ids` (10건) 개발 참고 지표 (최종 선정 기준 아님)",
        "",
        "> [!WARNING]",
        f"> `primary_validation_ids` 10건은 5장 사진 중 단일 사진(`bed64_20251209_183212_cam0`)에 5건(50%)이 집중되어 있고(`{primary_photo_counts}`), 단계 구성도 `{primary_stage_counts}`로 **`HE`가 1건뿐**입니다. 최종 모델 선정 기준이 아닌 **개발 참고용**으로만 기록합니다.",
        "",
        f"- **YOLO11s-seg 자동 마스크 기준 (`total={p['total']}`)**: 정답 `{p['correct']}` / 오판 `{p['wrong']}` / 모델 유보 `{p['abstain']}` / 미대응 `{p['unmatched']}` (전체 파이프라인 정확도 `{100*p['correct']/p['total']:.1f}%`)",
        "",
        "---",
        "",
        "## 4. 해석 및 한계",
        "",
        "1. `diagnostic_validation_ids`(29건, 13장 사진)는 1작기 내부 개발 진단 코호트이며 물리적 트레이 독립성이 확인되지 않았고 일부 AI 보조 판정이 포함됩니다. 따라서 본 수치는 엔드투엔드 개발 비교 지표이며 기업 납품용 독립 일반화 정확도로 주장하지 않습니다.",
        "2. 생성된 체크포인트는 `runs/stage_yolo_dino/paired-yolo-dino.pth` 및 `paired-yolo-dino.model-card.json`에 보존했으며, 로컬 웹 앱에서 YOLO11s-seg(`--weights`) + DINOv2 단계(`--stage-weights`) + DAT Ridge(`--age-weights`) 3종 동시 추론과 연동됩니다.",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_training(args: argparse.Namespace) -> dict:
    import torch

    out_dir = Path(args.out_dir)
    if out_dir.exists() and not args.overwrite:
        raise ValueError(f"output directory exists (use --overwrite to rebuild): {out_dir}")

    review_path = Path(args.review_manifest)
    doc = json.loads(review_path.read_text(encoding="utf-8"))
    train_rows, primary_rows, diagnostic_rows = partitions(doc)
    if (len(train_rows), len(diagnostic_rows), len(primary_rows)) != (61, 29, 10):
        raise ValueError("expected frozen 61 train / 29 diagnostic / 10 primary human-confirmed records")

    # Ensure zero exact photo overlap between train and diagnostic roles.
    if {r["image_sha256"] for r in train_rows} & {r["image_sha256"] for r in diagnostic_rows}:
        raise ValueError("exact source photo overlap detected between train and diagnostic cohorts")

    unsure_all = [r for r in doc["records"] if r["observed_stage"] == "UNSURE"]
    human_unsure_counts = {
        "total": len(unsure_all),
        "train": sum(r["split_role"] == "train" for r in unsure_all),
        "val": sum(r["split_role"] == "val" for r in unsure_all),
    }

    seg_weights = Path(args.seg_weights)
    backbone_dir = Path(args.backbone_dir)
    artifact, _, _ = verify_artifact(backbone_dir)

    poly_index = index_target_polygons(train_rows + diagnostic_rows, Path(args.dataset_root))
    torch_device = f"cuda:{args.device}" if str(args.device).strip().isdigit() and torch.cuda.is_available() else (
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    )

    detector = Analyzer(seg_weights, device=args.device, allow_research=True)
    backbone, _ = load_backbone(backbone_dir, torch_device)

    train_obs, train_photo_stats = collect_paired_views(train_rows, poly_index, detector, backbone, torch_device)
    diag_obs, diag_photo_stats = collect_paired_views(diagnostic_rows, poly_index, detector, backbone, torch_device)

    # Fit 1) annotation-only baseline head and 2) paired mask-adaptation head on 1st-season train_ids ONLY.
    x_ann = np.stack([row["features"]["annotation"] for row in train_obs])
    y_ann = np.array([CLASSES.index(row["truth"]) for row in train_obs], dtype=np.int64)
    ann_head, ann_fit = fit_linear(x_ann, y_ann, l2=0.01)

    x_paired, y_paired = paired_training_arrays(train_obs)
    paired_head, paired_fit = fit_linear(x_paired, y_paired, l2=0.01)

    score_arm(diag_obs, "ann_head_auto", ann_head, "automatic")
    score_arm(diag_obs, "paired_annotation", paired_head, "annotation")
    score_arm(diag_obs, "paired_auto", paired_head, "automatic")

    primary_ids = {r["review_id"] for r in primary_rows}
    primary_obs = [r for r in diag_obs if r["review_id"] in primary_ids]

    all_reviewed = {
        "ann_head_auto": summarize(diag_obs, "ann_head_auto"),
        "paired_annotation": summarize(diag_obs, "paired_annotation"),
        "paired_auto": summarize(diag_obs, "paired_auto"),
    }
    primary_summary = summarize(primary_obs, "paired_auto")
    diag_class = full_pipeline_class_metrics(diag_obs, "paired_auto")

    matched_train_by_stage = Counter(r["truth"] for r in train_obs if r["detection_id"] is not None)
    total_train_by_stage = Counter(r["truth"] for r in train_obs)
    train_match_counts = {
        "matched": sum(r["detection_id"] is not None for r in train_obs),
        **{st: f"{matched_train_by_stage[st]}/{total_train_by_stage[st]}" for st in CLASSES},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "paired-yolo-dino.pth"
    torch.save(paired_head, weights_path)

    rel_backbone = backbone_dir.as_posix()
    card = {
        "architecture": "frozen_dinov2_vits14_linear_stage",
        "feature_mode": "whole",
        "classes": list(CLASSES),
        "experiment_kind": "post_test_stage_development",
        "model_version": "stage-yolo11s-dinov2-paired-v001",
        "weights_sha256": digest(weights_path),
        "seg_weights_sha256": digest(seg_weights),
        "backbone_dir": rel_backbone,
        "backbone_weights_sha256": artifact["weights_sha256"],
        "backbone_artifact_sha256": digest(backbone_dir / "artifact.json"),
        "backbone_revision": artifact["revision"],
        "label_source": "human_confirmed_crop_review",
        "review_manifest_sha256": digest(review_path),
        "training_count": len(train_rows),
        "diagnostic_count": len(diagnostic_rows),
        "human_unsure_count": human_unsure_counts["total"],
        "independent_test_evaluated": False,
        "physical_tray_identity_confirmed": False,
        "stage_confidence_calibrated": False,
        "stage_score_threshold": STAGE_SCORE,
        "backbone_stated_license": "Apache-2.0",
        "delivery_license_reviewed": False,
    }
    write_json(weights_path.with_suffix(".model-card.json"), card)

    metrics_payload = {
        "protocol": "yolo11s_seg_automask_paired_dinov2_vits14_linear_l2_0.01",
        "human_unsure": human_unsure_counts["total"],
        "human_unsure_breakdown": human_unsure_counts,
        "train_match_counts": train_match_counts,
        "fit": {"annotation_only": ann_fit, "paired_yolo_dino": paired_fit},
        "all_reviewed": all_reviewed,
        "paired_auto_class_breakdown": diag_class,
        "primary_reference_only": {
            "caveat": "10 records across 5 photos (5 in bed64_20251209_183212_cam0) and only 1 HE; development reference only",
            "summary": primary_summary,
        },
        "photo_stats": {"train": train_photo_stats, "diagnostic": diag_photo_stats},
    }
    write_json(out_dir / "metrics.json", metrics_payload)
    write_json(out_dir / "plan.json", {
        "train_ids": [r["review_id"] for r in train_rows],
        "diagnostic_validation_ids": [r["review_id"] for r in diagnostic_rows],
        "primary_validation_ids_reference_only": [r["review_id"] for r in primary_rows],
        "detection_score": DETECTION_SCORE,
        "match_iou": MATCH_IOU,
        "stage_score": STAGE_SCORE,
        "l2": 0.01,
        "heuristics_used": False,
        "temporal_folder_labels_used": False,
    })

    csv_rows = [{k: v for k, v in rec.items() if k != "features"} for rec in diag_obs]
    with (out_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    write_stage_report(
        Path(args.report),
        diag_summary=all_reviewed["paired_auto"],
        diag_class=diag_class,
        ann_only_summary=all_reviewed["ann_head_auto"],
        primary_summary=primary_summary,
        train_match_counts=train_match_counts,
        human_unsure_counts=human_unsure_counts,
        primary_photo_counts=dict(Counter(r["image_id"] for r in primary_rows)),
        primary_stage_counts=dict(Counter(r["observed_stage"] for r in primary_rows)),
    )

    console = pipeline_console_summary(all_reviewed, human_unsure=human_unsure_counts["total"])
    print(json.dumps(console, ensure_ascii=False, indent=2), flush=True)
    return metrics_payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review-manifest", default="data/reviews/stage-combined-v001.json")
    p.add_argument("--dataset-root", default="data/yolo_single_class")
    p.add_argument("--seg-weights", default="runs/yolo_seg/lettuce_seg/weights/best.pt")
    p.add_argument("--backbone-dir", default="models/dinov2-vits14-20231201")
    p.add_argument("--out-dir", default="runs/stage_yolo_dino")
    p.add_argument("--report", default="reports/STAGE_YOLO_DINO_REPORT.md")
    p.add_argument("--device", default="0")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

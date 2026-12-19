"""Auto-mask DAT regression pipeline using frozen YOLO11s-seg masks.

Strict protocol:
- Model comparison, feature evaluation, and model selection use ONLY 1st-season
  capture-date 5-Fold CV (zero date overlap across folds).
- Filename, capture_date, bed_id, camera_id, and transplant_date are NEVER used
  as predictive features.
- 2nd-season holdout evaluation is strictly separated behind --eval-test and
  runs at most once per frozen artifact.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image

from lettuce_ai.age_model import fit_ridge, regression_metrics, ridge_predict
from lettuce_ai.data import digest, write_json
from lettuce_ai.stage import MEAN, tensor_image

NEUTRAL_RGB = np.array([round(v * 255) for v in MEAN], dtype=np.uint8)

BANDS_1ST = [
    ("early_15_23", 15, 23),
    ("mid_24_33", 24, 33),
    ("late_34_42", 34, 42),
]

GEOM_FEATURE_NAMES = [
    "detected_count",
    "log1p_detected_count",
    "rel_area_mean",
    "rel_area_median",
    "rel_area_std",
    "rel_area_max",
    "rel_area_p75",
    "rel_area_top3_mean",
    "aspect_ratio_mean",
    "aspect_ratio_std",
    "extent_mean",
    "extent_std",
    "solidity_mean",
    "solidity_std",
    "rel_w_mean",
    "rel_h_mean",
]

COLOR_TEXTURE_FEATURE_NAMES = [
    "rgb_r_mean", "rgb_g_mean", "rgb_b_mean",
    "rgb_r_std", "rgb_g_std", "rgb_b_std",
    "hsv_h_mean", "hsv_s_mean", "hsv_v_mean",
    "hsv_h_std", "hsv_s_std", "hsv_v_std",
    "exg_mean", "exg_std",
    "laplacian_var_mean", "laplacian_var_std",
    "center_to_outer_v_ratio", "center_to_outer_g_ratio",
]


def make_date_group_folds(records: list[dict], n_splits: int = 5) -> list[tuple[list[int], list[int], list[str]]]:
    """Deterministic interleaved date-group K-fold split (zero date overlap across folds)."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if any(r["season_id"] != "1st" for r in records):
        raise ValueError("only 1st-season records are allowed in CV; 2nd season is holdout test only")
    unique_dates = sorted({r["capture_date"] for r in records})
    if len(unique_dates) < n_splits:
        raise ValueError(f"need at least {n_splits} distinct dates, got {len(unique_dates)}")

    folds = []
    for fold_idx in range(n_splits):
        val_dates = sorted(unique_dates[fold_idx::n_splits])
        val_set = set(val_dates)
        train_idx = [i for i, r in enumerate(records) if r["capture_date"] not in val_set]
        val_idx = [i for i, r in enumerate(records) if r["capture_date"] in val_set]
        train_dates = {records[i]["capture_date"] for i in train_idx}
        if train_dates & val_set:
            raise ValueError("date overlap detected between train and val fold")
        folds.append((train_idx, val_idx, val_dates))
    return folds


def compute_sample_weights(records: list[dict], indices: list[int], late_boost: float = 1.0) -> np.ndarray:
    """Equal total weight per capture date, with optional late-stage (DAT >= 34) emphasis."""
    sub = [records[i] for i in indices]
    date_counts = Counter(r["capture_date"] for r in sub)
    n_dates = len(date_counts)
    n_total = len(sub)
    weights = np.array(
        [
            (n_total / (n_dates * date_counts[r["capture_date"]]))
            * (late_boost if r["ground_truth_age_days"] >= 34 else 1.0)
            for r in sub
        ],
        dtype=np.float64,
    )
    weights *= len(weights) / weights.sum()
    return weights


def mask_solidity(mask_u8: np.ndarray, area_px: int) -> float:
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    pts = np.vstack(contours)
    hull_area = float(cv2.contourArea(cv2.convexHull(pts)))
    if hull_area <= 0:
        return 0.0
    return float(min(1.0, area_px / hull_area))


def extract_geom_and_color_features(
    rgb: np.ndarray, masks: list[np.ndarray], boxes: list[tuple[float, float, float, float]], total_detected: int
) -> np.ndarray:
    """Compute 16 mask-geometry + 18 color/texture summary features from full-image masks."""
    h_img, w_img = rgb.shape[:2]
    roi_items = []
    for mask, box in zip(masks, boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        roi_items.append((mask[y1:y2, x1:x2], x1, y1, x2, y2))
    return extract_geom_and_color_features_roi(rgb, roi_items, boxes, total_detected)


def extract_geom_and_color_features_roi(
    rgb: np.ndarray,
    roi_masks: list[tuple[np.ndarray, int, int, int, int]],
    boxes: list[tuple[float, float, float, float]],
    total_detected: int,
) -> np.ndarray:
    """Compute 16 mask-geometry + 18 color/texture summary features from ROI masks without full-frame copies."""
    h_img, w_img = rgb.shape[:2]
    img_area = float(h_img * w_img)
    if not roi_masks:
        return np.zeros(len(GEOM_FEATURE_NAMES) + len(COLOR_TEXTURE_FEATURE_NAMES), dtype=np.float64)

    rel_areas, aspects, extents, solidities, rel_ws, rel_hs = [], [], [], [], [], []
    rgb_means, rgb_stds, hsv_means, hsv_stds = [], [], [], []
    exg_means, exg_stds, lap_vars, c_v_ratios, c_g_ratios = [], [], [], [], []

    for (roi_mask, cx1, cy1, cx2, cy2), box in zip(roi_masks, boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(cx1, x1), max(cy1, y1)
        x2, y2 = min(cx2, x2), min(cy2, y2)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        sub_mask = roi_mask[y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1]
        area_px = int(sub_mask.sum())
        if area_px <= 0:
            continue
        rel_areas.append(area_px / img_area)
        aspects.append(bw / float(bh))
        extents.append(area_px / float(bw * bh))
        solidities.append(mask_solidity(sub_mask.astype(np.uint8), area_px))
        rel_ws.append(bw / float(w_img))
        rel_hs.append(bh / float(h_img))

        patch_rgb = rgb[y1:y2, x1:x2]
        fg_rgb = patch_rgb[sub_mask].astype(np.float32) / 255.0
        rgb_means.append(fg_rgb.mean(axis=0))
        rgb_stds.append(fg_rgb.std(axis=0))

        patch_hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)
        fg_hsv = patch_hsv[sub_mask].astype(np.float32) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
        hsv_means.append(fg_hsv.mean(axis=0))
        hsv_stds.append(fg_hsv.std(axis=0))

        exg = 2.0 * fg_rgb[:, 1] - fg_rgb[:, 0] - fg_rgb[:, 2]
        exg_means.append(float(exg.mean()))
        exg_stds.append(float(exg.std()))

        gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        lap_fg = lap[sub_mask]
        lap_vars.append(float(np.log1p(max(0.0, float(lap_fg.var())))))

        # Center 50% vs outer ring brightness/green ratio (captures head compaction/shading).
        cy0, cy1 = int(bh * 0.25), max(int(bh * 0.25) + 1, int(bh * 0.75))
        cx0, cx1 = int(bw * 0.25), max(int(bw * 0.25) + 1, int(bw * 0.75))
        center_mask = np.zeros_like(sub_mask, dtype=bool)
        center_mask[cy0:cy1, cx0:cx1] = True
        in_c = sub_mask & center_mask
        out_c = sub_mask & (~center_mask)
        if in_c.any() and out_c.any():
            v_c = float(patch_hsv[in_c, 2].mean())
            v_o = float(patch_hsv[out_c, 2].mean())
            g_c = float(patch_rgb[in_c, 1].mean())
            g_o = float(patch_rgb[out_c, 1].mean())
            c_v_ratios.append(v_c / max(1.0, v_o))
            c_g_ratios.append(g_c / max(1.0, g_o))
        else:
            c_v_ratios.append(1.0)
            c_g_ratios.append(1.0)

    if not rel_areas:
        return np.zeros(len(GEOM_FEATURE_NAMES) + len(COLOR_TEXTURE_FEATURE_NAMES), dtype=np.float64)

    ra = np.asarray(rel_areas, dtype=np.float64)
    ra_sorted = np.sort(ra)[::-1]
    geom_vec = np.array([
        float(total_detected),
        float(np.log1p(total_detected)),
        float(ra.mean()),
        float(np.median(ra)),
        float(ra.std()),
        float(ra.max()),
        float(np.percentile(ra, 75)),
        float(ra_sorted[:3].mean()),
        float(np.mean(aspects)),
        float(np.std(aspects)),
        float(np.mean(extents)),
        float(np.std(extents)),
        float(np.mean(solidities)),
        float(np.std(solidities)),
        float(np.mean(rel_ws)),
        float(np.mean(rel_hs)),
    ], dtype=np.float64)

    rgb_m = np.mean(rgb_means, axis=0)
    rgb_s = np.mean(rgb_stds, axis=0)
    hsv_m = np.mean(hsv_means, axis=0)
    hsv_s = np.mean(hsv_stds, axis=0)
    color_vec = np.array([
        *rgb_m.tolist(),
        *rgb_s.tolist(),
        *hsv_m.tolist(),
        *hsv_s.tolist(),
        float(np.mean(exg_means)),
        float(np.mean(exg_stds)),
        float(np.mean(lap_vars)),
        float(np.std(lap_vars)),
        float(np.mean(c_v_ratios)),
        float(np.mean(c_g_ratios)),
    ], dtype=np.float64)
    return np.concatenate([geom_vec, color_vec])


def evaluate_predictions(records: list[dict], preds: np.ndarray, bands: list[tuple[str, int, int]] | None = None) -> dict:
    """Compute photo-mean, equal-date MAE, and DAT-band breakdown."""
    truth = np.array([r["ground_truth_age_days"] for r in records], dtype=np.float64)
    overall = regression_metrics(truth, preds)
    by_date = defaultdict(list)
    for r, p in zip(records, preds):
        by_date[r["capture_date"]].append((r["ground_truth_age_days"], float(p)))
    per_date = {}
    for day, pairs in sorted(by_date.items()):
        y_d = [a for a, _ in pairs]
        p_d = [b for _, b in pairs]
        per_date[day] = regression_metrics(y_d, p_d)
    equal_date_mae = float(np.mean([v["mae_days"] for v in per_date.values()]))
    equal_date_bias = float(np.mean([v["bias_days"] for v in per_date.values()]))

    band_metrics = {}
    for name, lo, hi in (bands or BANDS_1ST):
        idx = [i for i, r in enumerate(records) if lo <= r["ground_truth_age_days"] <= hi]
        if idx:
            sub_recs = [records[i] for i in idx]
            sub_p = preds[idx]
            sub_dates = defaultdict(list)
            for r, p in zip(sub_recs, sub_p):
                sub_dates[r["capture_date"]].append((r["ground_truth_age_days"], float(p)))
            eq_mae = float(np.mean([
                regression_metrics([a for a, _ in pairs], [b for _, b in pairs])["mae_days"]
                for pairs in sub_dates.values()
            ]))
            band_metrics[name] = {
                **regression_metrics(truth[idx], sub_p),
                "equal_date_mae_days": eq_mae,
                "date_count": len(sub_dates),
            }
        else:
            band_metrics[name] = None
    return {
        "photo_mean": overall,
        "equal_date_mae_days": equal_date_mae,
        "equal_date_bias_days": equal_date_bias,
        "date_count": len(per_date),
        "bands": band_metrics,
        "per_date": per_date,
    }


def load_pretrained_resnet50(device: str):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    return model


def extract_dataset_features(
    records: list[dict],
    images_root: Path,
    seg_weights: Path,
    cache_path: Path,
    device: str = "0",
    imgsz: int = 1024,
    conf: float = 0.50,
    top_k: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, list[dict]]:
    """Extract auto-mask RGB embeddings + geometry + color/texture features per photo."""
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            saved_ids = cached["image_ids"].tolist()
            expected_ids = [r["image_id"] for r in records]
            if saved_ids == expected_ids and str(cached["seg_sha256"].item()) == digest(seg_weights):
                meta = json.loads(str(cached["meta_json"].item()))
                return cached["features"], meta

    import torch
    from ultralytics import YOLO

    torch_device = f"cuda:{device}" if device != "cpu" and torch.cuda.is_available() else "cpu"
    yolo = YOLO(str(seg_weights))
    encoder = load_pretrained_resnet50(torch_device)
    projection = np.random.default_rng(seed).normal(size=(2048, 128)) / np.sqrt(2048)

    all_features = []
    meta_rows = []
    batch_size = 8
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        paths = [str(images_root / r["relative_path"]) for r in batch]
        results = yolo.predict(
            source=paths, imgsz=imgsz, conf=conf, device=device, verbose=False, retina_masks=False
        )
        for rec, path_str, res in zip(batch, paths, results):
            with Image.open(path_str) as pil_im:
                pil_rgb = pil_im.convert("RGB")
                rgb = np.array(pil_rgb)
            h_img, w_img = rgb.shape[:2]
            candidates = []
            if res.masks is not None and res.boxes is not None and len(res.boxes) > 0:
                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                masks_data = res.masks.data.cpu().numpy()
                mh, mw = masks_data.shape[1], masks_data.shape[2]
                scale_area = (h_img * w_img) / float(mh * mw)
                for idx_m, box in enumerate(boxes_xyxy):
                    x1, y1, x2, y2 = [float(v) for v in box]
                    if (x2 - x1) < 8 or (y2 - y1) < 8:
                        continue
                    est_area = float((masks_data[idx_m] >= 0.5).sum()) * scale_area
                    if est_area < 256:
                        continue
                    candidates.append((est_area, idx_m, (x1, y1, x2, y2)))

            total_detected = len(candidates)
            candidates.sort(key=lambda item: item[0], reverse=True)
            selected = candidates[:top_k]

            sel_masks, sel_boxes, crops = [], [], []
            for _, idx_m, box in selected:
                x1, y1, x2, y2 = box
                pad = max(20, round(max(x2 - x1, y2 - y1) * 0.18))
                cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
                cx2, cy2 = min(w_img, int(x2 + pad)), min(h_img, int(y2 + pad))
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                mh, mw = masks_data.shape[1], masks_data.shape[2]
                mx1 = max(0, int(np.floor(cx1 * mw / w_img)))
                my1 = max(0, int(np.floor(cy1 * mh / h_img)))
                mx2 = min(mw, max(mx1 + 1, int(np.ceil(cx2 * mw / w_img))))
                my2 = min(mh, max(my1 + 1, int(np.ceil(cy2 * mh / h_img))))
                roi_small = (masks_data[idx_m, my1:my2, mx1:mx2] >= 0.5).astype(np.uint8)
                roi_mask = cv2.resize(roi_small, (cx2 - cx1, cy2 - cy1), interpolation=cv2.INTER_NEAREST).astype(bool)
                if not roi_mask.any():
                    continue
                crop_pixels = rgb[cy1:cy2, cx1:cx2].copy()
                crop_pixels[~roi_mask] = NEUTRAL_RGB
                crops.append(Image.fromarray(crop_pixels))
                # Store ROI mask + shifted box for fast geometry/color extraction without full-frame allocation.
                sel_masks.append((roi_mask, cx1, cy1, cx2, cy2))
                sel_boxes.append(box)

            if crops:
                tensors = torch.stack([tensor_image(c) for c in crops]).to(torch_device)
                with torch.inference_mode():
                    emb = encoder(tensors).cpu().numpy().astype(np.float64) @ projection
                emb_mean = emb.mean(axis=0)
            else:
                emb_mean = np.zeros(128, dtype=np.float64)

            handcrafted = extract_geom_and_color_features_roi(rgb, sel_masks, sel_boxes, total_detected)
            all_features.append(np.concatenate([emb_mean, handcrafted]))
            meta_rows.append({
                "image_id": rec["image_id"],
                "detected_valid": total_detected,
                "used_top_k": len(sel_masks),
            })

        if (start // batch_size + 1) % 20 == 0 or start + batch_size >= len(records):
            print(f"Extracted features: {min(start + batch_size, len(records))}/{len(records)}", flush=True)

    features = np.stack(all_features).astype(np.float64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        features=features,
        image_ids=np.array([r["image_id"] for r in records]),
        seg_sha256=np.array(digest(seg_weights)),
        meta_json=np.array(json.dumps(meta_rows)),
    )
    return features, meta_rows


def run_cv_and_fit(
    records_1st: list[dict],
    features_1st: np.ndarray,
    out_dir: Path,
    report_path: Path,
    seg_weights: Path,
    seed: int = 42,
) -> dict:
    """Run 1st-season 5-Fold date-group CV comparing Ridge vs HGBDT vs LightGBM."""
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor

    folds = make_date_group_folds(records_1st, n_splits=5)
    y_all = np.array([r["ground_truth_age_days"] for r in records_1st], dtype=np.float64)

    model_specs = {
        "ridge_equal_date": {"kind": "ridge", "alpha": 10.0, "late_boost": 1.0},
        "hgbdt_equal_date": {"kind": "hgbdt", "late_boost": 1.0},
        "hgbdt_late_weighted": {"kind": "hgbdt", "late_boost": 1.5},
        "lgbm_equal_date": {"kind": "lgbm", "late_boost": 1.0},
        "lgbm_late_weighted": {"kind": "lgbm", "late_boost": 1.5},
    }

    oof_preds = {name: np.zeros(len(records_1st), dtype=np.float64) for name in model_specs}
    oof_const = np.zeros(len(records_1st), dtype=np.float64)
    fold_info = []

    for fold_no, (tr_idx, va_idx, val_dates) in enumerate(folds, 1):
        fold_info.append({"fold": fold_no, "train_photos": len(tr_idx), "val_photos": len(va_idx), "val_dates": val_dates})
        x_tr, y_tr = features_1st[tr_idx], y_all[tr_idx]
        x_va = features_1st[va_idx]
        oof_const[va_idx] = float(np.median(y_tr))

        for name, spec in model_specs.items():
            w_tr = compute_sample_weights(records_1st, tr_idx, late_boost=spec["late_boost"])
            if spec["kind"] == "ridge":
                ids_tr = [records_1st[i]["image_id"] for i in tr_idx]
                pw = {records_1st[i]["image_id"]: float(w) for i, w in zip(tr_idx, w_tr)}
                fitted = fit_ridge(x_tr, y_tr, ids_tr, alpha=spec["alpha"], photo_weights=pw)
                oof_preds[name][va_idx] = ridge_predict(x_va, fitted)
            elif spec["kind"] == "hgbdt":
                reg = HistGradientBoostingRegressor(
                    max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                    min_samples_leaf=10, l2_regularization=1.0, random_state=seed + fold_no,
                )
                reg.fit(x_tr, y_tr, sample_weight=w_tr)
                oof_preds[name][va_idx] = reg.predict(x_va)
            elif spec["kind"] == "lgbm":
                reg = LGBMRegressor(
                    n_estimators=300, learning_rate=0.05, num_leaves=15,
                    min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                    reg_lambda=1.0, random_state=seed + fold_no, verbosity=-1, n_jobs=4,
                )
                reg.fit(x_tr, y_tr, sample_weight=w_tr)
                oof_preds[name][va_idx] = reg.predict(x_va)

    results = {"constant_fold_median": evaluate_predictions(records_1st, oof_const)}
    for name in model_specs:
        results[name] = evaluate_predictions(records_1st, oof_preds[name])

    best_name = min(model_specs, key=lambda n: results[n]["equal_date_mae_days"])
    best_spec = model_specs[best_name]
    all_idx = list(range(len(records_1st)))
    w_full = compute_sample_weights(records_1st, all_idx, late_boost=best_spec["late_boost"])

    if best_spec["kind"] == "ridge":
        pw = {records_1st[i]["image_id"]: float(w) for i, w in zip(all_idx, w_full)}
        final_model = fit_ridge(features_1st, y_all, [r["image_id"] for r in records_1st], alpha=best_spec["alpha"], photo_weights=pw)
    elif best_spec["kind"] == "hgbdt":
        final_model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=10, l2_regularization=1.0, random_state=seed,
        )
        final_model.fit(features_1st, y_all, sample_weight=w_full)
    else:
        final_model = LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=seed, verbosity=-1, n_jobs=4,
        )
        final_model.fit(features_1st, y_all, sample_weight=w_full)

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "dat-model.joblib"
    joblib.dump({"model_name": best_name, "spec": best_spec, "model": final_model, "seed": seed}, artifact_path)
    write_json(out_dir / "cv-metrics.json", {
        "protocol": "1st_season_5fold_date_group_cv_only",
        "second_season_used": False,
        "selected_model": best_name,
        "folds": fold_info,
        "results": {k: {m: v for m, v in res.items() if m != "per_date"} for k, res in results.items()},
    })
    write_json(out_dir / "dat-model.model-card.json", {
        "model_version": f"dat-yolo-{best_name}-v001",
        "selected_by": "1st_season_5fold_date_group_cv_equal_date_mae",
        "selected_model": best_name,
        "seg_weights_sha256": digest(seg_weights),
        "artifact_sha256": digest(artifact_path),
        "training_season": "1st",
        "training_photo_count": len(records_1st),
        "training_dat_range": [int(y_all.min()), int(y_all.max())],
        "second_season_test_evaluated": False,
        "excluded_inputs": ["filename", "capture_date", "bed_id", "camera_id", "transplant_date", "folder_stage"],
    })

    _write_cv_report(report_path, results, best_name, fold_info, len(records_1st), features_1st.shape[1])
    return {"selected_model": best_name, "results": results, "artifact": str(artifact_path)}


def _write_cv_report(report_path: Path, results: dict, best_name: str, fold_info: list[dict], n_photos: int, n_feats: int) -> None:
    lines = [
        "# 자동 마스크 기반 DAT 회귀 1작기 5-Fold 날짜 그룹 CV 보고서 (`DAT_CV_REPORT.md`)",
        "",
        "- **입력 분할기**: 고정 `runs/yolo_seg/lettuce_seg/weights/best.pt` (단일 클래스 `0: lettuce` 자동 마스크)",
        f"- **평가 표본**: 1작기 전수 **{n_photos}장** (28개 촬영일, DAT 15~42일차), 날짜 그룹 5-Fold CV (날짜 중복 0건)",
        f"- **사진 특징 벡터 ({n_feats}차원)**: ResNet50 사전학습 crop 평균 임베딩 128d + 마스크 기하 통계 16d(상대 면적·가로/세로비·충실도·solidity·개체 수·상위 k개 면적) + 전경 색감/텍스처 18d",
        "- **누수 차단**: 파일명·촬영일·카메라·bed·정식일·폴더 단계는 예측 입력에서 완전 제외. **2작기 데이터는 학습·CV·모델 선택에 일절 미사용.**",
        "",
        "## 1. 1작기 날짜 그룹 5-Fold CV 전체 비교 (사진 단위 Out-of-Fold)",
        "",
        "| 모델 | 날짜 균등 MAE (일) | 사진 평균 MAE (일) | RMSE (일) | Bias (일) | 초기 15~23 MAE (Bias) | 중기 24~33 MAE (Bias) | 후기 34~42 MAE (Bias) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = ["constant_fold_median", "ridge_equal_date", "hgbdt_equal_date", "hgbdt_late_weighted", "lgbm_equal_date", "lgbm_late_weighted"]
    for name in order:
        r = results[name]
        pm = r["photo_mean"]
        b_e = r["bands"]["early_15_23"]
        b_m = r["bands"]["mid_24_33"]
        b_l = r["bands"]["late_34_42"]
        tag = f"**{name}** (선정)" if name == best_name else name
        lines.append(
            f"| {tag} | {r['equal_date_mae_days']:.3f} | {pm['mae_days']:.3f} | {pm['rmse_days']:.3f} | {pm['bias_days']:+.3f} "
            f"| {b_e['equal_date_mae_days']:.3f} ({b_e['bias_days']:+.2f}) "
            f"| {b_m['equal_date_mae_days']:.3f} ({b_m['bias_days']:+.2f}) "
            f"| {b_l['equal_date_mae_days']:.3f} ({b_l['bias_days']:+.2f}) |"
        )

    lines += [
        "",
        "## 2. 5-Fold 날짜 그룹 구성 (날짜 중복 0건)",
        "",
        "| Fold | 학습 사진 수 | 검증 사진 수 | 검증 날짜 목록 |",
        "|---:|---:|---:|---|",
    ]
    for f in fold_info:
        lines.append(f"| Fold {f['fold']} | {f['train_photos']} | {f['val_photos']} | {', '.join(f['val_dates'])} |")

    lines += [
        "",
        "## 3. 해석 및 후속 Holdout 평가 안내",
        "",
        f"- 1작기 날짜 그룹 5-Fold CV의 날짜 균등 MAE 기준 최저 오차 모델은 **`{best_name}`** (`{results[best_name]['equal_date_mae_days']:.3f}`일)입니다.",
        "- 1작기 전체(941장)로 적합한 최종 체크포인트는 `runs/dat_yolo/dat-model.joblib`에 저장했습니다 (`second_season_test_evaluated: false`).",
        "- **2작기 Holdout 평가(`--eval-test`)는 아직 실행하지 않았으며**, 향후 1회 평가 후 결과를 보고 모델을 재튜닝하지 않습니다.",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_eval_test(args: argparse.Namespace) -> dict:
    """One-time holdout evaluation on 2nd season (2,366 photos); refuses overwrite."""
    out_dir = Path(args.out_dir)
    report_file = out_dir / "holdout-test-metrics.json"
    if report_file.exists():
        raise ValueError(f"2nd-season holdout report already exists ({report_file}); do not rerun or tune")
    artifact_path = Path(args.model_artifact)
    if not artifact_path.is_file():
        raise ValueError(f"frozen DAT model artifact not found: {artifact_path}")

    bundle = joblib.load(artifact_path)
    age_doc = json.loads(Path(args.age_labels).read_text(encoding="utf-8"))
    records_2nd = [r for r in age_doc["records"] if r["season_id"] == "2nd"]
    if not records_2nd:
        raise ValueError("no 2nd-season records found")

    feats_2nd, _ = extract_dataset_features(
        records_2nd, Path(args.images_root), Path(args.seg_weights),
        out_dir / "features_2nd.npz", device=args.device, imgsz=args.imgsz, conf=args.conf, top_k=args.top_k, seed=args.seed,
    )
    if bundle["spec"]["kind"] == "ridge":
        preds = ridge_predict(feats_2nd, bundle["model"])
    else:
        preds = bundle["model"].predict(feats_2nd)

    bands_2nd = [("early_10_14", 10, 14), ("in_range_15_42", 15, 42), ("late_43_45", 43, 45)]
    metrics = evaluate_predictions(records_2nd, np.asarray(preds, dtype=np.float64), bands=bands_2nd)
    payload = {
        "mode": "holdout_second_season_test_once",
        "model_name": bundle["model_name"],
        "artifact_sha256": digest(artifact_path),
        "photo_count": len(records_2nd),
        "metrics": {k: v for k, v in metrics.items() if k != "per_date"},
        "warning": "2nd-season holdout evaluated; do not tune model/hyperparameters using this result.",
    }
    write_json(report_file, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--age-labels", default="data/age/dat-yolo-v001/age-labels.json")
    p.add_argument("--images-root", default="data/yolo_single_class/images")
    p.add_argument("--seg-weights", default="runs/yolo_seg/lettuce_seg/weights/best.pt")
    p.add_argument("--out-dir", default="runs/dat_yolo")
    p.add_argument("--report", default="reports/DAT_CV_REPORT.md")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.50)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-test", action="store_true", help="One-time holdout evaluation on 2nd season only")
    p.add_argument("--model-artifact", default="runs/dat_yolo/dat-model.joblib")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.eval_test:
        run_eval_test(args)
        return 0
    age_doc = json.loads(Path(args.age_labels).read_text(encoding="utf-8"))
    records_1st = [r for r in age_doc["records"] if r["season_id"] == "1st"]
    out_dir = Path(args.out_dir)
    feats_1st, _ = extract_dataset_features(
        records_1st, Path(args.images_root), Path(args.seg_weights),
        out_dir / "features_1st.npz", device=args.device, imgsz=args.imgsz, conf=args.conf, top_k=args.top_k, seed=args.seed,
    )
    summary = run_cv_and_fit(records_1st, feats_1st, out_dir, Path(args.report), Path(args.seg_weights), seed=args.seed)
    print(json.dumps({
        "selected_model": summary["selected_model"],
        "equal_date_mae_by_model": {k: round(v["equal_date_mae_days"], 4) for k, v in summary["results"].items()},
        "second_season_test_evaluated": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

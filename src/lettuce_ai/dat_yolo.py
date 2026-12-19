"""Runtime DAT regression adapter for frozen YOLO-Seg automatic masks."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image

from .age_model import ridge_predict
from .data import digest
from .stage import MEAN, tensor_image

ARCHITECTURE = "yolo_automask_photo_dat"
NEUTRAL_RGB = np.array([round(v * 255) for v in MEAN], dtype=np.uint8)


def _torch_device(device: str) -> str:
    text = str(device).strip()
    if text.isdigit():
        return f"cuda:{text}"
    return text


def _mask_solidity(mask_u8: np.ndarray, area_px: int) -> float:
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    pts = np.vstack(contours)
    hull_area = float(cv2.contourArea(cv2.convexHull(pts)))
    if hull_area <= 0:
        return 0.0
    return float(min(1.0, area_px / hull_area))


def extract_photo_handcrafted_features(
    rgb: np.ndarray,
    masks: list[np.ndarray],
    boxes: list[tuple[float, float, float, float]],
    total_detected: int,
) -> np.ndarray:
    """Compute the same 16 geometry + 18 color/texture features used in scripts/train_dat_yolo.py."""
    h_img, w_img = rgb.shape[:2]
    img_area = float(h_img * w_img)
    if not masks:
        return np.zeros(34, dtype=np.float64)

    rel_areas, aspects, extents, solidities, rel_ws, rel_hs = [], [], [], [], [], []
    rgb_means, rgb_stds, hsv_means, hsv_stds = [], [], [], []
    exg_means, exg_stds, lap_vars, c_v_ratios, c_g_ratios = [], [], [], [], []

    for mask, box in zip(masks, boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        sub_mask = np.asarray(mask[y1:y2, x1:x2], dtype=bool)
        area_px = int(sub_mask.sum())
        if area_px <= 0:
            continue
        rel_areas.append(area_px / img_area)
        aspects.append(bw / float(bh))
        extents.append(area_px / float(bw * bh))
        solidities.append(_mask_solidity(sub_mask.astype(np.uint8), area_px))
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
        return np.zeros(34, dtype=np.float64)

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


def _load_resnet50_encoder(torch_device: str):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.to(torch_device).eval()
    return model


class YoloDatPredictor:
    """Photo-level DAT predictor consuming YOLO-Seg auto-masks (no filename/date inputs)."""

    def __init__(self, weights, device="cpu", allow_research=False, encoder=None):
        weights = Path(weights)
        card = json.loads(weights.with_suffix(".model-card.json").read_text(encoding="utf-8"))
        if (not allow_research or card.get("trained") is not True or card.get("experiment_kind") != "pilot"
                or card.get("architecture") != ARCHITECTURE or card.get("age_basis") != "DAT"
                or type(card.get("day_origin")) is not int or card["day_origin"] not in (0, 1)
                or card.get("weights_sha256") != digest(weights)
                or not card.get("seg_weights_sha256") or not card.get("training_target_range")):
            raise ValueError("research YOLO DAT model card, basis or checksum invalid")

        bundle = joblib.load(weights)
        self.spec = bundle["spec"]
        self.model = bundle["model"]
        self.projection = np.asarray(bundle["projection"], dtype=np.float64)
        if self.projection.shape != (2048, 128) or not np.isfinite(self.projection).all():
            raise ValueError("invalid DAT projection matrix")
        self.top_k = int(bundle.get("top_k", 8))
        self.card = card
        self.version = card["model_version"]
        self.binary_source_sha256 = card["seg_weights_sha256"]
        self.device = _torch_device(device)
        self.encoder = encoder if encoder is not None else _load_resnet50_encoder(self.device)

    def predict(self, image, masks, boxes):
        import torch

        if len(masks) != len(boxes):
            raise ValueError("mask/box count mismatch")
        if not masks:
            return []

        rgb = np.array(image.convert("RGB"))
        h_img, w_img = rgb.shape[:2]
        output = [{
            "age_days": None,
            "age_basis": "DAT",
            "age_day_origin": self.card["day_origin"],
            "age_status": "abstained_small_or_invalid_mask",
            "age_model_version": self.version,
            "age_outside_training_range": None,
        } for _ in masks]

        candidates = []
        valid_indices = []
        for idx, (mask, box) in enumerate(zip(masks, boxes)):
            m_bool = np.asarray(mask, dtype=bool)
            if m_bool.shape != (h_img, w_img):
                raise ValueError("mask shape does not match image")
            area_px = int(m_bool.sum())
            x1, y1, x2, y2 = [float(v) for v in box]
            if area_px < 256 or (x2 - x1) < 8 or (y2 - y1) < 8:
                continue
            valid_indices.append(idx)
            candidates.append((area_px, m_bool, (x1, y1, x2, y2)))

        if not candidates:
            return output

        total_detected = len(candidates)
        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = candidates[:self.top_k]

        sel_masks, sel_boxes, crops = [], [], []
        for _, m_bool, box in selected:
            x1, y1, x2, y2 = box
            pad = max(20, round(max(x2 - x1, y2 - y1) * 0.18))
            cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
            cx2, cy2 = min(w_img, int(x2 + pad)), min(h_img, int(y2 + pad))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            roi_mask = m_bool[cy1:cy2, cx1:cx2]
            if not roi_mask.any():
                continue
            crop_pixels = rgb[cy1:cy2, cx1:cx2].copy()
            crop_pixels[~roi_mask] = NEUTRAL_RGB
            crops.append(Image.fromarray(crop_pixels))
            sel_masks.append(m_bool)
            sel_boxes.append(box)

        if not crops:
            return output

        tensors = torch.stack([tensor_image(c) for c in crops]).to(self.device)
        with torch.inference_mode():
            emb = self.encoder(tensors).cpu().numpy().astype(np.float64) @ self.projection
        emb_mean = emb.mean(axis=0)
        handcrafted = extract_photo_handcrafted_features(rgb, sel_masks, sel_boxes, total_detected)
        feat = np.concatenate([emb_mean, handcrafted]).reshape(1, -1)

        if self.spec["kind"] == "ridge":
            value = float(ridge_predict(feat, self.model)[0])
        else:
            value = float(self.model.predict(feat)[0])

        low, high = self.card["training_target_range"]
        if not np.isfinite(value) or value < self.card["day_origin"]:
            for idx in valid_indices:
                output[idx]["age_status"] = "abstained_invalid_regression_output"
            return output

        for idx in valid_indices:
            output[idx].update(
                age_days=round(value, 1),
                age_status="predicted_photo_group_research_uncalibrated",
                age_outside_training_range=bool(value < low or value > high),
            )
        return output

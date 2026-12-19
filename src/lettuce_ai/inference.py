"""Prediction contract and optional locally trained Mask R-CNN adapter."""
from __future__ import annotations

import base64
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import digest

STAGES = {1: "VG", 2: "HI", 3: "HE"}
COLORS = {"VG": (52, 211, 153), "HI": (251, 191, 36), "HE": (96, 165, 250), "lettuce": (52, 211, 153)}
CSV_FIELDS = ["instance_id", "class_name", "stage", "stage_status", "score", "mask_area_px", "x1", "y1", "x2", "y2",
              "age_days", "age_basis", "age_status", "model_version", "stage_score", "stage_candidate", "stage_model_version",
              "age_day_origin", "age_model_version", "age_outside_training_range"]


def csv_text(instances):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for row in instances:
        writer.writerow(row)
    return out.getvalue()


def png_url(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def age_evaluation_summary(report,model_version,weights_sha256):
    if (report.get('model_version')!=model_version or report.get('weights_sha256')!=weights_sha256
        or report.get('model_updated') is not False or report.get('test_used_for_tuning') is not False
        or report.get('classification_evaluated') is not False or report.get('detection_or_mask_AP_evaluated') is not False):
        raise ValueError('age test summary differs from loaded frozen model or task')
    photo_mae = report['metrics']['photo_mean']['mae_days']
    date_mae = report['equal_date_mean_mae_days']
    if not all(isinstance(v,(float,int)) and math.isfinite(v) and v>=0 for v in (photo_mae,date_mae)):
        raise ValueError('finite nonnegative test errors required')
    if not 0 < report['covered_photos'] <= report['total_photos']:
        raise ValueError('test coverage invalid')
    return {'photo_mean_mae_days':photo_mae,'equal_date_mean_mae_days':date_mae,
            'covered_photos':report['covered_photos'],'total_photos':report['total_photos'],
            'scope':'second_season_annotated_polygon_crops_not_end_to_end'}


class Analyzer:
    def __init__(self, weights=None, device="cpu", allow_research=False, stage_weights=None, age_weights=None,
                 identity_status=None, age_evaluation=None, stage_backbone=None):
        self.model = None
        self.backend = "torchvision_maskrcnn"
        self.yolo_imgsz = 1024
        self.version = None
        self.device = device
        self.task = "individual_growth_stage"
        self.research = False
        self.stage_predictor = None
        self.age_predictor = None
        self.data_integrity_warning = None
        self.age_evaluation = None
        if stage_backbone and not stage_weights:
            raise ValueError('DINOv2 backbone requires matching stage weights')
        if not weights:
            if stage_weights or age_weights or age_evaluation:
                raise ValueError('mask model is required for crop stage/age prediction')
            return
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn

        weights = Path(weights)
        card = json.loads(weights.with_suffix(".model-card.json").read_text(encoding="utf-8"))
        arch = card.get("architecture")
        is_yolo = arch == "ultralytics_yolo_seg"
        if is_yolo:
            binary = card.get("classes") == {"0": "lettuce"} and card.get("training_task") == "lettuce_instance_segmentation"
            valid_classes = binary
        else:
            binary = card.get("classes") == {"1": "lettuce"} and card.get("training_task") == "lettuce_instance_segmentation"
            valid_classes = binary or card.get("classes") == {"1": "VG", "2": "HI", "3": "HE"}
        research = allow_research and card.get("experiment_kind") == "pilot"
        if (arch not in {"torchvision_maskrcnn_resnet50_fpn", "ultralytics_yolo_seg"} or
                not valid_classes or card.get("trained") is not True or
                (card.get("delivery_license_reviewed") is not True and not research) or
                not card.get("model_version") or card.get("weights_sha256") != digest(weights)):
            raise ValueError("model card, trained status, license review, or checksum is invalid")
        if not binary and card.get("individual_growth_stage_verified") is not True:
            raise ValueError("individual stage ground truth must be verified before showing VG/HI/HE predictions")
        if is_yolo:
            from ultralytics import YOLO

            self.backend = "ultralytics_yolo_seg"
            self.yolo_imgsz = int(card.get("imgsz", 1024))
            self.model = YOLO(str(weights))
        else:
            # Explicitly disable automatic pretrained/backbone downloads.
            self.backend = "torchvision_maskrcnn"
            self.model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2 if binary else 4)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state, strict=True)
            self.model.to(device).eval()
        self.version = card["model_version"]
        self.task = "lettuce_instance_segmentation" if binary else "individual_growth_stage"
        self.research = research
        if identity_status:
            notice = json.loads(Path(identity_status).read_text(encoding='utf-8'))
            source_sha = card.get('dataset_fingerprints',{}).get('1st',{}).get('manifest_sha256')
            if not source_sha or notice.get('manifest_sha256') != source_sha:
                raise ValueError('identity notice differs from mask model source manifest')
            if notice.get('physical_tray_identity_confirmed') is not True:
                if not research:
                    raise ValueError('unresolved tray identity permits research demonstration only')
                self.data_integrity_warning = '실제 트레이 식별 자료가 없어 같은 개체의 반복 촬영을 구분하지 못했습니다. 기존 1작기 내부 수치는 독립 개체 검증 성능이 아닙니다.'
        if stage_weights:
            if not binary or not research:
                raise ValueError('crop stage model requires the research binary mask model')
            stage_card = json.loads(Path(stage_weights).with_suffix('.model-card.json').read_text(encoding='utf-8'))
            if stage_backbone or stage_card.get('architecture') == 'frozen_dinov2_vits14_linear_stage':
                from .dino_stage import DinoStagePredictor

                self.stage_predictor = DinoStagePredictor(stage_weights, stage_backbone, device, allow_research=True)
                if self.stage_predictor.seg_weights_sha256 and self.stage_predictor.seg_weights_sha256 != digest(weights):
                    raise ValueError('stage classifier and segmentation model source mismatch')
            else:
                from .stage import StagePredictor

                self.stage_predictor = StagePredictor(stage_weights, device, allow_research=True)
                if self.stage_predictor.binary_source_sha256 != digest(weights):
                    raise ValueError('stage encoder and mask model source mismatch')
            self.task = 'instance_segmentation_with_crop_stage'
        if age_weights:
            if not binary or not research:
                raise ValueError('crop age model requires the research binary mask model')
            age_card = json.loads(Path(age_weights).with_suffix('.model-card.json').read_text(encoding='utf-8'))
            if age_card.get('architecture') == 'yolo_automask_photo_dat':
                from .dat_yolo import YoloDatPredictor
                self.age_predictor = YoloDatPredictor(age_weights, device, allow_research=True)
            else:
                from .age_model import AgePredictor
                self.age_predictor = AgePredictor(age_weights, device, allow_research=True)
            if self.age_predictor.binary_source_sha256 != digest(weights):
                raise ValueError('age encoder and mask model source mismatch')
        if age_evaluation:
            if not self.age_predictor:
                raise ValueError('age test report requires its matching age model')
            report = json.loads(Path(age_evaluation).read_text(encoding='utf-8'))
            self.age_evaluation = age_evaluation_summary(report,self.age_predictor.version,self.age_predictor.card['weights_sha256'])

    def _detect_yolo(self, image, threshold):
        rgb = image.convert("RGB")
        results = self.model.predict(
            source=rgb, imgsz=self.yolo_imgsz, conf=threshold,
            device=self.device, verbose=False, retina_masks=True,
        )
        if not results:
            return [], []
        res = results[0]
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            return [], []
        labels = res.boxes.cls.cpu().tolist()
        scores = res.boxes.conf.cpu().tolist()
        boxes = res.boxes.xyxy.cpu().tolist()
        masks = res.masks.data.cpu().numpy()
        instances, kept_masks = [], []
        for label, score, box, mask in zip(labels, scores, boxes, masks):
            if float(score) < threshold:
                continue
            if int(label) != 0:
                raise ValueError("model returned an unexpected class")
            binary = mask >= 0.5
            if binary.shape != (rgb.height, rgb.width):
                resized = Image.fromarray((binary.astype(np.uint8) * 255)).resize(
                    (rgb.width, rgb.height), Image.Resampling.NEAREST
                )
                binary = np.asarray(resized) > 0
            if not binary.any():
                continue
            kept_masks.append(binary)
            instances.append({
                "instance_id": len(instances) + 1, "stage": None,
                "class_name": "lettuce", "display_class": "lettuce",
                "stage_status": "unavailable_individual_labels_unverified",
                "score": round(float(score), 6), "mask_area_px": int(binary.sum()),
                **dict(zip(("x1", "y1", "x2", "y2"), map(float, box))),
                "age_days": None, "age_basis": None,
                "age_status": "model_not_registered", "model_version": self.version,
            })
        return instances, kept_masks

    def detect(self, image, threshold=0.5):
        """Return the same scored instances and binary masks used in the app."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if self.model is None:
            return [], []
        if self.backend == "ultralytics_yolo_seg":
            return self._detect_yolo(image, threshold)
        import torch

        array = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).to(self.device)
        with torch.inference_mode():
            output = self.model([tensor])[0]
        instances = []
        kept_masks = []
        for label, score, box, mask in zip(output["labels"].cpu().tolist(),
                                           output["scores"].cpu().tolist(),
                                           output["boxes"].cpu().tolist(),
                                           output["masks"].cpu().numpy()):
            if score < threshold:
                continue
            binary_task = self.task in {"lettuce_instance_segmentation", "instance_segmentation_with_crop_stage"}
            if (binary_task and label != 1) or (not binary_task and label not in STAGES):
                raise ValueError("model returned an unexpected class")
            binary = mask[0] >= 0.5
            if not binary.any():
                continue
            stage = None if binary_task else STAGES[label]
            display_class = "lettuce" if binary_task else stage
            kept_masks.append(binary)
            instances.append({"instance_id": len(instances) + 1, "stage": stage,
                              "class_name": "lettuce", "display_class": display_class,
                              "stage_status": "unavailable_individual_labels_unverified" if binary_task else "predicted",
                              "score": round(float(score), 6), "mask_area_px": int(binary.sum()),
                              **dict(zip(("x1", "y1", "x2", "y2"), map(float, box))),
                              "age_days": None, "age_basis": None,
                              "age_status": "model_not_registered", "model_version": self.version})
        return instances, kept_masks

    def analyze(self, image, threshold=0.5):
        image = image.convert("RGB")
        instances, kept_masks = self.detect(image, threshold)
        if self.model is None:
            return {"schema_version": "1.0", "status": "model_not_ready", "instances": [],
                    "age_status": "model_not_registered", "model_version": None,
                    "message": "학습 모델 미등록 상태입니다. 업로드 화면만 점검하며 AI 결과를 생성하지 않습니다.",
                    "overlay": png_url(image), "csv": csv_text([])}
        overlay = np.array(image)
        if self.stage_predictor:
            boxes = [[r[k] for k in ('x1','y1','x2','y2')] for r in instances]
            stages = self.stage_predictor.predict(image,kept_masks,boxes)
            if len(stages) != len(instances):
                raise ValueError('stage output count differs from detected instances')
            for row, stage_result in zip(instances,stages):
                row.update(stage_result)
                row['display_class'] = row['stage'] or 'lettuce'
        if self.age_predictor:
            boxes = [[r[k] for k in ('x1','y1','x2','y2')] for r in instances]
            ages = self.age_predictor.predict(image,kept_masks,boxes)
            if len(ages) != len(instances):
                raise ValueError('age output count differs from detected instances')
            for row, age in zip(instances,ages):
                row.update(age)
        for row, binary in zip(instances,kept_masks):
            overlay[binary] = (overlay[binary] * .55 + np.array(COLORS[row['display_class']]) * .45).astype(np.uint8)
        rendered = Image.fromarray(overlay)
        draw = ImageDraw.Draw(rendered)
        for row in instances:
            color = COLORS[row["display_class"]]
            draw.rectangle((row["x1"], row["y1"], row["x2"], row["y2"]), outline=color, width=2)
            age_label = f" DAT~{row['age_days']:.1f}" if row.get('age_days') is not None else ''
            draw.text((row["x1"], row["y1"]), f"#{row['instance_id']} {row['display_class']} {row['score']:.2f}{age_label}",
                      fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
        return {"schema_version": "1.0", "status": "ok", "instances": instances,
                "age_status": "predicted_research_uncalibrated" if self.age_predictor else "model_not_registered", "model_version": self.version,
                "model_task": self.task, "research_mode": self.research,
                "data_integrity_warning": self.data_integrity_warning,
                "age_evaluation": self.age_evaluation,
                "message": ((self.data_integrity_warning+' ' if self.data_integrity_warning else '') +
                            (f"2작기 주석 crop 평가: 날짜 균등 MAE {self.age_evaluation['equal_date_mean_mae_days']:.2f}일, 사진 평균 MAE {self.age_evaluation['photo_mean_mae_days']:.2f}일입니다. " if self.age_evaluation else '') +
                            ("사람 검수 개체로 학습한 단계 예비 모델입니다. 단계 점수 0.60 미만은 유보하며 점수는 보정된 확률이 아닙니다. " if self.stage_predictor else
                             "양상추 분할 예비 모델입니다. ") +
                            ("이미지 기반 정식 일차 예비 추정(DAT, 정식 당일 1일차)을 함께 표시합니다. 실제 촬영일 계산값이 아니며 자동 검출과 결합한 통합 성능은 추가 검증이 필요합니다." if self.age_predictor else
                             "생육일차 모델은 등록되지 않았습니다.")),
                "overlay": png_url(rendered), "csv": csv_text(instances)}

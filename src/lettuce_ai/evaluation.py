"""COCO mask AP and separately matched stage classification statistics."""
from __future__ import annotations

import contextlib
import io

import numpy as np

from .data import CLASSES


def greedy_mask_matches(ious, threshold=0.5):
    """Yield one-to-one (reference index, detection index) pairs in IoU order."""
    candidates = [(float(ious[g, p]), g, p) for g, p in zip(*np.where(ious >= threshold))]
    used_g, used_p = set(), set()
    for _, g, p in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
        if g not in used_g and p not in used_p:
            used_g.add(g)
            used_p.add(p)
            yield int(g), int(p)


def stage_confusion(ious, gt_labels, pred_labels, threshold=0.5):
    """Class-agnostic greedy IoU matching; row=GT, col=prediction, 0=unmatched."""
    ious = np.asarray(ious)
    if ious.shape != (len(gt_labels), len(pred_labels)):
        raise ValueError("IoU shape does not match stage labels")
    if not np.isfinite(ious).all() or any(label not in (1, 2, 3) for label in list(gt_labels) + list(pred_labels)):
        raise ValueError("invalid IoU or stage label")
    confusion = np.zeros((4, 4), dtype=np.int64)
    matched = np.zeros((4, 4), dtype=np.int64)
    used_g, used_p = set(), set()
    for g, p in greedy_mask_matches(ious, threshold):
        used_g.add(g)
        used_p.add(p)
        confusion[gt_labels[g], pred_labels[p]] += 1
        matched[gt_labels[g], pred_labels[p]] += 1
    for g, label in enumerate(gt_labels):
        if g not in used_g:
            confusion[label, 0] += 1
    for p, label in enumerate(pred_labels):
        if p not in used_p:
            confusion[0, label] += 1
    return confusion, matched


def stage_summary(confusion):
    rows = {}
    for stage, index in CLASSES.items():
        tp = int(confusion[index, index])
        predicted = int(confusion[:, index].sum())
        actual = int(confusion[index, :].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows[stage] = {"precision": precision, "recall": recall, "f1": f1,
                       "ground_truth_count": actual, "predicted_count": predicted}
    return {"per_stage": rows, "macro_f1_3_classes": sum(v["f1"] for v in rows.values()) / 3,
            "confusion_rows_gt_columns_pred": confusion.tolist(),
            "order": ["unmatched", "VG", "HI", "HE"]}


def evaluate(model, dataset, device, score_threshold=0.5, iou_threshold=0.5, class_agnostic=False):
    import torch
    from pycocotools import mask as mask_api
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not 0 <= score_threshold <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError("invalid evaluation threshold")
    model.eval()
    truth = {"info": {}, "images": [], "annotations": [],
             "categories": [{"id": v, "name": k} for k, v in CLASSES.items()]}
    predictions = []
    confusion = np.zeros((4, 4), dtype=np.int64)
    matched = np.zeros((4, 4), dtype=np.int64)
    for index in range(len(dataset)):
        image, target = dataset[index]
        row = dataset.records[index]
        source_path = dataset.sources[row["season_id"]]["root"]
        # Verify held-out test bytes too, immediately before independent evaluation.
        from .data import digest, inside
        if digest(inside(source_path, row["relative_path"])) != row["sha256"]:
            raise ValueError("evaluation image changed after preparation")
        height, width = image.shape[-2:]
        image_id = index + 1
        truth["images"].append({"id": image_id, "width": width, "height": height})
        gt_rles, gt_labels = [], target["labels"].tolist()
        for label, mask, box in zip(gt_labels, target["masks"].numpy(), target["boxes"].tolist()):
            rle = mask_api.encode(np.asfortranarray(mask.astype(np.uint8)))
            gt_rles.append(rle)
            truth["annotations"].append({"id": len(truth["annotations"]) + 1, "image_id": image_id,
                                         "category_id": label, "segmentation": rle,
                                         "area": float(mask_api.area(rle)), "iscrowd": 0,
                                         "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]]})
        with torch.inference_mode():
            output = model([image.to(device)])[0]
        pred_rles, pred_labels = [], []
        for label, score, mask in zip(output["labels"].cpu().tolist(), output["scores"].cpu().tolist(), output["masks"].cpu().numpy()):
            if label not in CLASSES.values() or not np.isfinite(score):
                raise ValueError("invalid model label or score")
            rle = mask_api.encode(np.asfortranarray((mask[0] >= 0.5).astype(np.uint8)))
            if not mask_api.area(rle):
                continue
            predictions.append({"image_id": image_id, "category_id": label, "score": score, "segmentation": rle})
            if score >= score_threshold:
                pred_rles.append(rle)
                pred_labels.append(label)
        if gt_rles and pred_rles:
            ious = mask_api.iou(gt_rles, pred_rles, [0] * len(pred_rles))
        else:
            ious = np.zeros((len(gt_rles), len(pred_rles)))
        cm, matched_cm = stage_confusion(ious, gt_labels, pred_labels, iou_threshold)
        confusion += cm
        matched += matched_cm
    if not truth["annotations"]:
        raise ValueError("evaluation has no ground-truth instances")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = truth
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {"images": truth["images"], "categories": truth["categories"], "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "segm")
        evaluator.params.useCats = 0 if class_agnostic else 1
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    base = {"images": len(dataset), "ground_truth_instances": len(truth["annotations"]),
            "mask_ap_50_95": float(stats[0]), "mask_ap50": float(stats[1]),
            "mask_ar100": float(stats[8]), "mask_threshold": 0.5, "age_evaluated": False,
            "class_agnostic": class_agnostic}
    if class_agnostic:
        geometry = np.zeros((4, 4), dtype=np.int64)
        geometry[1, 1] = confusion[1:, 1:].sum()
        geometry[1, 0] = confusion[1:, 0].sum()
        geometry[0, 1] = confusion[0, 1:].sum()
        base.update({"label_interpretation": "all exported polygons treated as lettuce; no growth-stage evaluation",
                     "lettuce_detection_at_fixed_threshold": stage_summary(geometry)["per_stage"]["VG"],
                     "detection_score_threshold": score_threshold, "detection_iou_threshold": iou_threshold,
                     "growth_stage_evaluated": False})
        return base
    per_stage = {}
    precision = evaluator.eval["precision"]
    for stage, label in CLASSES.items():
        k = evaluator.params.catIds.index(label)
        values = precision[:, :, k, 0, -1]
        valid = values[values > -1]
        per_stage[stage] = float(valid.mean()) if valid.size else None
    return {"images": len(dataset), "ground_truth_instances": len(truth["annotations"]),
            "mask_ap_50_95": float(stats[0]), "mask_ap50": float(stats[1]),
            "mask_ar100": float(stats[8]), "mask_ap_by_stage": per_stage,
            "stage_with_missed_and_false_detections": stage_summary(confusion),
            "stage_on_iou_matched_instances_only": stage_summary(matched),
            "matching": "class-agnostic greedy descending mask IoU; 0=unmatched",
            "score_threshold_for_stage": score_threshold, "iou_threshold_for_stage": iou_threshold,
            "mask_threshold": 0.5, "age_evaluated": False}

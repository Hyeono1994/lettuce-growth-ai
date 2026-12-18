"""Compare frozen stage classifiers on annotated and app-detected masks."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .data import digest, inside, write_json
from .dino_stage import DinoStagePredictor
from .evaluation import greedy_mask_matches
from .inference import Analyzer
from .stage import CLASSES
from .stage_development import development_rows
from .training_data import decode_rle, read_json

DETECTION_SCORE = .50
MATCH_IOU = .50
STAGE_SCORE = .60
BOX_KEYS = ('x1', 'y1', 'x2', 'y2')
OUTCOMES = ('correct', 'wrong', 'abstain', 'unmatched')


def stage_outcome(truth, prediction):
    if prediction is None:
        return 'unmatched'
    if prediction['stage'] is None:
        return 'abstain'
    return 'correct' if prediction['stage'] == truth else 'wrong'


def summarize(rows, key):
    counts = Counter(row[f'{key}_outcome'] for row in rows)
    matched = [row for row in rows if row[f'{key}_outcome'] != 'unmatched']
    return dict(
        **{outcome: counts[outcome] for outcome in OUTCOMES}, total=len(rows),
        emitted=counts['correct'] + counts['wrong'],
        argmax_correct=sum(row[f'{key}_candidate'] == row['truth'] for row in matched),
        per_class={
            stage: {o: sum(row['truth'] == stage and row[f'{key}_outcome'] == o for row in rows)
                    for o in OUTCOMES} for stage in CLASSES
        },
    )


def pipeline_console_summary(all_reviewed, human_unsure=0, human_fragment=0):
    """Standardized full-pipeline console payload: always reports all_reviewed denominator and human abstentions."""
    arms = {}
    for key, stats in all_reviewed.items():
        correct = int(stats['correct'])
        wrong = int(stats['wrong'])
        abstain = int(stats['abstain'])
        unmatched = int(stats['unmatched'])
        total = int(stats['total'])
        if correct + wrong + abstain + unmatched != total:
            raise ValueError('all_reviewed outcome counts do not sum to total denominator')
        arms[key] = {
            'correct': correct,
            'wrong': wrong,
            'abstain': abstain,
            'unmatched': unmatched,
            'total': total,
            'accuracy': correct / total if total else None,
        }
    return {
        'denominator_scope': 'all_reviewed_full_pipeline',
        'all_reviewed': arms,
        'human_unsure': int(human_unsure),
        'human_fragment': int(human_fragment),
    }


def mask_ious(reference, detected):
    from pycocotools import mask as mask_api
    if not detected:
        return np.zeros((len(reference), 0))
    def encode(masks):
        return [mask_api.encode(np.asfortranarray(mask, dtype=np.uint8)) for mask in masks]
    return mask_api.iou(encode(reference), encode(detected), [0]*len(detected))


def reviewed_photos(rows, coco_path, source_root):
    """Read only original photos linked to the selected confirmed annotations."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['coco_image_id']].append(row)
    coco = read_json(coco_path)
    images = {row['id']: row for row in coco['images'] if row['id'] in groups}
    ann_ids = {row['polygon_annotation_id'] for row in rows}
    anns = {row['id']: row for row in coco['annotations'] if row['id'] in ann_ids}
    del coco

    for photo_id, photo_rows in groups.items():
        photo = images[photo_id]
        path = inside(source_root, photo['file_name'])
        sha = digest(path)
        if any(r['image_sha256'] != sha or r['source_relative_path'] != photo['file_name'] for r in photo_rows):
            raise ValueError('source photo identity changed')
        with Image.open(path) as original:
            if original.getexif().get(274, 1) != 1:
                raise ValueError('map annotation coordinates to EXIF-transposed input before matching')
            image = ImageOps.exif_transpose(original).convert('RGB')
        if image.size != (photo['width'], photo['height']):
            raise ValueError('source photo dimensions changed')
        ref_masks, ref_boxes = [], []
        for row in photo_rows:
            ann = anns[row['polygon_annotation_id']]
            if ann['image_id'] != photo_id or ann['bbox'] != row['bbox']:
                raise ValueError('human reviewed polygon correspondence changed')
            ref_masks.append(decode_rle(ann['segmentation'], *image.size))
            x, y, w, h = ann['bbox']
            ref_boxes.append((x, y, x+w, y+h))
        yield photo_rows, image, ref_masks, ref_boxes


def run(config_path, out):
    import torch

    config = read_json(config_path)
    source = read_json(config['source_config'])
    historic = Path(source['run_dir'])
    dino_run = Path(config['run_dir'])
    review = Path(source['review_manifest'])
    coco_path = Path(source['coco'])
    binary = Path(source['binary_weights'])
    notice = coco_path.with_name('physical-identity-status.json')
    stage_plan = read_json(dino_run/'plan.json')
    protocol = read_json(historic/'protocol.json')
    if (digest(review) != stage_plan['review_manifest_sha256']
            or stage_plan['diagnostic_ids'] != protocol['diagnostic_validation_ids']
            or digest(historic/'final.pth') != stage_plan['source_stage_sha256']):
        raise ValueError('historical comparison identity changed')
    review_doc = read_json(review)
    human_unsure = sum(row.get('observed_stage') == 'UNSURE' for row in review_doc['records'])
    _, diagnostic = development_rows(review_doc, protocol, read_json(historic/'metrics.json'))
    n_photos = len({row['coco_image_id'] for row in diagnostic})
    if (len(diagnostic), n_photos) != (29, 13):
        raise ValueError('expected 29 reviewed crops in 13 source photos')
    if digest(coco_path) != read_json(binary.with_suffix('.model-card.json'))['dataset_fingerprints']['1st']['coco_sha256']:
        raise ValueError('COCO source differs from the detector model card')

    inputs = [review, coco_path, binary, notice, historic/'protocol.json', historic/'final.pth',
              historic/'metrics.json', dino_run/'plan.json', dino_run/'whole.pth',
              Path(config['backbone_dir'])/'artifact.json']
    before = {str(path): digest(path) for path in inputs}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'plan.json', {
        'diagnostic_ids': [r['review_id'] for r in diagnostic], 'source_photos': n_photos,
        'detection_score': DETECTION_SCORE, 'pixel_mask_threshold': .50, 'stage_score': STAGE_SCORE,
        'minimum_match_iou': MATCH_IOU, 'matching': 'per photo, descending mask IoU, class-agnostic one-to-one',
        'unmatched_detections': 'stage truth unknown; excluded from accuracy and false-positive counts',
        'scope': 'previously used first-season development cohort; physical plant independence unresolved',
        'weight_updates': False, 'inputs_sha256': before,
    })

    torch.set_num_threads(4)
    device = config.get('device', 'cuda')
    analyzer = Analyzer(binary, device, allow_research=True, stage_weights=historic/'final.pth',
                        identity_status=notice)
    classifiers = {
        'legacy': analyzer.stage_predictor,
        'dino': DinoStagePredictor(dino_run/'whole.pth', config['backbone_dir'], device, allow_research=True),
    }
    records, photo_stats = [], []
    photos = reviewed_photos(diagnostic, coco_path, source['source_root'])
    for photo_number, (rows, image, ref_masks, ref_boxes) in enumerate(photos, start=1):
        instances, masks = analyzer.detect(image, DETECTION_SCORE)
        boxes = [tuple(instance[key] for key in BOX_KEYS) for instance in instances]
        ious = mask_ious(ref_masks, masks)
        matches = dict(greedy_mask_matches(ious, MATCH_IOU))
        predicted = {}
        for name, predictor in classifiers.items():
            predicted[f'{name}_annotation'] = predictor.predict(image, ref_masks, ref_boxes)
            predicted[f'{name}_auto'] = predictor.predict(image, masks, boxes)
        photo_stats.append({'photo_number': photo_number, 'reviewed': len(rows), 'matched': len(matches),
                            'detected': len(masks), 'without_reviewed_match': len(masks)-len(matches)})
        for g, row in enumerate(rows):
            p = matches.get(g)
            record = {'review_id': row['review_id'], 'photo_number': photo_number, 'truth': row['observed_stage'],
                      'detection_id': instances[p]['instance_id'] if p is not None else None,
                      'detection_score': instances[p]['score'] if p is not None else None,
                      'mask_iou': float(ious[g, p]) if p is not None else None,
                      'best_iou': float(ious[g].max()) if len(masks) else None}
            for key, predictions in predicted.items():
                index = p if key.endswith('_auto') else g
                prediction = predictions[index] if index is not None else None
                record[f'{key}_outcome'] = stage_outcome(record['truth'], prediction)
                record[f'{key}_candidate'] = prediction['stage_candidate'] if prediction else None
                record[f'{key}_score'] = prediction['stage_score'] if prediction else None
            records.append(record)
        print(f'{photo_number}/{n_photos} photos processed', flush=True)

    paired = [row for row in records if row['detection_id'] is not None]
    arms = ['legacy_annotation', 'legacy_auto', 'dino_annotation', 'dino_auto']
    transitions = {}
    for name in classifiers:
        counts = Counter((row[f'{name}_annotation_outcome'], row[f'{name}_auto_outcome']) for row in paired)
        transitions[name] = {f'{start}_to_{end}': count for (start, end), count in sorted(counts.items())}
    all_reviewed = {key: summarize(records, key) for key in arms}
    matched = {key: summarize(paired, key) for key in arms}
    if {path: digest(Path(path)) for path in before} != before:
        raise ValueError('an original artifact changed during evaluation')
    result = {
        'photos': n_photos, 'reviewed': len(records), 'matched': len(paired),
        'human_unsure': human_unsure,
        'total_detections': sum(row['detected'] for row in photo_stats),
        'without_reviewed_match': sum(row['without_reviewed_match'] for row in photo_stats),
        'all_reviewed': all_reviewed, 'matched_only': matched, 'paired_outcome_transitions': transitions,
        'photo_stats': photo_stats,
    }
    write_json(out/'metrics.json', result)
    with (out/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(pipeline_console_summary(result['all_reviewed'], human_unsure=human_unsure), ensure_ascii=False),
          flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run(args.config, args.out)


if __name__ == '__main__':
    main()

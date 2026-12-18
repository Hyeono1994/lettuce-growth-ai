"""Prepare and score a frozen, blind human stage review for the visible tray."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from .data import digest, inside, write_json
from .dino_stage import DinoStagePredictor
from .evaluation import greedy_mask_matches
from .inference import Analyzer
from .stage import CLASSES
from .stage_mask_audit import BOX_KEYS, DETECTION_SCORE, MATCH_IOU, mask_ious, pipeline_console_summary, stage_outcome
from .training_data import decode_rle, read_json

POLYGON = ((.015, .30), (.90, .21), (.90, .46), (.015, .53))
FRAME_SIZE = (2592, 1944)
REVIEW_LABELS = (*CLASSES, 'UNSURE', 'FRAGMENT')
DATE_BANDS = ((11, 20), (25, 34), (41, 46))


def annotation_box(annotation):
    x, y, width, height = annotation['bbox']
    return x, y, x+width, y+height


def positioned(box):
    x1, y1, x2, y2 = box
    x, y = (x1+x2)/(2*FRAME_SIZE[0]), (y1+y2)/(2*FRAME_SIZE[1])
    left, right = POLYGON[0][0], POLYGON[1][0]
    if not left <= x <= right:
        return False
    t = (x-left)/(right-left)
    return ((1-t)*POLYGON[0][1] + t*POLYGON[1][1]) <= y <= ((1-t)*POLYGON[3][1] + t*POLYGON[2][1])


def index_coco(path):
    coco = read_json(path)
    grouped = defaultdict(list)
    for ann in coco['annotations']:
        grouped[ann['image_id']].append(ann)
    return {im['id']: im for im in coco['images']}, grouped


def get_image(root, im, expected_sha):
    source = inside(root, im['file_name'])
    if digest(source) != expected_sha:
        raise ValueError('source photo fingerprint changed')
    with Image.open(source) as original:
        if original.getexif().get(274, 1) != 1 or original.size != FRAME_SIZE:
            raise ValueError('visible tray applies only to the calibrated frame')
        return original.convert('RGB')


def stable_order(part):
    return hashlib.sha256(f'tray-stage-review-v001:{part}'.encode()).digest()


def select_samples(manifest, image_records, grouped, transplant, excluded):
    dates = defaultdict(list)
    for row in manifest['images']:
        if not row['image_id'].endswith('_cam1') or row['image_id'] in excluded:
            continue
        im = image_records[row['coco_image_id']]
        if (im['width'], im['height']) != FRAME_SIZE:
            continue
        captured = date.fromisoformat(row['captured_at'][:10])
        dat = (captured-transplant).days+1
        if not any(lo <= dat <= hi for lo, hi in DATE_BANDS):
            continue
        pool = [a for a in grouped[im['id']] if positioned(annotation_box(a)) and not a.get('iscrowd', 0)]
        if len(pool) >= 2:
            dates[dat].append((row, im, pool))
    selection = []
    for start, end in DATE_BANDS:
        eligible_dates = sorted(dat for dat in dates if start <= dat <= end)
        day_indices = [0, len(eligible_dates)//2, len(eligible_dates)-1]
        if len(set(day_indices)) != 3:
            raise ValueError('three separate dates required for each age band')
        for index in day_indices:
            dat = eligible_dates[index]
            row, im, pool = min(dates[dat], key=lambda item: stable_order(item[0]['sha256']))
            picked = sorted(pool, key=lambda ann: stable_order(ann['id']))[:2]
            selection.append((row, im, pool, picked, dat))
    return selection


def predict_photo(image, annotations, analyzer, predictor):
    masks = [decode_rle(a['segmentation'], *FRAME_SIZE) for a in annotations]
    predictions, auto_masks = analyzer.detect(image, DETECTION_SCORE)
    boxes = [tuple(r[k] for k in BOX_KEYS) for r in predictions]
    # Use the same whole-image model call as the app before selecting the tray.
    stages = predictor.predict(image, auto_masks, boxes)
    positions = [i for i, box in enumerate(boxes) if positioned(box)]
    ious = mask_ious(masks, [auto_masks[i] for i in positions])
    return {
        annotations[g]['id']: {**stages[positions[p]], 'mask_iou': float(ious[g, p]),
                               'detection_id': predictions[positions[p]]['instance_id']}
        for g, p in greedy_mask_matches(ious, MATCH_IOU)
    }


def save_review_views(site, key, image, annotation):
    x1, y1, x2, y2 = annotation_box(annotation)
    pad = .24*max(x2-x1, y2-y1)
    bounds = (max(0, int(x1-pad)), max(0, int(y1-pad)),
              min(image.width, int(x2+pad+1)), min(image.height, int(y2+pad+1)))
    target = Image.fromarray(decode_rle(annotation['segmentation'], *FRAME_SIZE)*255).crop(bounds)
    outline = ImageChops.difference(target.filter(ImageFilter.MaxFilter(5)), target.filter(ImageFilter.MinFilter(5)))
    crop = image.crop(bounds)
    crop.paste((201, 51, 229), (0, 0, *crop.size), outline)
    ImageOps.contain(crop, (560, 500), method=Image.Resampling.LANCZOS).save(site/f'{key}.jpg', quality=94)
    context = ImageOps.contain(image, (850, 638), method=Image.Resampling.LANCZOS)
    scale_x, scale_y = context.width/image.width, context.height/image.height
    draw = ImageDraw.Draw(context)
    points = [(x*context.width, y*context.height) for x,y in POLYGON]
    draw.line(points+[points[0]], fill='#ffe856', width=3)
    draw.rectangle((x1*scale_x, y1*scale_y, x2*scale_x, y2*scale_y), outline='#da39ff', width=5)
    context.save(site/f'{key}-context.jpg', quality=90)


def prepare(config_path, out):
    import torch

    cfg = read_json(config_path)
    old = read_json(cfg['source_config'])
    label_spec = read_json('config/local-age.json')
    if label_spec['day_origin'] != 1 or label_spec['seasons']['2nd']['confirmed'] is not True:
        raise ValueError('confirmed second-season sampling dates required')
    transplant = date.fromisoformat(label_spec['seasons']['2nd']['transplant_date'])
    data = Path('data/processed/yolo-pilot-v001/2nd')
    images, grouped = index_coco(data/'coco.json')
    manifest = read_json(data/'manifest.json')
    seen = set()
    for path in ('reports/roi-late-audit-v001/plan.json', 'reports/visible-tray-probe-v001/plan.json'):
        plan = read_json(path)
        for row in plan.get('source_photos', plan.get('inputs', [])):
            seen.add(Path(row['filename']).stem)
    selection = select_samples(manifest, images, grouped, transplant, seen)
    second_plan = [
        {'photo_id': im['id'], 'photo_sha256': row['sha256'], 'dat_for_sampling': dat,
         'annotation_ids': [a['id'] for a in picked]}
        for row, im, _, picked, dat in selection
    ]
    candidate = Path('runs/stage-mask-adaptation-v001/paired-mask.pth')
    plan = {'sample': second_plan, 'stage_head_sha256': digest(candidate),
            'detector_sha256': digest(Path(old['binary_weights'])),
            'geometry': POLYGON, 'detection_score': DETECTION_SCORE, 'match_iou': MATCH_IOU,
            'stage_score': .60, 'exposed_to_reviewer': 'images and morphology criteria only',
            'source_coco_sha256': digest(data/'coco.json')}
    batch = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    site = out/'site'
    site.mkdir()
    write_json(out/'plan.json', {'batch': batch, **plan})

    torch.set_num_threads(4)
    device = cfg.get('device', 'cuda')
    analyzer = Analyzer(old['binary_weights'], device, allow_research=True)
    predictor = DinoStagePredictor(candidate, cfg['backbone_dir'], device, allow_research=True)
    records = []
    for item, im, pool, picked, _ in selection:
        image = get_image(old['source_root'], im, item['sha256'])
        matches = predict_photo(image, pool, analyzer, predictor)
        for ann in picked:
            key = f'T{len(records)+1:02d}'
            records.append({'id': key, 'photo_sha256': item['sha256'], 'annotation_id': ann['id'],
                            'prediction': matches.get(ann['id'])})
            save_review_views(site, key, image, ann)
        print(f'Frozen new cases: {len(records)}/18', flush=True)
    # Display order is independent of crop dates, confidence, and predicted stage.
    display = sorted((row['id'] for row in records), key=stable_order)
    template = (Path(__file__).parent/'static'/'tray_stage_review.html').read_text(encoding='utf-8')
    (site/'index.html').write_text(template.replace('{{PAYLOAD}}', json.dumps({'batch': batch, 'ids': display})),
                                  encoding='utf-8')
    write_json(out/'frozen-predictions.json', {'batch': batch, 'cases': records})

    # Existing cam1 annotations are useful only as an in-training check.
    first_images, first_grouped = index_coco(old['coco'])
    relevant = defaultdict(list)
    for row in read_json(old['review_manifest'])['records']:
        if (row['human_confirmed'] is True and row['image_id'].endswith('_cam1') and
                row['observed_stage'] in CLASSES):
            x,y,w,h = row['bbox']
            if positioned((x,y,x+w,y+h)):
                relevant[row['coco_image_id']].append(row)
    outcome_rows = []
    for photo_id, rows in relevant.items():
        image = get_image(old['source_root'], first_images[photo_id], rows[0]['image_sha256'])
        pool = [a for a in first_grouped[photo_id] if positioned(annotation_box(a))]
        matches = predict_photo(image, pool, analyzer, predictor)
        for row in rows:
            pred = matches.get(row['polygon_annotation_id'])
            outcome_rows.append({'id': row['review_id'], 'truth': row['observed_stage'],
                                 'original_split_role': row['split_role'],
                                 'model': pred, 'outcome': stage_outcome(row['observed_stage'], pred)})
    write_json(out/'existing-label-sanity.json', {'cases': outcome_rows,
        'counts': dict(Counter(r['outcome'] for r in outcome_rows)), 'independent_evaluation': False})
    print(f'Review batch {batch}, existing check: {Counter(r["outcome"] for r in outcome_rows)}', flush=True)


def score(run_dir, csv_path):
    root = Path(run_dir)
    target = root/'human-stage-score.json'
    if target.exists():
        raise ValueError('preserve existing review score')
    document = read_json(root/'frozen-predictions.json')
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['batch', 'id', 'human_stage']:
            raise ValueError('export the CSV from the blind review page')
        choices = {}
        for row in reader:
            if row['batch'] != document['batch'] or row['human_stage'] not in REVIEW_LABELS or row['id'] in choices:
                raise ValueError('wrong batch, repeated ID, or unfinished decision')
            choices[row['id']] = row['human_stage']
    if choices.keys() != {r['id'] for r in document['cases']}:
        raise ValueError('all review IDs required')
    records = []
    for row in document['cases']:
        human = choices[row['id']]
        outcome = stage_outcome(human, row['prediction']) if human in CLASSES else 'not_scoreable'
        records.append({**row, 'human': human, 'outcome': outcome})
    denominator = sum(row['human'] in CLASSES for row in records)
    human_unsure = sum(row['human'] == 'UNSURE' for row in records)
    human_fragment = sum(row['human'] == 'FRAGMENT' for row in records)
    counts = Counter(row['outcome'] for row in records)
    summary = pipeline_console_summary(
        {'tray_auto': {'correct': counts['correct'], 'wrong': counts['wrong'],
                       'abstain': counts['abstain'], 'unmatched': counts['unmatched'], 'total': denominator}},
        human_unsure=human_unsure, human_fragment=human_fragment,
    )
    write_json(target, {'cases': records, 'stage_denominator': denominator, 'counts': dict(counts),
                        'human_unsure': human_unsure, 'human_fragment': human_fragment,
                        'accuracy_including_misses_and_abstentions': counts['correct']/denominator if denominator else None,
                        'per_stage': {stage: dict(Counter(r['outcome'] for r in records if r['human']==stage))
                                      for stage in CLASSES},
                        'review_csv_sha256': digest(Path(csv_path)), 'used_for_training': False})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    make = commands.add_parser('prepare')
    make.add_argument('--config', required=True)
    make.add_argument('--out', required=True)
    compare = commands.add_parser('score')
    compare.add_argument('--run', required=True)
    compare.add_argument('--csv', required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.config, args.out)
    else:
        score(args.run, args.csv)


if __name__ == '__main__':
    main()

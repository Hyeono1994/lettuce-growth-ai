"""Prepare and import visible head boxes without replacing human stage labels."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageOps

from lettuce_ai.data import digest, write_json
from lettuce_ai.dino_stage import center_crop
from lettuce_ai.inference import Analyzer
from lettuce_ai.stage_mask_audit import BOX_KEYS, DETECTION_SCORE, mask_ious
from lettuce_ai.training_data import decode_rle, read_json
from lettuce_ai.tray_stage_review import FRAME_SIZE, annotation_box, get_image, index_coco, positioned

SOURCE = Path('reports/front-morphology-review-v001')
DATA = Path('data/processed/yolo-pilot-v001/2nd')
STATIC = Path('src/lettuce_ai/static/head_geometry_review.html')
COORDS = ('x1', 'y1', 'x2', 'y2')
CSV_FIELDS = ('batch', 'id', 'status', *COORDS)
VISIBILITY = ('visible', 'no_head', 'unclear')


def crop_bounds(box):
    x1, y1, x2, y2 = box
    pad = .18 * max(x2 - x1, y2 - y1)
    return (max(0, math.floor(x1 - pad)), max(0, math.floor(y1 - pad)),
            min(FRAME_SIZE[0], math.ceil(x2 + pad)), min(FRAME_SIZE[1], math.ceil(y2 + pad)))


def draw_assets(image, box, crop, site, key):
    zoom = ImageOps.contain(image.crop(crop), (920, 790), method=Image.Resampling.LANCZOS)
    zoom.save(site/f'{key}.jpg', quality=96)
    context = ImageOps.contain(image, (960, 720), method=Image.Resampling.LANCZOS)
    scale = context.width / image.width
    ImageDraw.Draw(context).rectangle([v * scale for v in box], outline='#e649fa', width=5)
    context.save(site/f'{key}-context.jpg', quality=90)


def prepare(out):
    import torch

    original_plan = read_json(SOURCE/'plan.json')
    original = read_json(SOURCE/'human-stage-score.json')
    if (original['batch'] != original_plan['batch'] or
            original['review_csv_sha256'] != digest(SOURCE/'reviewed-human.csv')):
        raise ValueError('confirmed morphology review does not match its CSV')
    config = read_json('config/local-stage-pretrained-v001.json')
    source = read_json(config['source_config'])
    detector_sha = digest(Path(source['binary_weights']))
    if (original_plan['detector_sha256'] != detector_sha or
            original_plan['source_coco_sha256'] != digest(DATA/'coco.json')):
        raise ValueError('expected the detector and dataset frozen for the previous review')
    reviewed = {r['id']: r for r in original['cases']}
    selected = [row for row in original_plan['cases'] if reviewed[row['id']]['human']['stage'] in ('HI', 'HE')]
    if not selected:
        raise ValueError('at least one confirmed HI or HE case is required')
    images, annotations = index_coco(DATA/'coco.json')
    torch.set_num_threads(4)
    detector = Analyzer(source['binary_weights'], config.get('device', 'cuda'), allow_research=True)
    out.mkdir(parents=True, exist_ok=False)
    site = out/'site'
    site.mkdir()
    cases = []
    for row in selected:
        key = row['id']
        human = reviewed[key]['human']
        prediction = reviewed[key]['prediction']
        if prediction is None:
            raise ValueError('a comparable automatic mask is required')
        pid = row['photo_id']
        annotation, = [a for a in annotations[pid] if a['id'] == row['annotation_id']]
        image = get_image(source['source_root'], images[pid], row['photo_sha256'])
        detections, masks = detector.detect(image, DETECTION_SCORE)
        idx = prediction['detection_id'] - 1
        auto_box = tuple(detections[idx][k] for k in BOX_KEYS)
        reference = decode_rle(annotation['segmentation'], *FRAME_SIZE)
        overlap = float(mask_ious([reference], [masks[idx]])[0, 0])
        if not positioned(auto_box) or abs(overlap - prediction['mask_iou']) > 1e-5:
            raise ValueError('automatic mask differs from the recorded front review')
        _, fixed = center_crop(image, masks[idx], auto_box)
        box = annotation_box(annotation)
        crop = crop_bounds(box)
        draw_assets(image, box, crop, site, key)
        cases.append({**row, 'human_morphology': human, 'crop_bounds': crop,
                      'plant_bbox': box, 'auto_bbox': auto_box, 'fixed_center_bounds': fixed['bounds'],
                      'auto_mask_iou': overlap})
    plan = {'source_review_sha256': digest(SOURCE/'human-stage-score.json'), 'cases': cases,
            'frame_size': FRAME_SIZE, 'detector_sha256': detector_sha,
            'coordinate_system': 'fractions of the entire unmasked review crop',
            'scope': 'visible RGB projection of the head; historical front-tray development cases'}
    batch = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    order = sorted((r['id'] for r in cases),
                   key=lambda key: hashlib.sha256(f'{batch}:{key}'.encode()).hexdigest())
    write_json(out/'plan.json', {'batch': batch, 'display_order': order, **plan})
    page = STATIC.read_text(encoding='utf-8')
    (site/'index.html').write_text(page.replace('{{PAYLOAD}}', json.dumps({'batch': batch, 'ids': order})),
                                  encoding='utf-8')
    print(f'Prepared {len(cases)} cases, batch {batch}', flush=True)


def read_choices(csv_path, batch, ids):
    choices = {}
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError('CSV exported by the head geometry review is required')
        for row in reader:
            key, status = row['id'], row['status']
            if (None in row or row['batch'] != batch or key not in ids
                    or key in choices or status not in VISIBILITY):
                raise ValueError('invalid batch, review ID, or visibility')
            raw = [row[k] for k in COORDS]
            fractions = None
            if status == 'visible':
                fractions = tuple(float(v) for v in raw)
                x1, y1, x2, y2 = fractions
                if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    raise ValueError('head box must have positive dimensions inside the crop')
            elif raw != [''] * 4:
                raise ValueError('box coordinates are only valid for a visible head')
            choices[key] = (status, fractions)
    if choices.keys() != ids:
        raise ValueError('every planned photo needs a completed review')
    return choices


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def calculate(case, status, fractions):
    record = {'id': case['id'], 'stage': case['human_morphology']['stage'], 'status': status}
    if status != 'visible':
        return record
    x, y, right, bottom = case['crop_bounds']
    w, h = right - x, bottom - y
    x1, y1, x2, y2 = head = [base + value * size for base, value, size in
                            zip((x, y, x, y), fractions, (w, h, w, h), strict=True)]
    area = (x2 - x1) * (y2 - y1)
    ax1, ay1, ax2, ay2 = case['auto_bbox']
    aw, ah = ax2 - ax1, ay2 - ay1
    record.update(
        visible_head_bbox_px=head,
        width_over_plant_width=(x2 - x1) / aw,
        height_over_plant_height=(y2 - y1) / ah,
        center_offset_in_plant_widths=((x1 + x2) - (ax1 + ax2)) / (2 * aw),
        center_offset_in_plant_heights=((y1 + y2) - (ay1 + ay2)) / (2 * ah),
        head_covered_by_fixed_center=intersection(head, case['fixed_center_bounds']) / area,
        head_covered_by_plant_bbox=intersection(head, case['plant_bbox']) / area,
    )
    return record


def score(run, csv_path):
    archive = run/'reviewed-heads.csv'
    target = run/'geometry.json'
    if archive.exists() or target.exists():
        raise ValueError('preserve existing head review')
    plan = read_json(run/'plan.json')
    cases = plan['cases']
    choices = read_choices(csv_path, plan['batch'], {row['id'] for row in cases})
    rows = [calculate(row, *choices[row['id']]) for row in cases]
    summary = {}
    for stage in ('HI', 'HE'):
        relevant = [r for r in rows if r['stage'] == stage]
        visible = [r for r in relevant if r['status'] == 'visible']
        summary[stage] = {
            'counts': dict(Counter(r['status'] for r in relevant)),
            'median_head_width_fraction': median(r['width_over_plant_width'] for r in visible) if visible else None,
            'median_fixed_center_coverage': median(r['head_covered_by_fixed_center'] for r in visible) if visible else None,
        }
    with archive.open('xb') as stream:
        stream.write(csv_path.read_bytes())
    write_json(target, {'batch': plan['batch'], 'cases': rows, 'summary': summary,
                        'review_csv_sha256': digest(archive), 'scope': plan['scope']})
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('prepare')
    create.add_argument('--out', required=True, type=Path)
    collect = sub.add_parser('score')
    collect.add_argument('--run', required=True, type=Path)
    collect.add_argument('--csv', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.out)
    else:
        score(args.run, args.csv)

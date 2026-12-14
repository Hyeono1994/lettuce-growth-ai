"""Test low-dimensional head-edge and outer-leaf features on known head locations."""
import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from lettuce_ai.age_model import fit_ridge, ridge_predict
from lettuce_ai.data import digest, write_json
from lettuce_ai.inference import Analyzer
from lettuce_ai.stage_mask_audit import BOX_KEYS, DETECTION_SCORE, mask_ious
from lettuce_ai.training_data import decode_rle, read_json
from lettuce_ai.tray_stage_review import FRAME_SIZE, get_image, index_coco

DATA = Path('data/processed/yolo-pilot-v001/2nd')
GEOMETRY = Path('reports/front-head-geometry-v001')
STAGE = Path('reports/front-morphology-review-v001')
RESOLUTION = 256
REGULARIZATION = 4.
DATE_BUFFER = 1
GAMMAS = (.85, 1., 1.15)
WIDTH = ('head_width_fraction',)
HEAD = ('head_strong_edge_fraction', 'head_radial_gradient_alignment', 'head_ring_edge_coverage')
OUTER = ('outer_area_fraction', 'outer_radial_extent_variation', 'outer_radial_gradient_alignment')
FEATURES = {'width': WIDTH, 'head_edges': WIDTH + HEAD, 'head_and_outer': WIDTH + HEAD + OUTER}
RING_MEASURES = ('radial_band', 'sector_presence')


def normalized_patch(image, mask, box, head):
    x1, y1, x2, y2 = box
    edge = 1.08 * max(x2 - x1, y2 - y1)
    left, top = (x1 + x2 - edge) / 2, (y1 + y2 - edge) / 2
    bounds = (left, top, left + edge, top + edge)
    shape = (RESOLUTION, RESOLUTION)
    pixels = image.convert('L').transform(shape, Image.Transform.EXTENT, bounds, Image.Resampling.BILINEAR)
    region = Image.fromarray(np.asarray(mask, dtype=np.uint8)).transform(
        shape, Image.Transform.EXTENT, bounds, Image.Resampling.NEAREST
    )
    hx1, hy1, hx2, hy2 = head
    scale = RESOLUTION / edge
    center_x = ((hx1 + hx2) / 2 - left) * scale
    center_y = ((hy1 + hy2) / 2 - top) * scale
    cols = np.arange(RESOLUTION) + .5 - center_x
    rows = np.arange(RESOLUTION) + .5 - center_y
    dx, dy = np.meshgrid(cols, rows)
    radius = np.hypot(dx / ((hx2 - hx1) * scale / 2), dy / ((hy2 - hy1) * scale / 2))
    return pixels, np.asarray(region, dtype=bool), dx, dy, radius


def edge_alignment(gx, gy, dx, dy, magnitude):
    denominator = np.maximum(magnitude * np.hypot(dx, dy), 1e-9)
    radial_cosine = np.clip((gx * dx + gy * dy) / denominator, -1., 1.)
    # A gradient pointing away from the marked center has a tangential edge.
    return 2 * radial_cosine**2 - 1


def ring_coverage(ring, head_region, radius, sectors, measure):
    if measure == 'sector_presence':
        return sum(np.count_nonzero(ring & (sectors == i)) >= 8 for i in range(8)) / 8
    # A continuous ring needs aligned edges at a similar radius in several directions.
    continuity = []
    for lower, upper in zip((.2, .36, .52, .68, .84), (.36, .52, .68, .84, 1.), strict=True):
        band = head_region & (radius >= lower) & (radius <= upper)
        support = []
        for i in range(8):
            sector = band & (sectors == i)
            count = np.count_nonzero(sector)
            support.append(np.count_nonzero(ring & sector) / count if count >= 16 else 0.)
        continuity.append(float(np.quantile(support, .25)))
    return max(continuity)


def extract(image, mask, box, head, width, gamma, measure):
    pixels, plant, dx, dy, radius = normalized_patch(image, mask, box, head)
    lut = [round(255 * (i / 255)**gamma) for i in range(256)]
    gray = np.asarray(pixels.point(lut).filter(ImageFilter.GaussianBlur(1.0)), dtype=float) / 255
    gy, gx = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    # Keep silhouette edges out of the texture statistics while retaining the full silhouette for extent.
    interior = np.asarray(Image.fromarray(plant).filter(ImageFilter.MinFilter(7)), dtype=bool)
    head_region = interior & (radius >= .2) & (radius <= 1.)
    near_outer = interior & (radius > 1.) & (radius <= 2.)
    if min(head_region.sum(), near_outer.sum()) < 32:
        raise ValueError('insufficient plant support around the annotated head')
    strong = magnitude > max(float(np.quantile(magnitude[interior], .75)), 1e-6)
    aligned = edge_alignment(gx, gy, dx, dy, magnitude)
    sectors = ((np.arctan2(dy, dx) + np.pi) * 8 / (2 * np.pi)).astype(int) % 8
    ring = head_region & strong & (aligned >= .5)
    reach = []
    for sector in range(8):
        in_sector = plant & (sectors == sector)
        reach.append(float(np.quantile(radius[in_sector], .9)) if in_sector.any() else 0.)

    def weighted_alignment(region):
        weight = magnitude[region]
        return float(aligned[region] @ weight / max(weight.sum(), 1e-9))

    return {
        'head_width_fraction': width,
        'head_strong_edge_fraction': float(strong[head_region].mean()),
        'head_radial_gradient_alignment': weighted_alignment(head_region),
        'head_ring_edge_coverage': ring_coverage(ring, head_region, radius, sectors, measure),
        'outer_area_fraction': float(np.count_nonzero(plant & (radius > 1.)) / plant.sum()),
        'outer_radial_extent_variation': float(np.std(reach) / np.mean(reach)),
        'outer_radial_gradient_alignment': weighted_alignment(near_outer),
    }


def collect(cases, plan, source, analyzer, out, measure):
    photos, annotations = index_coco(DATA/'coco.json')
    reviewed = {row['id']: row for row in read_json(STAGE/'human-stage-score.json')['cases']}
    features = {}
    for row in cases:
        frozen = plan[row['id']]
        pid = frozen['photo_id']
        image = get_image(source, photos[pid], frozen['photo_sha256'])
        detections, masks = analyzer.detect(image, DETECTION_SCORE)
        idx = reviewed[row['id']]['prediction']['detection_id'] - 1
        box = tuple(detections[idx][key] for key in BOX_KEYS)
        ann = next(a for a in annotations[pid] if a['id'] == frozen['annotation_id'])
        reference = decode_rle(ann['segmentation'], *FRAME_SIZE)
        iou = float(mask_ious([reference], [masks[idx]])[0, 0])
        if not np.allclose(box, frozen['auto_bbox'], rtol=0, atol=1e-5) or abs(iou - frozen['auto_mask_iou']) > 1e-5:
            raise ValueError('detector result differs from the head review')
        features[row['id']] = {str(gamma): extract(image, masks[idx], box, row['visible_head_bbox_px'],
                                                  row['width_over_plant_width'], gamma, measure)
                               for gamma in GAMMAS}
        print(f"Extracted {len(features)}/{len(cases)} verified head locations", flush=True)
    write_json(out/'features.json', features)
    return features


def compare(cases, folds, features):
    labels = {r['id']: r['stage'] for r in cases}

    def vector(key, columns, gamma=1.):
        return [features[key][str(gamma)][column] for column in columns]

    results = []
    for row in cases:
        key = row['id']
        ids = folds[key]
        counts = Counter(labels[t] for t in ids)
        if counts.keys() != {'HI', 'HE'}:
            raise ValueError('both stages are required in every date-separated training fold')
        weights = {t: len(ids) / (2 * counts[labels[t]]) for t in ids}
        fits = {}
        for arm, columns in FEATURES.items():
            trained = fit_ridge([vector(t, columns) for t in ids], [int(labels[t] == 'HE') for t in ids],
                                ids, alpha=REGULARIZATION, photo_weights=weights)
            fits[arm] = {}
            for gamma in GAMMAS:
                score = float(ridge_predict(vector(key, columns, gamma), trained))
                fits[arm][str(gamma)] = {'score': score, 'stage': 'HE' if score >= .5 else 'HI'}
        results.append({'id': key, 'truth': row['stage'], 'training_ids': ids, 'predictions': fits})
    summary = {}
    for arm in FEATURES:
        summary[arm] = {
            'correct_by_gamma': {str(gamma): sum(r['truth'] == r['predictions'][arm][str(gamma)]['stage']
                                                for r in results) for gamma in GAMMAS},
            'by_stage': {stage: dict(Counter(r['predictions'][arm]['1.0']['stage'] for r in results
                                            if r['truth'] == stage)) for stage in ('HI', 'HE')},
            'gamma_sensitive_count': sum(len({r['predictions'][arm][str(gamma)]['stage']
                                              for gamma in GAMMAS}) > 1 for r in results),
        }
    return {'cases': results, 'summary': summary}


def run(out, measure):
    import torch

    torch.set_num_threads(4)
    geometry_path = GEOMETRY/'geometry.json'
    geometry = read_json(geometry_path)
    plan = read_json(GEOMETRY/'plan.json')
    stage_plan = read_json(STAGE/'plan.json')
    cfg = read_json('config/local-stage-pretrained-v001.json')
    source = read_json(cfg['source_config'])
    if (geometry['batch'] != plan['batch'] or
            geometry['review_csv_sha256'] != digest(GEOMETRY/'reviewed-heads.csv') or
            plan['source_review_sha256'] != digest(STAGE/'human-stage-score.json') or
            plan['detector_sha256'] != digest(Path(source['binary_weights'])) or
            stage_plan['source_coco_sha256'] != digest(DATA/'coco.json')):
        raise ValueError('source or review provenance changed')
    cases = [r for r in geometry['cases'] if r['status'] == 'visible']
    by_key = {row['id']: row for row in plan['cases']}
    photos = {r['coco_image_id']: r for r in read_json(DATA/'manifest.json')['images']}
    days = {}
    for row in cases:
        prior = by_key[row['id']]
        photo = photos[prior['photo_id']]
        if row['stage'] != prior['human_morphology']['stage'] or photo['sha256'] != prior['photo_sha256']:
            raise ValueError('photo or human stage differs')
        days[row['id']] = date.fromisoformat(photo['capture_date'])
    folds = {key: [other for other in days if abs((days[key] - days[other]).days) > DATE_BUFFER
                   and by_key[key]['photo_sha256'] != by_key[other]['photo_sha256']] for key in days}
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'plan.json', {
        'geometry_sha256': digest(geometry_path), 'geometry_plan_sha256': digest(GEOMETRY/'plan.json'),
        'detector_sha256': plan['detector_sha256'], 'arms': FEATURES, 'folds': folds,
        'scope': 'previously reviewed visible heads only; two-class development diagnostic with human head boxes',
        'date_buffer_days': DATE_BUFFER, 'ridge_alpha': REGULARIZATION, 'stage_threshold': .5,
        'balanced_training_classes': True, 'gamma_perturbations_evaluation_only': GAMMAS,
        'ring_measure': measure,
    })
    detector = Analyzer(source['binary_weights'], cfg['device'], allow_research=True)
    features = collect(cases, by_key, source['source_root'], detector, out, measure)
    outcome = compare(cases, folds, features)
    write_json(out/'results.json', outcome)
    print(json.dumps(outcome['summary']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ring-measure', choices=RING_MEASURES, default=RING_MEASURES[0])
    args = parser.parse_args()
    run(args.out, args.ring_measure)

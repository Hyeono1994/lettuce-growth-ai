"""Compare fixed camera-area filtering and image DAT errors on local photos."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, median

from PIL import Image, ImageDraw, ImageOps

from .data import digest, inside, write_json
from .evaluation import greedy_mask_matches
from .inference import Analyzer
from .stage_mask_audit import BOX_KEYS, DETECTION_SCORE, MATCH_IOU, mask_ious
from .training_data import decode_rle, read_json

AREA_BOTTOM = {'cam0': .82, 'cam1': .80}
FRAME_SIZE = (2592, 1944)
FILENAME = re.compile(r'^bed\d+_(\d{8})_\d{6}_(cam\d+)$', re.I)
AUDIT_DAT = (47, 50, 54, 59)
COMPARISON_DAT = (43, 45, 46)
CAMERAS = ('cam0', 'cam1', 'cam2')


def inside_growing_area(camera, size, box):
    """Screen lower work space while leaving camera 2 and unknown views intact."""
    if camera not in AREA_BOTTOM or size != FRAME_SIZE:
        return True
    center_y = (box[1] + box[3]) / (2 * size[1])
    return center_y <= AREA_BOTTOM[camera]


def photo_info(path, transplant):
    capture, camera = FILENAME.fullmatch(Path(path).stem).groups()
    day = date.fromisoformat(capture)
    return (day-transplant).days+1, camera.lower()


def summarize_photo_ages(rows, key):
    valid = [row for row in rows if row[key] is not None]
    errors = [row[key]-row['dat'] for row in valid]
    return {'photos': len(rows), 'with_estimate': len(valid),
            'mean_prediction': mean(row[key] for row in valid) if valid else None,
            'mae': mean(abs(error) for error in errors) if errors else None,
            'bias': mean(errors) if errors else None,
            'underestimated': sum(error < 0 for error in errors)}


def save_exclusions(out, excluded):
    if not excluded:
        return
    for start in range(0, len(excluded), 20):
        page = excluded[start:start+20]
        lines = (len(page)+3)//4
        board = Image.new('RGB', (1040, 48+184*lines), 'white')
        draw = ImageDraw.Draw(board)
        draw.text((12, 12), 'Masks removed by the camera-area rule', fill='black', font_size=20)
        for i, (thumb, caption) in enumerate(page):
            x, y = 10+i%4*260, 47+i//4*184
            draw.text((x, y), caption, fill='black', font_size=16)
            board.paste(ImageOps.contain(thumb, (243, 150)), (x, y+25))
        board.save(out/f'excluded-{start//20+1:02d}.jpg', quality=91)


def build_inputs(args):
    config = read_json(args.stage_config)
    settings = read_json(args.age_config)
    season = settings['seasons']['2nd']
    if settings.get('day_origin') != 1 or not season['confirmed']:
        raise ValueError('confirmed second crop transplant date with day-one indexing required')
    transplant = date.fromisoformat(season['transplant_date'])
    coco = read_json(args.coco)
    manifest = read_json(Path(args.coco).with_name('manifest.json'))
    by_stem = {Path(image['file_name']).stem: image for image in coco['images']}
    by_sha_name = {row['image_id']: row['sha256'] for row in manifest['images']}
    annotations = defaultdict(list)
    for annotation in coco['annotations']:
        annotations[annotation['image_id']].append(annotation['segmentation'])
    with Path(args.age_labels).open(encoding='utf-8-sig', newline='') as stream:
        label_rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in label_rows:
        dat = int(row['ground_truth_age_days'])
        if row['season_id'] == '2nd' and dat in COMPARISON_DAT:
            image = by_stem[row['image_id']]
            observed = photo_info(image['file_name'], transplant)
            if observed[0] != dat or observed[1] not in AREA_BOTTOM:
                raise ValueError('annotated comparison cohort differs from the expected camera/date scope')
            groups[observed].append(image)
    comparison = [
        sorted(images, key=lambda row: row['file_name'])[len(images)*quartile//4]
        for _, images in sorted(groups.items()) for quartile in (1, 3)
    ]
    if len(comparison) != 12 or len({image['id'] for image in comparison}) != 12:
        raise ValueError('expected 12 distinct partially annotated photos')

    export_root = config['source_root']
    late, comparator, anchors = [], [], []
    for row in read_json(args.samples)['photos']:
        path = inside(args.late_root, row['photo_relative_path'])
        dat, camera = photo_info(path, transplant)
        if (dat, camera) != (row['dat'], row['camera_id']) or path.stem in by_stem:
            raise ValueError('late sample identity or annotation scope changed')
        late.append((path, dat, camera, None, None, 'late'))
    if Counter((d, c) for _, d, c, *_ in late) != Counter({(d, c): 2 for d in AUDIT_DAT for c in CAMERAS}):
        raise ValueError('expected two late samples per date and camera')

    for image in comparison:
        path = inside(export_root, image['file_name'])
        dat, camera = photo_info(path, transplant)
        comparator.append((path, dat, camera, annotations[image['id']], by_sha_name[path.stem], 'annotated'))
    for anchor in args.anchor:
        path = Path(anchor).resolve()
        dat, camera = photo_info(path, transplant)
        image = by_stem.get(path.stem)
        anchors.append((path, dat, camera, annotations[image['id']] if image else None,
                        by_sha_name.get(path.stem), 'anchor'))
    photos = late + comparator + anchors
    if len({row[0].stem for row in photos}) != len(photos):
        raise ValueError('overlapping image names across cohorts')
    return config, photos


def run(args):
    import torch

    config, photos = build_inputs(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    photo_hashes = [digest(path) for path, *_ in photos]
    write_json(out/'plan.json', {
        'source_photos': [
            {'number': i, 'filename': path.name, 'dat': dat, 'camera': camera, 'scope': scope, 'sha256': sha}
            for i, ((path, dat, camera, _, _, scope), sha) in enumerate(zip(photos, photo_hashes), 1)
        ],
        'frame_size': list(FRAME_SIZE), 'bbox_center_y_max': AREA_BOTTOM,
        'cam2_and_unknown_camera': 'no filter', 'detection_score': DETECTION_SCORE, 'mask_match_iou': MATCH_IOU,
        'age_aggregation': 'median predicted DAT per photo; compare retained outputs without rescoring',
        'metadata_predictions': 'calculated DAT used as evaluation target only',
        'scope': 'camera ROI development; no stage accuracy, complete mask AP or independent crop claim',
        'source_artifacts_sha256': {
            str(path): digest(Path(path))
            for path in (args.coco, args.samples, args.age_labels, config['binary_weights'], args.age_weights)
        },
    })
    torch.set_num_threads(4)
    analyzer = Analyzer(config['binary_weights'], args.device, allow_research=True, age_weights=args.age_weights)
    per_photo, per_detection, excluded = [], [], []
    for i, ((path, dat, camera, annotation, sha, scope), observed_sha) in enumerate(zip(photos, photo_hashes), 1):
        if sha and observed_sha != sha:
            raise ValueError('reference photo source changed')
        with Image.open(path) as original:
            if annotation and original.getexif().get(274, 1) != 1:
                raise ValueError('annotation geometry requires EXIF alignment')
            image = ImageOps.exif_transpose(original).convert('RGB')
        rows, masks = analyzer.detect(image, DETECTION_SCORE)
        boxes = [tuple(row[key] for key in BOX_KEYS) for row in rows]
        keep = [index for index, box in enumerate(boxes) if inside_growing_area(camera, image.size, box)]
        keep_set = set(keep)
        ages = analyzer.age_predictor.predict(image, masks, boxes)
        before = [row['age_days'] for row in ages if row['age_days'] is not None]
        after = [ages[index]['age_days'] for index in keep if ages[index]['age_days'] is not None]
        reference = None
        if annotation is not None:
            ref = [decode_rle(mask, *image.size) for mask in annotation]
            ious = mask_ious(ref, masks)
            old = dict(greedy_mask_matches(ious, MATCH_IOU))
            new = dict(greedy_mask_matches(ious[:, keep], MATCH_IOU))
            reference = {'polygons': len(ref), 'matched_before': len(old), 'matched_after': len(new),
                         'lost_reference_matches': len(old.keys()-new.keys()),
                         'gained_reference_matches': len(new.keys()-old.keys()),
                         'removed_previously_matched_detections': sum(d not in keep_set for d in old.values())}
        per_photo.append({
            'photo_number': i, 'camera': camera, 'dat': dat, 'scope': scope,
            'detected_before': len(rows), 'detected_after': len(keep), 'removed': len(rows)-len(keep),
            'dat_estimates_before': len(before), 'dat_estimates_after': len(after),
            'median_before': median(before) if before else None, 'median_after': median(after) if after else None,
            'reference': reference,
        })
        for index, (row, box, age) in enumerate(zip(rows, boxes, ages, strict=True)):
            removed = index not in keep_set
            per_detection.append({
                'photo_number': i, 'camera': camera, 'dat': dat, 'scope': scope,
                'detection_id': row['instance_id'], 'score': row['score'], 'roi_removed': removed,
                'age_days': age['age_days'], **dict(zip(BOX_KEYS, box)),
            })
            if removed:
                x1, y1, x2, y2 = box
                margin = .30*max(x2-x1, y2-y1)
                thumb = image.crop((max(0, int(x1-margin)), max(0, int(y1-margin)),
                                    min(image.width, int(x2+margin)), min(image.height, int(y2+margin))))
                thumb.thumbnail((243, 150), Image.Resampling.LANCZOS)
                excluded.append((thumb, f'Photo {i}, mask {index+1} ({camera})'))
        if i % 5 == 0 or i == len(photos):
            print(f'processed {i}/{len(photos)} photos', flush=True)

    late = [row for row in per_photo if row['scope']=='late']
    verified = [row['reference'] for row in per_photo if row['scope']=='annotated']
    result = {
        'late': {
            'detected_before': sum(row['detected_before'] for row in late),
            'detected_after': sum(row['detected_after'] for row in late),
            'per_camera_removed': {cam: sum(row['removed'] for row in late if row['camera']==cam) for cam in CAMERAS},
            'before': summarize_photo_ages(late, 'median_before'), 'after': summarize_photo_ages(late, 'median_after'),
            'by_dat': {str(dat): {
                'before': summarize_photo_ages([row for row in late if row['dat']==dat], 'median_before'),
                'after': summarize_photo_ages([row for row in late if row['dat']==dat], 'median_after'),
            } for dat in AUDIT_DAT},
        },
        'annotated': {key: sum(row[key] for row in verified) for key in verified[0]},
        'anchors': [row for row in per_photo if row['scope']=='anchor'],
        'per_photo': per_photo,
    }
    save_exclusions(out, excluded)
    with (out/'detections.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_detection[0]))
        writer.writeheader()
        writer.writerows(per_detection)
    write_json(out/'metrics.json', result)
    print(json.dumps({key: value for key, value in result.items() if key!='per_photo'}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-config', required=True)
    parser.add_argument('--age-config', required=True)
    parser.add_argument('--age-weights', required=True)
    parser.add_argument('--age-labels', required=True)
    parser.add_argument('--coco', required=True)
    parser.add_argument('--samples', required=True)
    parser.add_argument('--late-root', required=True)
    parser.add_argument('--anchor', action='append', default=[])
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())


if __name__ == '__main__':
    main()

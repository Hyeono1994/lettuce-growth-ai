"""Select new review crops from a frozen pilot split without propagating labels."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .data import digest, inside, write_json


def select_candidates(split, coco, previous, per_role, seed=43, id_start=31):
    if not per_role or set(per_role) - {'train', 'val'} or any(n <= 0 for n in per_role.values()):
        raise ValueError('positive train/validation sample counts required')
    if id_start < 1:
        raise ValueError('positive review id start required')
    previous_rows = previous['records']
    used = {(r['season_id'], int(r['coco_image_id']), int(r['polygon_annotation_id'])) for r in previous_rows}
    old_ids = {r['review_id'] for r in previous_rows}
    old_images = {r['image_id'] for r in previous_rows}
    image_by_id = {r['id']: r for r in coco['images']}
    ann_by_image = defaultdict(list)
    ann_ids = set()
    for ann in coco['annotations']:
        if ann['id'] in ann_ids:
            raise ValueError('duplicate polygon annotation id')
        ann_ids.add(ann['id'])
        ann_by_image[ann['image_id']].append(ann)
    roles, groups = {}, defaultdict(set)
    for role in per_role:
        for row in split[role]:
            if row['season_id'] != '1st':
                raise ValueError('second season/test must remain untouched')
            image_id = row['coco_image_id']
            if image_id in roles:
                raise ValueError('duplicate or overlapping split images')
            roles[image_id] = role
            groups[role].add(row['leakage_group_id'])
            if image_by_id[image_id]['file_name'] != row['relative_path']:
                raise ValueError('split and COCO image path mismatch')
    if groups['train'] & groups['val']:
        raise ValueError('cultivation groups overlap between roles')
    for old in previous_rows:
        if int(old['coco_image_id']) in roles and roles[int(old['coco_image_id'])] != old['split_role']:
            raise ValueError('previous role changed')
    rng = random.Random(seed)
    selected = []
    for role, count in per_role.items():
        for period in ('VG', 'HI', 'HE'):
            buckets = []
            for row in split[role]:
                # Capture-period labels balance sampling only; never create observed stages.
                if set(row['stage_counts']) != {period}:
                    continue
                image_id = row['coco_image_id']
                image = image_by_id[image_id]
                candidates = []
                for ann in ann_by_image[image_id]:
                    if ('1st', image_id, ann['id']) in used or ann.get('iscrowd', 0):
                        continue
                    x, y, w, h = ann['bbox']
                    if min(w, h) < 80 or ann['area'] < 2000:
                        continue
                    if x <= 1 or y <= 1 or x + w >= image['width'] - 1 or y + h >= image['height'] - 1:
                        continue
                    candidates.append(ann)
                rng.shuffle(candidates)
                if candidates:
                    buckets.append((row, candidates))
            rng.shuffle(buckets)
            buckets.sort(key=lambda pair: pair[0]['image_id'] in old_images)
            picked = 0
            round_index = 0
            while picked < count:
                added = False
                for row, candidates in buckets:
                    if round_index >= len(candidates):
                        continue
                    ann = candidates[round_index]
                    selected.append((role, period, row, ann))
                    used.add(('1st', row['coco_image_id'], ann['id']))
                    picked += 1
                    added = True
                    if picked == count:
                        break
                if not added:
                    raise ValueError(f'insufficient eligible crops for {role}/{period}')
                round_index += 1
    rng.shuffle(selected)
    records = []
    for index, (role, period, row, ann) in enumerate(selected, id_start):
        key = f'review_{index:03d}'
        if key in old_ids:
            raise ValueError('review id collides with previous human work')
        records.append({'review_id': key, 'split_role': role, 'season_id': '1st',
                        'image_id': row['image_id'], 'coco_image_id': row['coco_image_id'],
                        'polygon_annotation_id': ann['id'], 'reference_period_label': period,
                        'observed_stage': '', 'review_status': 'pending', 'note': '',
                        'source_relative_path': row['relative_path'], 'source_sha256': row['sha256'],
                        'leakage_group_id': row['leakage_group_id']})
    return records


def prepare(config_path, previous_path, out_dir, train_per_period=20, val_per_period=5, id_start=31):
    from .training_data import decode_rle

    out = Path(out_dir)
    if out.exists():
        raise ValueError('output exists; preserve existing work')
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    first = next(d for d in cfg['datasets'] if d['season_id'] == '1st')
    split = json.loads(Path(cfg['split_file']).read_text(encoding='utf-8'))
    coco = json.loads(Path(first['coco']).read_text(encoding='utf-8'))
    previous = json.loads(Path(previous_path).read_text(encoding='utf-8'))
    records = select_candidates(split, coco, previous, {'train': train_per_period, 'val': val_per_period}, id_start=id_start)
    annotations = {r['id']: r for r in coco['annotations']}
    checked = set()
    for row in records:
        if row['image_id'] not in checked:
            if digest(inside(first['root'], row['source_relative_path'])) != row['source_sha256']:
                raise ValueError('source image differs from frozen split')
            checked.add(row['image_id'])
    (out / 'crops').mkdir(parents=True)
    (out / 'contexts').mkdir()
    for row in records:
        ann = annotations[row['polygon_annotation_id']]
        with Image.open(inside(first['root'], row['source_relative_path'])) as raw:
            image = raw.convert('RGB')
        width, height = image.size
        x, y, w, h = ann['bbox']
        pad = max(20, round(max(w, h) * .18))
        bounds = (max(0, int(x-pad)), max(0, int(y-pad)), min(width, int(x+w+pad)), min(height, int(y+h+pad)))
        crop = image.crop(bounds)
        crop.thumbnail((520, 520))
        mask = Image.fromarray(decode_rle(ann['segmentation'], width, height) * 255).crop(bounds).resize(crop.size, Image.Resampling.NEAREST)
        edge = ImageChops.difference(mask.filter(ImageFilter.MaxFilter(3)), mask.filter(ImageFilter.MinFilter(3)))
        pixels = np.array(crop)
        pixels[np.array(edge) > 0] = (210, 30, 160)
        Image.fromarray(pixels).save(out / 'crops' / f"{row['review_id']}.jpg", quality=94)
        image.thumbnail((1280, 960))
        draw = ImageDraw.Draw(image)
        sx, sy = image.width/width, image.height/height
        draw.rectangle((x*sx, y*sy, (x+w)*sx, (y+h)*sy), outline=(210, 30, 160), width=4)
        draw.text((x*sx, max(0, y*sy-16)), row['review_id'], fill=(210,30,160), stroke_fill='white', stroke_width=1)
        image.save(out / 'contexts' / f"{row['review_id']}.jpg", quality=90)
    with (out / 'source_mapping.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = {'items': len(records), 'source_images': len(checked),
              'role_counts': dict(Counter(r['split_role'] for r in records)),
              'sampling_period_counts': dict(Counter(f"{r['split_role']}:{r['reference_period_label']}" for r in records)),
              'source_split_sha256': digest(Path(cfg['split_file'])),
              'previous_review_sha256': digest(Path(previous_path)),
              'observed_stage_labels_created': 0, 'second_season_used': False, 'training_applied': False,
              'limits': ['Capture periods balance selection only; actual stage counts are unknown.',
                         'Different polygons may share images; crop counts are not independent image counts.',
                         'Near duplicates, view overlap, and original mask instance identity need further review.']}
    write_json(out / 'selection-report.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--previous', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--train-per-period', type=int, default=20)
    p.add_argument('--val-per-period', type=int, default=5)
    p.add_argument('--id-start', type=int, default=31)
    args = p.parse_args()
    try:
        print(json.dumps(prepare(args.config, args.previous, args.out_dir, args.train_per_period, args.val_per_period, args.id_start), ensure_ascii=False))
    except (ValueError, KeyError, OSError, StopIteration) as exc:
        p.exit(2, f'Review batch stopped: {exc}\n')


if __name__ == '__main__':
    main()

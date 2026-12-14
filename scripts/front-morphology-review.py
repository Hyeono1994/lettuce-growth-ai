"""Prepare and score a blind, visually screened front-tray stage comparison."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from lettuce_ai.data import digest, write_json
from lettuce_ai.dino_stage import DinoStagePredictor, encode_crops, probabilities
from lettuce_ai.inference import Analyzer
from lettuce_ai.stage import CLASSES, masked_crop
from lettuce_ai.stage_mask_audit import DETECTION_SCORE, MATCH_IOU, STAGE_SCORE, stage_outcome
from lettuce_ai.training_data import read_json
from lettuce_ai.tray_stage_review import (
    FRAME_SIZE, POLYGON, annotation_box, get_image, index_coco, positioned, predict_photo,
    save_review_views,
)

DATA = Path('data/processed/yolo-pilot-v001/2nd')
REPORTS = Path('reports')
FIELDS = {
    'center': ('open', 'forming', 'developed', 'unclear'),
    'spread': ('wide', 'moderate', 'inward', 'unclear'),
    'fullness': ('sparse', 'moderate', 'lush', 'unclear'),
    'stage': (*CLASSES, 'UNSURE'),
}
ARMS = ('existing', 'VG_HE_controls', 'VG_HE_plus_HI')


def prior_review_photos(adaptation):
    excluded = {row['sha'] for row in adaptation['additions']}
    for path in sorted(REPORTS.glob('stage-boundary-review-*/plan.json')):
        plan = read_json(path)
        if 'source_sha256' in plan:
            excluded.add(plan['source_sha256'])
        excluded.update(row['photo_sha256'] for row in plan.get('cases', [])
                        if 'photo_sha256' in row)
    excluded.update(row['photo_sha256'] for row in
                    read_json(REPORTS/'tray-stage-review-v001/plan.json')['sample'])
    for name, field in [('roi-late-audit-v001', 'source_photos'),
                        ('visible-tray-probe-v001', 'inputs')]:
        excluded.update(row['sha256'] for row in read_json(REPORTS/name/'plan.json')[field])
    return excluded


class StageComparison:
    def __init__(self, paths, weights, config, device):
        import torch

        self.base = DinoStagePredictor(paths['existing'], config['backbone_dir'], device,
                                       allow_research=True)
        self.heads = {'existing': self.base.head}
        for name in ARMS[1:]:
            path = paths[name]
            card = read_json(path.with_suffix('.model-card.json'))
            if (card['weights_sha256'] != weights[name] or
                    card['parent_head_sha256'] != weights['existing'] or
                    card['feature_mode'] != 'whole' or card['classes'] != list(CLASSES)):
                raise ValueError('saved head does not match the adaptation model card')
            self.heads[name] = torch.load(path, map_location='cpu', weights_only=True)

    def predict(self, image, masks, boxes):
        crops = [masked_crop(image, mask, box) for mask, box in zip(masks, boxes, strict=True)]
        if not crops:
            return []
        embeddings = encode_crops(self.base.model, crops, self.base.device)
        results = [{'models': {}} for _ in crops]
        for name, head in self.heads.items():
            for row, scores in zip(results, probabilities(embeddings, head), strict=True):
                best = int(scores.argmax())
                score = float(scores[best])
                row['models'][name] = {
                    'stage': CLASSES[best] if score >= STAGE_SCORE else None,
                    'stage_score': score,
                }
        return results


def prepare(shortlist, adaptation_dir, out):
    import torch

    config = read_json('config/local-stage-pretrained-v001.json')
    source = read_json(config['source_config'])
    adaptation = read_json(adaptation_dir/'plan.json')
    paths = {'existing': Path('runs/stage-mask-adaptation-v001/paired-mask.pth'),
             **{name: adaptation_dir/f'{name}.pth' for name in ARMS[1:]}}
    weights = {name: digest(path) for name, path in paths.items()}
    detector_hash = digest(Path(source['binary_weights']))
    coco_hash = digest(DATA/'coco.json')
    if (weights['existing'] != adaptation['stage_head_sha256'] or
            detector_hash != adaptation['detector_sha256'] or
            coco_hash != adaptation['source_coco_sha256']):
        raise ValueError('source, existing head, or detector changed after adaptation')
    manifest = {row['coco_image_id']: row for row in read_json(DATA/'manifest.json')['images']}
    images, grouped = index_coco(DATA/'coco.json')
    excluded = prior_review_photos(adaptation)
    selected = read_json(shortlist)['cases']
    if not selected or len({row['photo_sha256'] for row in selected}) != len(selected):
        raise ValueError('one visually screened individual per distinct photo required')
    cases = []
    for index, row in enumerate(selected, 1):
        photo = manifest[row['photo_id']]
        annotation, = [a for a in grouped[row['photo_id']] if a['id'] == row['annotation_id']]
        x1, y1, x2, y2 = box = annotation_box(annotation)
        if (photo['sha256'] != row['photo_sha256'] or photo['sha256'] in excluded or
                photo['camera_id'] != 'cam1' or annotation.get('iscrowd', 0) or
                not positioned(box) or min(x1, y1, FRAME_SIZE[0]-x2, FRAME_SIZE[1]-y2) < 24):
            raise ValueError('screened photo is reused or annotation is outside the visible tray')
        cases.append({'id': f'F{index:02d}', 'photo_id': row['photo_id'],
                      'photo_sha256': photo['sha256'], 'annotation_id': annotation['id']})
    plan = {
        'cases': cases, 'stage_heads_sha256': weights, 'detector_sha256': detector_hash,
        'source_coco_sha256': coco_hash, 'front_polygon': POLYGON,
        'shortlist_sha256': digest(shortlist), 'camera': 'cam1',
        'detection_score': DETECTION_SCORE, 'mask_match_iou': MATCH_IOU, 'stage_score': STAGE_SCORE,
        'scope': 'Second-season development comparison on new photos; physical identities unknown',
        'selection': 'One individual per photo, visually screened for clear center and outer leaves',
    }
    batch = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    order = sorted((row['id'] for row in cases),
                   key=lambda key: hashlib.sha256(f'{batch}:{key}'.encode()).hexdigest())
    out.mkdir(parents=True, exist_ok=False)
    site = out/'site'
    site.mkdir()
    write_json(out/'plan.json', {'batch': batch, 'display_order': order, **plan})
    torch.set_num_threads(4)
    device = config.get('device', 'cuda')
    analyzer = Analyzer(source['binary_weights'], device, allow_research=True)
    comparison = StageComparison(paths, weights, config, device)
    frozen = []
    for row in cases:
        pid = row['photo_id']
        frame = get_image(source['source_root'], images[pid], row['photo_sha256'])
        pool = [a for a in grouped[pid] if positioned(annotation_box(a)) and not a.get('iscrowd', 0)]
        annotation = next(a for a in pool if a['id'] == row['annotation_id'])
        match = predict_photo(frame, pool, analyzer, comparison).get(annotation['id'])
        frozen.append({'id': row['id'], 'prediction': match})
        save_review_views(site, row['id'], frame, annotation)
        print(f'Frozen {len(frozen)}/{len(cases)}', flush=True)
    write_json(out/'frozen-predictions.json', {'batch': batch, 'plan_sha256': digest(out/'plan.json'),
                                             'cases': frozen})
    template = Path('src/lettuce_ai/static/boundary_cue_review.html').read_text(encoding='utf-8')
    payload = json.dumps({'batch': batch, 'ids': order})
    (site/'index.html').write_text(template.replace('{{PAYLOAD}}', payload), encoding='utf-8')
    print(f'Review batch {batch}', flush=True)


def score(run, csv_path):
    output = run/'human-stage-score.json'
    archive = run/'reviewed-human.csv'
    if output.exists() or archive.exists():
        raise ValueError('preserve existing human review')
    plan_path = run/'plan.json'
    plan = read_json(plan_path)
    predictions = read_json(run/'frozen-predictions.json')
    if predictions['batch'] != plan['batch'] or predictions['plan_sha256'] != digest(plan_path):
        raise ValueError('fixed prediction plan differs')
    choices = {}
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['batch', 'id', *FIELDS]:
            raise ValueError('export the CSV from the current morphology review')
        for row in reader:
            if (row['batch'] != plan['batch'] or row['id'] in choices or None in row or
                    any(row[field] not in allowed for field, allowed in FIELDS.items())):
                raise ValueError('wrong batch, repeated ID, or incomplete review')
            choices[row['id']] = {field: row[field] for field in FIELDS}
    ordered = [row['id'] for row in plan['cases']]
    if set(ordered) != choices.keys() or [row['id'] for row in predictions['cases']] != ordered:
        raise ValueError('every planned review case and its prediction are required')

    cases = []
    for row in predictions['cases']:
        human = choices[row['id']]
        truth = human['stage']
        match = row['prediction']
        models = {}
        for name in ARMS:
            pred = match['models'][name] if match is not None else None
            outcome = stage_outcome(truth, pred) if truth in CLASSES else 'not_scoreable'
            models[name] = {'stage': pred['stage'] if pred else None, 'outcome': outcome}
        cases.append({**row, 'human': human, 'models': models})
    summary = {}
    for name in ARMS:
        confusion = {stage: dict(Counter(row['models'][name]['stage'] for row in cases
                                        if row['human']['stage'] == stage and row['models'][name]['stage']))
                     for stage in CLASSES}
        summary[name] = {
            'overall': dict(Counter(row['models'][name]['outcome'] for row in cases)),
            'by_stage': {stage: dict(Counter(row['models'][name]['outcome'] for row in cases
                                            if row['human']['stage'] == stage)) for stage in CLASSES},
            'predicted_by_human_stage': confusion,
        }
    with archive.open('xb') as stream:
        stream.write(csv_path.read_bytes())
    write_json(output, {'batch': plan['batch'], 'summary': summary, 'cases': cases,
                        'review_csv_sha256': digest(archive), 'used_for_training': False})
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    make = commands.add_parser('prepare')
    make.add_argument('--shortlist', type=Path, required=True)
    make.add_argument('--adaptation', type=Path, required=True)
    make.add_argument('--out', type=Path, required=True)
    compare = commands.add_parser('score')
    compare.add_argument('--run', type=Path, required=True)
    compare.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.shortlist, args.adaptation, args.out)
    else:
        score(args.run, args.csv)


if __name__ == '__main__':
    main()

"""Post-fit brightness sensitivity on preselected photos; not independent performance."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from lettuce_ai.age_model import geometry, make_encoder
from lettuce_ai.data import digest, inside, write_json
from lettuce_ai.photo_consensus import csv_file, read
from lettuce_ai.photo_finetune import VARIANTS, context, crop_pair, make_tail
from lettuce_ai.stage import tensor_image
from lettuce_ai.training_data import decode_rle


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--cases', required=True)
    args = parser.parse_args()
    ctx = context(args.config)
    cfg, _, _, state, card, photos, specs, annotations, _ = ctx
    run = Path(cfg['run_dir'])
    if not (run/'metrics.json').exists():
        raise ValueError('complete fixed main comparison first')
    cases = read(args.cases)['records']
    if len({r['image_id'] for r in cases}) != len(cases):
        raise ValueError('one source case per selected photo required')
    index = {r['image_id']: r for r in photos['dev']}
    selected = [index[r['image_id']] for r in cases]
    for case, row in zip(cases, selected):
        if case['image_sha256'] != row['sha256'] or case['annotation_id'] not in row['annotation_ids']:
            raise ValueError('preselected case differs from original four-crop group')
    out = run/'illumination-probe-v001'
    out.mkdir(exist_ok=False)
    weights = {'frozen_parent': Path(read(cfg['base_group_config'])['group_run_dir'])/'final.pth',
               **{name: run/name/'final.pth' for name in VARIANTS}}
    hashes = {name: digest(path) for name, path in weights.items()}
    write_json(out/'plan.json', {'scope': 'post_fit_selected_photo_brightness_sensitivity_not_population_accuracy',
               'selected_cases_sha256': digest(Path(args.cases)), 'photo_count': len(selected), 'bag_size': 4,
               'brightness_factors': [.75, 1., 1.25], 'weights_sha256': hashes,
               'selection': 'reuse prior error/geometry/control cases; no new selection by these models',
               'batch': 'four crops from one photo for every factor and model',
               'implementation_sha256': digest(Path(__file__)), 'model_updates': False})
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = cfg['device']
    encoder = make_encoder()
    encoder.load_state_dict(state['encoder'], strict=True)
    trunk = torch.nn.Sequential(*list(encoder.children())[:-3]).to(device).eval()
    del encoder
    models = {}
    reference = {}
    for name, path in weights.items():
        if hashes[name] != read(path.with_suffix('.model-card.json'))['weights_sha256']:
            raise ValueError('model checksum invalid')
        loaded = torch.load(path, map_location='cpu', weights_only=True)
        if any(not torch.equal(value, loaded['encoder'][key]) for key, value in state['encoder'].items() if not key.startswith('layer4.')):
            raise ValueError('models no longer share the frozen trunk')
        models[name] = make_tail(loaded, False).to(device).eval()
        with (run/(name+'-photo-scores.csv')).open(encoding='utf-8-sig', newline='') as file:
            reference[name] = {r['image_id']: float(r['prediction_DAT']) for r in csv.DictReader(file)}
    ann_index = {a['id']: a for values in annotations['dev'].values() for a in values}
    rows, spans = [], []
    for n, row in enumerate(selected):
        path = inside(specs['2nd']['root'], row['relative_path'])
        if digest(path) != row['sha256']:
            raise ValueError('source photo changed')
        with Image.open(path) as file:
            image = file.convert('RGB')
        masks, boxes, geoms = [], [], []
        for aid in row['annotation_ids']:
            ann = ann_index[aid]
            if ann['image_id'] != row['coco_image_id']:
                raise ValueError('annotation identity mismatch')
            x, y, w, h = ann['bbox']; box = [x, y, x+w, y+h]
            mask = decode_rle(ann['segmentation'], image.width, image.height).astype(bool)
            masks.append(mask); boxes.append(box); geoms.append(geometry(mask, box, image.size))
        values = {name: [] for name in models}
        for factor in (.75, 1., 1.25):
            changed = ImageEnhance.Brightness(image).enhance(factor)
            inputs = torch.stack([tensor_image(crop_pair(changed, mask, box)[0]) for mask, box in zip(masks, boxes)]).to(device)
            with torch.inference_mode():
                maps = trunk(inputs).unsqueeze(0)
                geometry_tensor = torch.tensor([geoms], dtype=torch.float64, device=device)
                for name, model in models.items():
                    prediction = float(model(maps, geometry_tensor).item())
                    if not np.isfinite(prediction):
                        raise ValueError('nonfinite diagnostic prediction')
                    values[name].append(prediction)
                    rows.append({'image_id': row['image_id'], 'method': name, 'brightness_factor': factor, 'prediction_DAT': prediction})
        for name, predictions in values.items():
            spans.append({'image_id': row['image_id'], 'method': name,
                          'prediction_span_days': max(predictions)-min(predictions),
                          'original_vs_main_batch_abs_difference_days': abs(predictions[1]-reference[name][row['image_id']])})
        if (n+1) % 12 == 0:
            print(json.dumps({'probe_photos_done': n+1, 'photos_total': len(selected)}), flush=True)
    if any(digest(path) != hashes[name] for name, path in weights.items()):
        raise ValueError('weights changed during probe')
    csv_file(out/'predictions.csv', rows)
    csv_file(out/'photo-spans.csv', spans)
    summary = {name: {'photo_count': len(selected),
                     'median_span_days': float(np.median([r['prediction_span_days'] for r in spans if r['method'] == name])),
                     'max_span_days': max(r['prediction_span_days'] for r in spans if r['method'] == name),
                     'max_original_vs_main_batch_difference_days': max(r['original_vs_main_batch_abs_difference_days'] for r in spans if r['method'] == name)}
               for name in models}
    write_json(out/'summary.json', {'scope': 'selected_diagnostic_only_not_accuracy_or_prediction_interval', 'methods': summary})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

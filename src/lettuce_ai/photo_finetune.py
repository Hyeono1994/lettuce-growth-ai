"""Fixed-protocol photo DAT experiments: layer4 tuning and illumination augmentation."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from .age_ablation import checked_training
from .age_model import geometry, load_season_only, make_encoder
from .age_test import preflight, read
from .data import digest, inside, write_json
from .photo_age import card_valid, score_photos
from .photo_consensus import csv_file, summarize
from .stage import MEAN, tensor_image
from .training_data import decode_rle

VARIANTS = ('head_only', 'layer4', 'layer4_illumination')
NEUTRAL = np.array([round(v*255) for v in MEAN], dtype=np.uint8)


def local_rng(seed, identity, view):
    key = f'{seed}|{identity}|{view}'.encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))


def crop_pair(image, mask, box):
    """Same pixels as stage.masked_crop, avoiding a full-frame RGB copy per crop."""
    image = image.convert('RGB')
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (image.height, image.width) or not mask.any():
        raise ValueError('nonempty full-image mask required')
    x1, y1, x2, y2 = map(float, box)
    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
        raise ValueError('valid xyxy box required')
    pad = max(20, round(max(x2-x1, y2-y1)*.18))
    bounds = (max(0, int(x1-pad)), max(0, int(y1-pad)), min(image.width, int(x2+pad)), min(image.height, int(y2+pad)))
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError('crop outside image')
    foreground = mask[bounds[1]:bounds[3], bounds[0]:bounds[2]].copy()
    pixels = np.array(image.crop(bounds))
    pixels[~foreground] = NEUTRAL
    return Image.fromarray(pixels), foreground


def illuminate(crop, foreground, seed, image_id, annotation_id, view):
    if view == 0:
        return crop.copy()
    if view not in (1, 2):
        raise ValueError('only original/global/global+local fixed views allowed')
    rng = local_rng(seed, image_id, view)
    changed = ImageEnhance.Brightness(crop).enhance(float(rng.uniform(.75, 1.25)))
    changed = ImageEnhance.Contrast(changed).enhance(float(rng.uniform(.85, 1.15)))
    pixels = np.array(changed, dtype=float)
    if view == 2:
        rng = local_rng(seed, f'{image_id}|{annotation_id}', view)
        h, w = foreground.shape
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = rng.uniform(.25, .75, 2)
        rx, ry = rng.uniform(.35, .7, 2)
        radius = ((xx/max(1, w-1)-cx)/rx)**2+((yy/max(1, h-1)-cy)/ry)**2
        opacity = np.clip(1-radius, 0, 1)*float(rng.uniform(.25, .5))
        pixels *= (1-opacity[..., None])
    pixels = np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)
    pixels[~foreground] = NEUTRAL
    return Image.fromarray(pixels)


def chosen_views(seed, epoch, image_ids, augmented):
    if not augmented:
        return np.zeros(len(image_ids), dtype=int)
    return np.array([(epoch+int(local_rng(seed, key, 99).integers(0, 3))) % 3 for key in image_ids])


def date_weights(photos):
    dates = Counter(r['capture_date'] for r in photos)
    if not photos:
        raise ValueError('nonempty photos required')
    return np.array([len(photos)/(len(dates)*dates[r['capture_date']]) for r in photos])


def make_tail(state, train_layer4):
    import torch

    class GroupTail(torch.nn.Module):
        def __init__(self):
            super().__init__()
            encoder = make_encoder()
            encoder.load_state_dict(state['encoder'], strict=True)
            self.layer4 = encoder.layer4
            for param in self.layer4.parameters():
                param.requires_grad = train_layer4
            self.register_buffer('projection', state['projection'].clone().double())
            self.register_buffer('feature_mean', state['mean'].clone().double())
            self.register_buffer('feature_scale', state['scale'].clone().double())
            self.head = torch.nn.Linear(132, 1, dtype=torch.float64)
            with torch.no_grad():
                self.head.weight.copy_(state['coef'].reshape(1, 132))
                self.head.bias.copy_(state['target_mean'].reshape(1))

        def pooled(self, maps, geoms):
            batch = maps.shape[0]
            encoded = self.layer4(maps.reshape(-1, 1024, 14, 14)).mean(dim=(-2, -1))
            rgb = encoded.double() @ self.projection
            values = torch.cat([rgb, geoms.reshape(-1, 4).double()], dim=1)
            return values.reshape(batch, 4, 132).mean(dim=1)

        def from_features(self, features):
            return self.head((features-self.feature_mean)/self.feature_scale).flatten()

        def forward(self, maps, geoms):
            return self.from_features(self.pooled(maps, geoms))

    return GroupTail()


def weighted_objective(predicted, target, weights, head_weight, photo_count):
    return ((predicted-target).square()*weights).mean()+(10./photo_count)*head_weight.square().sum()


def context(config_path):
    import torch
    cfg = read(config_path)
    if (cfg['epochs'] != 12 or cfg['batch_photos'] != 8 or cfg['seed'] != 44
        or cfg['head_lr'] != .0001 or cfg['layer4_lr'] != .000001):
        raise ValueError('use a separately versioned implementation for a different fixed recipe')
    base = read(cfg['base_group_config'])
    source_cfg = read(base['source_test_config'])
    _, _, development, _, dev_annotations, fingerprint = preflight(source_cfg)
    if fingerprint != read(Path(source_cfg['evaluation_dir'])/'fingerprint.json'):
        raise ValueError('historical numerical sources changed')
    source_training = read(source_cfg['training_config'])
    _, parts, sources = load_season_only(source_training)
    original_train = read(Path(source_cfg['run_dir'])/'metrics.json')['train']['predictions']
    with np.load(Path(source_cfg['run_dir'])/'training-features.npz', allow_pickle=False) as cache:
        checked_training(cache, original_train, parts['train'], sources['1st']['annotations'])
    train_ids = defaultdict(list)
    for row in original_train:
        train_ids[row['image_id']].append(row['annotation_id'])
    original_dev = [json.loads(line) for line in (Path(source_cfg['evaluation_dir'])/'photos.jsonl').read_text(encoding='utf-8').splitlines()]
    parent = Path(base['group_run_dir'])/'final.pth'
    card = read(parent.with_suffix('.model-card.json'))
    if not card_valid(card) or digest(parent) != card['weights_sha256']:
        raise ValueError('verified parent photo mean model required')
    state = torch.load(parent, map_location='cpu', weights_only=True)
    dataset = read(source_cfg['dataset_config'])
    specs = {r['season_id']: r for r in dataset['datasets']}
    train = [{**row, 'truth': row['target'], 'annotation_ids': train_ids[row['image_id']]} for row in parts['train']]
    dev = []
    if len(original_dev) != len(development):
        raise ValueError('complete original development list required')
    for row, original in zip(development, original_dev):
        if row['image_id'] != original['image_id'] or row['truth'] != original['truth'] or row['sha256'] != original['source_sha256']:
            raise ValueError('original development order/source/target changed')
        dev.append({**row, 'annotation_ids': [r['annotation_id'] for r in original['crops']]})
    if any(len(r['annotation_ids']) != 4 for r in train+dev):
        raise ValueError('exactly the original four crops required')
    protected = {'parent_group_weights': parent, 'source_age_weights': Path(source_cfg['run_dir'])/'final.pth',
                 'binary_weights': Path(source_cfg['binary_weights']),
                 'stage_human': Path(base['stage_human']), 'quality_human': Path(base['quality_human']),
                 'age_truth': Path(source_cfg['age_labels']), 'age_config': Path(source_cfg['age_config']),
                 'historical_metrics': Path(source_cfg['evaluation_dir'])/'metrics.json',
                 'historical_predictions': Path(source_cfg['evaluation_dir'])/'photos.jsonl',
                 'historical_consumption': Path(source_cfg['evaluation_dir'])/'test-consumption.json',
                 'training_features': Path(source_cfg['run_dir'])/'training-features.npz'}
    reference = read(base['reference_preservation'])['after']
    for key in ('historical_metrics', 'historical_predictions', 'historical_consumption', 'age_truth'):
        if digest(protected[key]) != reference[key]:
            raise ValueError('historical archive differs from preservation record')
    if digest(protected['source_age_weights']) != reference['source_weights']:
        raise ValueError('source age weights changed')
    return cfg, base, source_cfg, state, card, {'train': train, 'dev': dev}, specs, {
        'train': sources['1st']['annotations'], 'dev': dev_annotations}, protected


def setup(config_path, resume):
    import torch
    ctx = context(config_path)
    cfg, base, source_cfg, state, card, photos, specs, annotations, protected = ctx
    torch.set_num_threads(4)
    torch.manual_seed(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if cfg['device'] != 'cuda' or not torch.cuda.is_available():
        raise ValueError('this fixed experiment requires local CUDA')
    plan = {'scope': 'post_test_development_not_new_independent_test', 'variants': list(VARIANTS),
            'source_group_model': card['model_version'], 'config_sha256': digest(Path(config_path)),
            'protected_inputs': {k: digest(v) for k, v in protected.items()},
            'source_manifests': {key: digest(Path(s['manifest'])) for key, s in specs.items()},
            'source_COCO': {key: digest(Path(s['coco'])) for key, s in specs.items()},
            'sample_counts': {key: len(v) for key, v in photos.items()},
            'sample_identity_sha256': hashlib.sha256(json.dumps(photos, sort_keys=True).encode()).hexdigest(),
            'training': {'season': '1st', 'epochs': 12, 'batch_photos': 8, 'seed': 44,
                         'head_lr': cfg['head_lr'], 'layer4_lr': cfg['layer4_lr'], 'gradient_clip_norm': 5.,
                         'loss': 'date-weighted photo DAT squared loss + 10/N * standardized head coefficient squared norm',
                         'optimizer': 'Adam, weight_decay=0', 'checkpoint': 'fixed final epoch; no development-based selection',
                         'batch_norm_running_stats': 'frozen in every block', 'normalizer': 'fixed parent training-only photo-feature mean/scale'},
            'augmentation': {'views_per_training_photo': 3, 'views': ['original', 'global brightness+contrast', 'global+soft elliptical local shadow'],
                             'brightness': [.75, 1.25], 'contrast': [.85, 1.15], 'shadow_center_reduction': [.25, .5],
                             'schedule': 'each photo cycles all three fixed views over every three epochs',
                             'background': 'neutral restored after augmentation', 'geometry_and_targets': 'unchanged'},
            'comparison': 'same fresh frozen trunk maps, four original ordered crops, no exclusions or clipping',
            'trainable': 'head only control / layer4 and head / same layer4 and head plus illumination views',
            'cache_dtype': 'float32 frozen layer3 maps; no half precision compression',
            'new_external_weights': False, 'app_updated': False, 'stage_labels_updated': False,
            'implementation_sha256': digest(Path(__file__)), 'torch_version': str(torch.__version__),
            'numpy_version': np.__version__, 'cudnn_benchmark': False, 'cudnn_deterministic': True,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32}
    out = Path(cfg['run_dir'])
    if out.exists():
        if not resume or read(out/'plan.json') != plan or (out/'metrics.json').exists():
            raise ValueError('preserve run; resume only unfinished identical experiment')
    else:
        if resume:
            raise ValueError('no run to resume')
        out.mkdir(parents=True)
        write_json(out/'plan.json', plan)
    return ctx


def prepare_cache(ctx, role):
    import torch
    cfg, _, _, state, _, photos, specs, annotations, _ = ctx
    out = Path(cfg['run_dir'])
    directory = out/'cache'
    directory.mkdir(exist_ok=True)
    n, views = len(photos[role]), 3 if role == 'train' else 1
    map_path, geom_path = directory/(role+'-trunk.npy'), directory/(role+'-geometry.npy')
    progress_path = directory/(role+'-progress.json')
    shape = (n, views, 4, 1024, 14, 14)
    if progress_path.exists():
        progress = read(progress_path)
        if progress['complete']:
            if digest(map_path) != progress['maps_sha256'] or digest(geom_path) != progress['geometry_sha256']:
                raise ValueError('completed feature cache changed')
            return
        maps = np.load(map_path, mmap_mode='r+', allow_pickle=False)
        geoms = np.load(geom_path, mmap_mode='r+', allow_pickle=False)
        done = progress['photos_done']
    else:
        maps = np.lib.format.open_memmap(map_path, mode='w+', dtype=np.float32, shape=shape)
        geoms = np.lib.format.open_memmap(geom_path, mode='w+', dtype=np.float64, shape=(n, 4, 4))
        done = 0
        write_json(progress_path, {'photos_done': 0, 'complete': False})
    if maps.shape != shape or geoms.shape != (n, 4, 4) or maps.dtype != np.float32:
        raise ValueError('cache shape/dtype changed')
    encoder = make_encoder()
    encoder.load_state_dict(state['encoder'], strict=True)
    trunk = torch.nn.Sequential(*list(encoder.children())[:-3]).to(cfg['device']).eval()
    del encoder
    season = '1st' if role == 'train' else '2nd'
    ann_index = {a['id']: a for values in annotations[role].values() for a in values}
    from .stage import masked_crop
    for i in range(done, n):
        row = photos[role][i]
        path = inside(specs[season]['root'], row['relative_path'])
        if digest(path) != row['sha256']:
            raise ValueError('source image changed')
        with Image.open(path) as file:
            image = file.convert('RGB')
        crops, masks, geometric = [], [], []
        for aid in row['annotation_ids']:
            ann = ann_index[aid]
            if ann['image_id'] != row['coco_image_id']:
                raise ValueError('annotation/photo mismatch')
            x, y, w, h = ann['bbox']
            box = [x, y, x+w, y+h]
            mask = decode_rle(ann['segmentation'], image.width, image.height).astype(bool)
            if int(mask.sum()) != ann['area']:
                raise ValueError('annotation mask area changed')
            crop, foreground = crop_pair(image, mask, box)
            if i < 2 and not np.array_equal(np.array(crop), np.array(masked_crop(image, mask, box))):
                raise ValueError('fast crop pixels differ from original pipeline')
            crops.append(crop)
            masks.append(foreground)
            geometric.append(geometry(mask, box, image.size))
        geoms[i] = geometric
        for view in range(views):
            batch = torch.stack([tensor_image(illuminate(c, m, cfg['seed'], row['image_id'], aid, view))
                                 for c, m, aid in zip(crops, masks, row['annotation_ids'])])
            with torch.inference_mode():
                encoded = trunk(batch.to(cfg['device'])).cpu().numpy()
            if encoded.shape != (4, 1024, 14, 14) or not np.isfinite(encoded).all():
                raise ValueError('nonfinite or unexpected frozen maps')
            maps[i, view] = encoded
        if (i+1) % 25 == 0 or i+1 == n:
            maps.flush(); geoms.flush()
            progress = {'photos_done': i+1, 'photos_total': n, 'complete': False, 'role': role}
            write_json(progress_path, progress)
            print(json.dumps({'phase': 'cache', **progress}), flush=True)
    maps.flush(); geoms.flush()
    write_json(progress_path, {'photos_done': n, 'photos_total': n, 'complete': True,
                              'maps_sha256': digest(map_path), 'geometry_sha256': digest(geom_path)})
    del maps, geoms, trunk
    torch.cuda.empty_cache()


def batch_maps(maps, geoms, ids, views, device):
    import torch
    return (torch.from_numpy(np.array(maps[ids, views], copy=True)).to(device),
            torch.from_numpy(np.array(geoms[ids], copy=True)).to(device))


def train_all(ctx):
    import torch
    cfg, _, _, state, card, photos, _, _, _ = ctx
    out, device = Path(cfg['run_dir']), cfg['device']
    maps = np.load(out/'cache/train-trunk.npy', mmap_mode='r', allow_pickle=False)
    geoms = np.load(out/'cache/train-geometry.npy', mmap_mode='r', allow_pickle=False)
    count, batch = len(photos['train']), cfg['batch_photos']
    source = make_tail(state, False).to(device).eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, count, batch):
            ids = np.arange(start, min(start+batch, count))
            a, b = batch_maps(maps, geoms, ids, np.zeros(len(ids), dtype=int), device)
            chunks.append(source.pooled(a, b).cpu())
    frozen = torch.cat(chunks).clone().to(device)
    target = torch.tensor([r['truth'] for r in photos['train']], dtype=torch.float64, device=device)
    weight = torch.tensor(date_weights(photos['train']), dtype=torch.float64, device=device)
    del source
    for variant in VARIANTS:
        directory = out/variant
        directory.mkdir(exist_ok=True)
        if (directory/'final.pth').exists():
            if digest(directory/'final.pth') != read(directory/'final.model-card.json')['weights_sha256']:
                raise ValueError('completed candidate changed')
            continue
        model = make_tail(state, variant != 'head_only').to(device).eval()
        groups = [{'params': model.head.parameters(), 'lr': cfg['head_lr']}]
        if variant != 'head_only':
            groups.append({'params': model.layer4.parameters(), 'lr': cfg['layer4_lr']})
        optimizer = torch.optim.Adam(groups, weight_decay=0.)
        checkpoint = directory/'checkpoint-last.pth'
        history, epoch_start = [], 0
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(saved['model'], strict=True)
            optimizer.load_state_dict(saved['optimizer'])
            history, epoch_start = saved['history'], saved['epoch']
        for epoch in range(epoch_start, cfg['epochs']):
            model.eval()  # Gradients remain enabled; BatchNorm running statistics stay frozen.
            order = np.random.default_rng(cfg['seed']+epoch).permutation(count)
            squared_error = 0.
            for start in range(0, count, batch):
                ids = order[start:start+batch]
                optimizer.zero_grad(set_to_none=True)
                if variant == 'head_only':
                    value = model.from_features(frozen[ids])
                else:
                    views = chosen_views(cfg['seed'], epoch, [photos['train'][i]['image_id'] for i in ids], variant == 'layer4_illumination')
                    a, b = batch_maps(maps, geoms, ids, views, device)
                    value = model(a, b)
                loss = weighted_objective(value, target[ids], weight[ids], model.head.weight, count)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.)
                optimizer.step()
                squared_error += float(((value.detach()-target[ids]).square()*weight[ids]).sum())
            item = {'variant': variant, 'epoch': epoch+1, 'train_weighted_MSE_during_updates': squared_error/count}
            history.append(item)
            write_json(directory/'history.json', history)
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'history': history, 'epoch': epoch+1}, checkpoint)
            print(json.dumps({'phase': 'train', **item}), flush=True)
        updated = {k: v.clone() for k, v in state['encoder'].items()}
        for k, v in model.layer4.cpu().state_dict().items():
            updated['layer4.'+k] = v.clone()
        frozen_unchanged = all(torch.equal(updated[k], value) for k, value in state['encoder'].items() if not k.startswith('layer4.'))
        bn_unchanged = all(torch.equal(updated[k], value) for k, value in state['encoder'].items()
                           if any(part in k for part in ('running_mean', 'running_var', 'num_batches_tracked')))
        delta = float(sum((updated[k].double()-value.double()).square().sum() for k, value in state['encoder'].items() if k.startswith('layer4.')))
        if not frozen_unchanged or not bn_unchanged or (variant == 'head_only' and delta != 0):
            raise ValueError('frozen trunk or BatchNorm statistics changed')
        path = directory/'final.pth'
        torch.save({'encoder': updated, 'projection': state['projection'], 'mean': state['mean'], 'scale': state['scale'],
                    'coef': model.head.weight.detach().cpu().flatten(), 'target_mean': model.head.bias.detach().cpu().reshape(())}, path)
        write_json(path.with_suffix('.model-card.json'), {**card, 'model_version': out.name+'-'+variant,
                   'weights_sha256': digest(path), 'parent_weights_sha256': card['weights_sha256'],
                   'training_strategy': 'photo DAT squared loss with standardized-head ridge penalty',
                   'encoder_updated': variant != 'head_only', 'encoder_trainable_blocks': [] if variant == 'head_only' else ['layer4'],
                   'batch_norm_running_stats_updated': False, 'illumination_augmentation': variant == 'layer4_illumination',
                   'epochs': cfg['epochs'], 'independent_test_evaluated': False, 'delivery_license_reviewed': False})
        write_json(directory/'freeze-check.json', {'trunk_unchanged': frozen_unchanged, 'BN_running_stats_unchanged': bn_unchanged,
                                                  'layer4_parameter_squared_change': delta})
        del model, optimizer, updated
        torch.cuda.empty_cache()
    del maps, geoms, frozen


def evaluate(ctx):
    import torch
    cfg, _, _, state, _, photos, _, _, protected = ctx
    out, device = Path(cfg['run_dir']), cfg['device']
    maps = np.load(out/'cache/dev-trunk.npy', mmap_mode='r', allow_pickle=False)
    geoms = np.load(out/'cache/dev-geometry.npy', mmap_mode='r', allow_pickle=False)
    models = {'frozen_parent': make_tail(state, False).to(device).eval()}
    for variant in VARIANTS:
        path = out/variant/'final.pth'
        if digest(path) != read(path.with_suffix('.model-card.json'))['weights_sha256']:
            raise ValueError('candidate weights changed')
        trained = torch.load(path, map_location='cpu', weights_only=True)
        models[variant] = make_tail(trained, False).to(device).eval()
    predictions = {name: [] for name in models}
    count, batch = len(photos['dev']), cfg['batch_photos']
    with torch.inference_mode():
        for start in range(0, count, batch):
            ids = np.arange(start, min(start+batch, count))
            a, b = batch_maps(maps, geoms, ids, np.zeros(len(ids), dtype=int), device)
            for name, model in models.items():
                values = model(a, b).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError('nonfinite development output; no silent removal')
                predictions[name].extend(values.tolist())
            if (start//batch+1) % 25 == 0 or start+batch >= count:
                print(json.dumps({'phase': 'compare', 'photos_done': min(start+batch, count), 'photos_total': count}), flush=True)
    result = {'scope': 'post_test_development_not_new_independent_test', 'metrics': {}, 'range_metrics': [],
              'training_season': '1st', 'comparison_season': '2nd_already_consumed', 'photo_count': count,
              'checkpoint_selection': 'all candidates fixed final epoch before comparing second-season pixels',
              'app_updated': False, 'group_size': 4}
    daily = []
    metadata = [{k: row[k] for k in ('image_id', 'capture_date', 'camera_id', 'truth')} for row in photos['dev']]
    for name, values in predictions.items():
        rows = score_photos(metadata, values)
        result['metrics'][name] = {**summarize(rows), 'raw_prediction_min': min(values), 'raw_prediction_max': max(values),
                                   'raw_predictions_below_DAT1': sum(v < 1 for v in values)}
        for label, low, high in [('DAT11_14', 11, 14), ('DAT15_42', 15, 42), ('DAT43_46', 43, 46)]:
            result['range_metrics'].append({'method': name, 'range': label, **summarize([r for r in rows if low <= r['truth'] <= high])})
        for day in sorted({r['capture_date'] for r in rows}):
            daily.append({'method': name, 'capture_date': day, **summarize([r for r in rows if r['capture_date'] == day])})
        csv_file(out/(name+'-photo-scores.csv'), rows)
    csv_file(out/'daily-errors.csv', daily)
    before = read(out/'plan.json')['protected_inputs']
    after = {k: digest(path) for k, path in protected.items()}
    if before != after:
        raise ValueError('protected models, targets, reviews or historical results changed')
    write_json(out/'preservation-check.json', {'unchanged': True, 'before': before, 'after': after})
    for role in ('train', 'dev'):
        cache_check = read(out/'cache'/(role+'-progress.json'))
        if (digest(out/'cache'/(role+'-trunk.npy')) != cache_check['maps_sha256']
            or digest(out/'cache'/(role+'-geometry.npy')) != cache_check['geometry_sha256']):
            raise ValueError('feature cache changed during experiment')
    write_json(out/'metrics.json', result)
    print(json.dumps(result['metrics'], ensure_ascii=False), flush=True)
    del models, maps, geoms
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    ctx = setup(args.config, args.resume)
    prepare_cache(ctx, 'train')
    train_all(ctx)
    prepare_cache(ctx, 'dev')
    evaluate(ctx)


if __name__ == '__main__':
    main()

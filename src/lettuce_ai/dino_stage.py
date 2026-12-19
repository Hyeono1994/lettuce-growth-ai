"""Offline, research-only standard DINOv2 crop stage feature adapter."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .data import digest, inside
from .stage import CLASSES, MEAN, masked_crop, tensor_image

REVISION = '2302b6bf46953431b969155307b9bed152754069'
MODES = {'whole': 384, 'whole_center': 768}


def verify_artifact(directory):
    directory = Path(directory).resolve()
    artifact = json.loads((directory/'artifact.json').read_text(encoding='utf-8'))
    if (artifact.get('revision') != REVISION or artifact.get('model') != 'dinov2_vits14'
            or artifact.get('stated_license') != 'Apache-2.0'):
        raise ValueError('only reviewed standard DINOv2-S/14 revision allowed')
    repo = inside(directory, artifact['repository_relative_path'])
    files = artifact['code_and_notice_sha256']
    actual = {p.relative_to(repo).as_posix() for p in repo.rglob('*') if p.is_file()
              and (p.suffix == '.py' or p.name in ('LICENSE', 'NOTICE', 'MODEL_CARD.md', 'README.md'))}
    if set(files) != actual or not {'LICENSE', 'MODEL_CARD.md'}.issubset(files):
        raise ValueError('vendor source inventory changed')
    for relative, expected in files.items():
        if digest(inside(repo, relative)) != expected:
            raise ValueError('vendor source checksum changed')
    weights = inside(directory, artifact['weights_relative_path'])
    if digest(weights) != artifact['weights_sha256']:
        raise ValueError('backbone weights checksum changed')
    return artifact, repo, weights


def load_backbone(directory, device):
    import torch
    artifact, repo, weights = verify_artifact(directory)
    # Import a reviewed local file, never torch.hub / pretrained=True / a remote URL.
    existing = sys.modules.get('dinov2')
    if existing and not Path(existing.__file__).resolve().is_relative_to(repo):
        raise ValueError('different dinov2 source already imported')
    sys.path.insert(0, str(repo))
    try:
        factory = importlib.import_module('dinov2.hub.backbones').dinov2_vits14
        model = factory(pretrained=False)
    finally:
        sys.path.remove(str(repo))
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    model.requires_grad_(False).to(device).eval()
    return model, artifact


def center_crop(image, mask, box):
    """Fixed bbox-center square, half the longest side; not a head annotation."""
    image = image.convert('RGB')
    mask = np.asarray(mask, dtype=bool)
    values = np.asarray(box, dtype=float)
    if (mask.shape != (image.height, image.width) or not mask.any() or values.shape != (4,)
            or not np.isfinite(values).all()):
        raise ValueError('valid image, mask and xyxy box required')
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError('nonempty box required')
    cx, cy = (x1+x2)/2, (y1+y2)/2
    radius = max(x2-x1, y2-y1)*.25
    bounds = (max(0, int(np.floor(cx-radius))), max(0, int(np.floor(cy-radius))),
              min(image.width, int(np.ceil(cx+radius))), min(image.height, int(np.ceil(cy+radius))))
    a, b, c, d = bounds
    if c <= a or d <= b:
        raise ValueError('center outside image')
    pixels = np.array(image)
    pixels[~mask] = np.array([round(v*255) for v in MEAN], dtype=np.uint8)
    coverage = float(mask[b:d, a:c].mean())
    return Image.fromarray(pixels).crop(bounds), {'bounds': list(bounds), 'mask_coverage': coverage,
                                                'actual_head_location_verified': False}


def encode_crops(model, images, device, batch_size=8):
    import torch
    if not images:
        return np.empty((0, MODES['whole']), dtype=np.float64)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            x = torch.stack([tensor_image(im) for im in images[start:start+batch_size]]).to(device)
            parts.append(model(x).cpu().numpy())
    array = np.concatenate(parts).astype(np.float64)
    if array.shape != (len(images), MODES['whole']) or not np.isfinite(array).all():
        raise ValueError('invalid standard DINOv2 features')
    return array


def extract_features(model, whole, centers, device, batch_size=8):
    first = encode_crops(model, whole, device, batch_size)
    second = encode_crops(model, centers, device, batch_size)
    return {'whole': first, 'whole_center': np.concatenate([first, second], axis=1)}


def fit_linear(features, truth, l2=.01):
    """Training arrays only. Standardize on train, fixed weighted CE + L2."""
    import torch
    features = np.asarray(features, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.int64)
    if (features.ndim != 2 or features.shape[0] != len(truth) or not np.isfinite(features).all()
            or set(truth.tolist()) != {0, 1, 2} or l2 <= 0):
        raise ValueError('finite training features and all three classes required')
    mean, scale = features.mean(0), features.std(0)
    scale[scale < 1e-8] = 1
    x, y = torch.from_numpy((features-mean)/scale), torch.from_numpy(truth)
    counts = np.bincount(truth, minlength=3)
    class_weights = torch.from_numpy(len(truth)/(3*counts))
    linear = torch.nn.Linear(features.shape[1], 3, dtype=torch.float64)
    with torch.no_grad():
        linear.weight.zero_(); linear.bias.zero_()
    optimizer = torch.optim.LBFGS(linear.parameters(), lr=1, max_iter=300, max_eval=600,
                                tolerance_grad=1e-7, tolerance_change=1e-9, line_search_fn='strong_wolfe')
    history = []
    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(linear(x), y, weight=class_weights)
        objective = loss + .5*l2*linear.weight.square().sum()
        if not torch.isfinite(objective):
            raise ValueError('nonfinite linear objective')
        objective.backward(); history.append(float(objective.detach()))
        return objective
    optimizer.step(closure)
    head = {'mean': torch.from_numpy(mean), 'scale': torch.from_numpy(scale),
            'weight': linear.weight.detach(), 'bias': linear.bias.detach()}
    return head, {'closure_evaluations': len(history), 'initial_objective': history[0],
                  'final_objective': history[-1], 'train_class_counts': counts.tolist(), 'l2': l2}


def probabilities(features, head):
    import torch
    x = torch.as_tensor(np.asarray(features), dtype=torch.float64)
    d = head['mean'].numel()
    if (x.ndim != 2 or x.shape[1] != d or head['scale'].shape != (d,)
            or head['weight'].shape != (3, d) or head['bias'].shape != (3,)
            or not all(torch.isfinite(v).all() for v in head.values()) or (head['scale'] <= 0).any()):
        raise ValueError('invalid feature/head shape or values')
    return (((x-head['mean'])/head['scale']) @ head['weight'].T + head['bias']).softmax(1).numpy()


class DinoStagePredictor:
    def __init__(self, weights, backbone_dir=None, device='cpu', allow_research=False):
        import torch
        weights = Path(weights)
        card = json.loads(weights.with_suffix('.model-card.json').read_text(encoding='utf-8'))
        if backbone_dir is None:
            backbone_dir = card.get('backbone_dir')
        if not backbone_dir:
            raise ValueError('DINOv2 backbone directory required via --stage-backbone or model card')
        torch_device = f'cuda:{str(device).strip()}' if str(device).strip().isdigit() else device
        self.mode = card.get('feature_mode')
        if (not allow_research or card.get('architecture') != 'frozen_dinov2_vits14_linear_stage'
                or card.get('experiment_kind') != 'post_test_stage_development'
                or card.get('weights_sha256') != digest(weights) or self.mode not in MODES
                or card.get('classes') != list(CLASSES) or card.get('label_source') != 'human_confirmed_crop_review'
                or card.get('independent_test_evaluated') is not False):
            raise ValueError('explicit research head/card/checksum required')
        artifact, _, _ = verify_artifact(backbone_dir)
        if (artifact['weights_sha256'] != card['backbone_weights_sha256']
                or digest(Path(backbone_dir)/'artifact.json') != card['backbone_artifact_sha256']):
            raise ValueError('head and backbone identity mismatch')
        self.head = torch.load(weights, map_location='cpu', weights_only=True)
        probabilities(np.zeros((1, MODES[self.mode])), self.head)
        self.model, _ = load_backbone(backbone_dir, torch_device)
        self.device, self.version = torch_device, card['model_version']
        self.seg_weights_sha256 = card.get('seg_weights_sha256')

    def predict(self, image, masks, boxes):
        if len(masks) != len(boxes):
            raise ValueError('mask/box count mismatch')
        if not len(masks):
            return []
        whole = [masked_crop(image, mask, box) for mask, box in zip(masks, boxes)]
        if self.mode == 'whole':
            features = encode_crops(self.model, whole, self.device)
        else:
            centers = [center_crop(image, mask, box)[0] for mask, box in zip(masks, boxes)]
            features = extract_features(self.model, whole, centers, self.device)[self.mode]
        probs = probabilities(features, self.head)
        return [{'stage': CLASSES[int(p.argmax())] if p.max() >= .6 else None,
                 'stage_candidate': CLASSES[int(p.argmax())], 'stage_score': float(p.max()),
                 'stage_model_version': self.version,
                 'stage_status': 'predicted_research_uncalibrated' if p.max() >= .6 else 'abstained_research_uncalibrated'}
                for p in probs]

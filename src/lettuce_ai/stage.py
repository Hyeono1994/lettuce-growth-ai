"""Research-only crop stage classification using confirmed per-instance labels."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from .data import digest, inside, write_json

CLASSES = ('VG', 'HI', 'HE')
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def partitions(document):
    records = document['records']
    ids, identities, roles = set(), set(), {'train': set(), 'val': set()}
    for r in records:
        identity = (r['season_id'], r['coco_image_id'], r['polygon_annotation_id'])
        if r['review_id'] in ids or identity in identities:
            raise ValueError('duplicate review/instance identity')
        ids.add(r['review_id']); identities.add(identity)
        if r['season_id'] != '1st' or r['split_role'] not in roles:
            raise ValueError('only frozen first-season train/validation roles are allowed')
        if r['human_confirmed'] is not True or r['label_source'] != 'human_confirmed_crop_review':
            raise ValueError('explicit human crop confirmation required')
        if r['observed_stage'] not in (*CLASSES, 'UNSURE'):
            raise ValueError('invalid human stage')
        roles[r['split_role']].add(r['leakage_group_id'])
    if roles['train'] & roles['val']:
        raise ValueError('cultivation groups overlap')
    train = [r for r in records if r['split_role'] == 'train' and r['observed_stage'] in CLASSES]
    diagnostic = [r for r in records if r['split_role'] == 'val' and r['observed_stage'] in CLASSES]
    primary = [r for r in diagnostic if r['blind_first_choice_recorded'] and not r['ai_seen_before_first_choice']
               and r['first_human_stage'] == r['observed_stage']]
    if set(r['observed_stage'] for r in train) != set(CLASSES) or not primary:
        raise ValueError('all three training classes and blind-first validation are required')
    return train, primary, diagnostic


def masked_crop(image, mask, box):
    image = image.convert('RGB')
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (image.height, image.width) or not mask.any():
        raise ValueError('nonempty image-sized mask required')
    x1, y1, x2, y2 = map(float, box)
    if not all(np.isfinite([x1,y1,x2,y2])) or x2 <= x1 or y2 <= y1:
        raise ValueError('valid xyxy box required')
    pad = max(20, round(max(x2-x1,y2-y1)*.18))
    bounds = (max(0,int(x1-pad)),max(0,int(y1-pad)),min(image.width,int(x2+pad)),min(image.height,int(y2+pad)))
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError('box outside image')
    pixels = np.array(image)
    pixels[~mask] = np.array([round(v*255) for v in MEAN], dtype=np.uint8)
    return Image.fromarray(pixels).crop(bounds)


def tensor_image(image, augment=False):
    import torch
    if augment:
        if random.random() < .5:
            image = ImageOps.mirror(image)
        if random.random() < .5:
            image = ImageOps.flip(image)
        image = image.rotate(random.choice([0,90,180,270]), expand=True)
        image = ImageEnhance.Brightness(image).enhance(random.uniform(.85,1.15))
    image = ImageOps.pad(image, (224,224), method=Image.Resampling.BILINEAR,
                         color=tuple(round(v*255) for v in MEAN))
    pixels = np.array(image,dtype=np.float32)/255
    pixels = (pixels-np.array(MEAN,dtype=np.float32))/np.array(STD,dtype=np.float32)
    return torch.from_numpy(pixels).permute(2,0,1)


def make_model():
    import torch
    from torchvision.models import resnet50

    class CropStageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = resnet50(weights=None)
            self.encoder.fc = torch.nn.Identity()
            self.head = torch.nn.Sequential(torch.nn.Linear(2048,128),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(128,3))

        def forward(self, images):
            return self.head(self.encoder(images))

    return CropStageModel()


def metrics(truth, predicted):
    matrix = np.zeros((3,3),dtype=int)
    for y,p in zip(truth,predicted):
        matrix[y,p] += 1
    per = {}
    for n,stage in enumerate(CLASSES):
        tp = int(matrix[n,n]); precision=tp/max(1,int(matrix[:,n].sum())); recall=tp/max(1,int(matrix[n].sum()))
        per[stage]={'support':int(matrix[n].sum()),'precision':precision,'recall':recall,'f1':2*precision*recall/max(1e-12,precision+recall)}
    return {'count':int(matrix.sum()),'correct':int(matrix.trace()),'accuracy':float(matrix.trace()/max(1,matrix.sum())),
            'macro_f1':sum(r['f1'] for r in per.values())/3,'classes':list(CLASSES),'confusion_matrix':matrix.tolist(),'per_class':per}


def train(config_path):
    import torch
    from .training_data import check_identity_notice, decode_rle
    cfg=json.loads(Path(config_path).read_text(encoding='utf-8'))
    check_identity_notice(Path(cfg['coco']).parent)
    out=Path(cfg['run_dir'])
    if out.exists():
        raise ValueError('preserve existing training runs')
    document=json.loads(Path(cfg['review_manifest']).read_text(encoding='utf-8'))
    training, primary, diagnostic=partitions(document)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    device=cfg.get('device','cuda')
    if device=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    source=Path(cfg['binary_weights'])
    card=json.loads(source.with_suffix('.model-card.json').read_text(encoding='utf-8'))
    if card.get('classes')!={'1':'lettuce'} or card.get('weights_sha256')!=digest(source):
        raise ValueError('verified local binary checkpoint required')
    coco=json.loads(Path(cfg['coco']).read_text(encoding='utf-8'))
    ann_by_id={r['id']:r for r in coco['annotations']}
    image_by_id={r['id']:r for r in coco['images']}
    crops={}; checked=set()
    for row in training+diagnostic:
        path=inside(cfg['source_root'],row['source_relative_path'])
        if path not in checked:
            if digest(path)!=row['image_sha256']:
                raise ValueError('source photo changed')
            checked.add(path)
        ann=ann_by_id[row['polygon_annotation_id']]; image_record=image_by_id[row['coco_image_id']]
        if ann['image_id']!=row['coco_image_id'] or image_record['file_name']!=row['source_relative_path'] or ann['bbox']!=row['bbox']:
            raise ValueError('annotation identity changed')
        with Image.open(path) as im:
            x,y,w,h=ann['bbox']
            mask=decode_rle(ann['segmentation'],im.width,im.height)
            crops[row['review_id']]=masked_crop(im,mask,(x,y,x+w,y+h))
    model=make_model()
    binary=torch.load(source,map_location='cpu',weights_only=True)
    model.encoder.load_state_dict({k.removeprefix('backbone.body.'):v for k,v in binary.items() if k.startswith('backbone.body.')},strict=True)
    del binary,coco,ann_by_id
    for p in model.encoder.parameters():
        p.requires_grad=False
    model.to(device)
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=.001,weight_decay=.01)
    counts=Counter(r['observed_stage'] for r in training)
    weights=torch.tensor([len(training)/(3*counts[s]) for s in CLASSES],device=device)
    loss_fn=torch.nn.CrossEntropyLoss(weight=weights)
    out.mkdir(parents=True)
    write_json(out/'protocol.json',{'train_ids':[r['review_id'] for r in training],'primary_validation_ids':[r['review_id'] for r in primary],
                                  'diagnostic_validation_ids':[r['review_id'] for r in diagnostic],'epochs':cfg['epochs'],
                                  'checkpoint_selection':'fixed_final_epoch','second_season_used':False,'validation_used_for_gradients':False,
                                  'labels_source':'explicit_human_crop_confirmations','review_manifest_sha256':digest(Path(cfg['review_manifest'])),
                                  'local_binary_sha256':digest(source),'seed':cfg['seed'],'input':'target mask crop, neutral background, padded 224 RGB'})
    history=[]
    for epoch in range(cfg['epochs']):
        if epoch==cfg['head_only_epochs']:
            for p in model.encoder.layer4.parameters():
                p.requires_grad=True
            optimizer.add_param_group({'params':model.encoder.layer4.parameters(),'lr':.00003})
        model.train(); model.encoder.eval()  # Keep batch-norm statistics fixed for this small pilot.
        order=list(training); random.shuffle(order)
        total=0
        for start in range(0,len(order),cfg['batch_size']):
            rows=order[start:start+cfg['batch_size']]
            x=torch.stack([tensor_image(crops[r['review_id']],True) for r in rows]).to(device)
            y=torch.tensor([CLASSES.index(r['observed_stage']) for r in rows],device=device)
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            loss.backward(); optimizer.step(); total+=loss.item()*len(rows)
        history.append({'epoch':epoch+1,'train_loss':total/len(training)})
        print(json.dumps(history[-1]),flush=True)
    torch.save(model.cpu().state_dict(),out/'final.pth')
    model.to(device).eval()
    def evaluate(rows):
        predictions=[]; truth=[]
        with torch.inference_mode():
            for row in rows:
                probs=model(tensor_image(crops[row['review_id']]).unsqueeze(0).to(device)).softmax(1)[0].cpu().tolist()
                pred=int(np.argmax(probs)); truth.append(CLASSES.index(row['observed_stage']))
                predictions.append({'review_id':row['review_id'],'truth':row['observed_stage'],'predicted':CLASSES[pred],
                                    'stage_score':probs[pred],'probabilities':dict(zip(CLASSES,probs))})
        result=metrics(truth,[CLASSES.index(r['predicted']) for r in predictions])
        result['predictions']=predictions
        return result
    result={'train':evaluate(training),'primary_validation':evaluate(primary),'assisted_validation_diagnostic':evaluate(diagnostic),
            'majority_training_class':counts.most_common(1)[0][0],
            'second_season_used':False,'limits':'Small development sample; primary is concordant blind-first subset. Diagnostic includes AI-assisted labels. No end-to-end stage AP assessed.'}
    write_json(out/'metrics.json',result); write_json(out/'history.json',history)
    write_json((out/'final.pth').with_suffix('.model-card.json'),{'architecture':'local_resnet50_crop_stage','trained':True,
               'training_task':'crop_growth_stage_classification','classes':dict(enumerate(CLASSES)),'model_version':out.name,
               'weights_sha256':digest(out/'final.pth'),'experiment_kind':'pilot','individual_growth_stage_verified':True,
               'label_source':'human_confirmed_crop_review','delivery_license_reviewed':False,
               'pretrained_source':'own_local_binary_mask_model','binary_source_sha256':digest(source),
               'input':'predicted or annotated target mask crop; neutral background; padded 224 RGB',
               'training_count':len(training),'primary_validation_count':len(primary),'independent_test_evaluated':False,
               'stage_confidence_calibrated':False,'growth_age_available':False})
    print(json.dumps({k:{x:result[k][x] for x in ['count','correct','accuracy','macro_f1']} for k in ['train','primary_validation','assisted_validation_diagnostic']}),flush=True)
    return result


class StagePredictor:
    def __init__(self, weights, device='cpu', allow_research=False):
        import torch
        weights=Path(weights)
        card=json.loads(weights.with_suffix('.model-card.json').read_text(encoding='utf-8'))
        if (not allow_research or card.get('experiment_kind')!='pilot' or card.get('trained') is not True
            or card.get('architecture')!='local_resnet50_crop_stage' or card.get('individual_growth_stage_verified') is not True
            or card.get('label_source')!='human_confirmed_crop_review' or card.get('classes')!={'0':'VG','1':'HI','2':'HE'}
            or card.get('weights_sha256')!=digest(weights)):
            raise ValueError('research crop stage model card/checksum/labels invalid')
        self.model=make_model()
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.model.to(device).eval(); self.device=device; self.version=card['model_version']
        self.binary_source_sha256=card['binary_source_sha256']

    def predict(self, image, masks, boxes):
        import torch
        if not masks:
            return []
        tensors=torch.stack([tensor_image(masked_crop(image,mask,box)) for mask,box in zip(masks,boxes)])
        results=[]
        with torch.inference_mode():
            for start in range(0,len(tensors),16):
                probs=self.model(tensors[start:start+16].to(self.device)).softmax(1).cpu().numpy()
                results.extend({'stage':CLASSES[int(p.argmax())] if p.max() >= .6 else None,
                                'stage_candidate':CLASSES[int(p.argmax())],'stage_score':float(p.max()),'stage_model_version':self.version,
                                'stage_status':'predicted_research_uncalibrated' if p.max() >= .6 else 'abstained_research_uncalibrated'} for p in probs)
        return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    train(args.config)


if __name__=='__main__':
    main()

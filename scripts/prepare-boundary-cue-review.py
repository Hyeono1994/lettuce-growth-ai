"""Build a local review of the outer leaves and center for selected demo outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from lettuce_ai.data import digest, write_json
from lettuce_ai.stage_mask_audit import BOX_KEYS
from lettuce_ai.training_data import read_json
from lettuce_ai.tray_stage_review import get_image, positioned


def write_views(site, image, key, bbox):
    x1, y1, x2, y2 = bbox
    pad = .25*max(x2-x1, y2-y1)
    origin_x, origin_y = max(0,int(x1-pad)), max(0,int(y1-pad))
    end_x, end_y = min(image.width,int(x2+pad+1)), min(image.height,int(y2+pad+1))
    crop = image.crop((origin_x, origin_y, end_x, end_y))
    draw = ImageDraw.Draw(crop)
    draw.rectangle((x1-origin_x,y1-origin_y,x2-origin_x,y2-origin_y),outline='#c52bdb',width=4)
    ImageOps.contain(crop, (660,550), method=Image.Resampling.LANCZOS).save(site/f'{key}.jpg',quality=94)
    context = ImageOps.contain(image,(960,720),method=Image.Resampling.LANCZOS)
    scale_x,scale_y = context.width/image.width,context.height/image.height
    ImageDraw.Draw(context).rectangle((x1*scale_x,y1*scale_y,x2*scale_x,y2*scale_y),outline='#cc31dc',width=5)
    context.save(site/f'{key}-context.jpg',quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-id',required=True)
    parser.add_argument('--audit',required=True)
    parser.add_argument('--ids',type=int,nargs='+',required=True)
    parser.add_argument('--out',required=True)
    args = parser.parse_args()
    if len(set(args.ids)) != len(args.ids):
        raise ValueError('duplicate detection id')
    audit = Path(args.audit)
    summary = read_json(audit/'summary.json')
    candidates = {row['id'] for row in summary['boundary_candidates'] if row['front']}
    if not set(args.ids) <= candidates:
        raise ValueError('expected HI/HE audit candidates in the front tray')
    table_path = audit/'detections.csv'
    with table_path.open(encoding='utf-8-sig',newline='') as file:
        rows = {int(row['instance_id']): row for row in csv.DictReader(file)}
    root = Path('data/processed/yolo-pilot-v001/2nd')
    photo, = [item for item in read_json(root/'manifest.json')['images'] if item['image_id']==args.image_id]
    record, = [im for im in read_json(root/'coco.json')['images'] if im['id']==photo['coco_image_id']]
    source = read_json('config/local-stage-v001.json')
    image = get_image(source['source_root'],record,photo['sha256'])
    boxes = [tuple(float(rows[key][coord]) for coord in BOX_KEYS) for key in args.ids]
    if not all(positioned(box) for box in boxes):
        raise ValueError('target left the fixed front tray geometry')
    plan = {'source_sha256':photo['sha256'],'previous_detections_sha256':digest(table_path),
            'case_order':args.ids,'previous_model_may_have_been_seen':True,'scope':'diagnostic review',
            'fields':['center','spread','fullness','stage']}
    batch = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:12]
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    site = out/'site'
    site.mkdir()
    for key,box in zip(args.ids,boxes,strict=True):
        write_views(site,image,key,box)
    template = Path('src/lettuce_ai/static/boundary_cue_review.html').read_text(encoding='utf-8')
    (site/'index.html').write_text(template.replace('{{PAYLOAD}}',json.dumps({'batch':batch,'ids':args.ids})),
                                  encoding='utf-8')
    write_json(out/'plan.json',{'batch':batch,**plan,'cases':[
        {'id':key,'frozen_stage':rows[key]['stage'],'frozen_stage_score':float(rows[key]['stage_score']),
         'box':dict(zip(BOX_KEYS,box))}
        for key,box in zip(args.ids,boxes,strict=True)]})
    print(batch,flush=True)


if __name__ == '__main__':
    main()

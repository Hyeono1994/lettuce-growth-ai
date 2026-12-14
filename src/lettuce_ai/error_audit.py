"""Post-test DAT error and mask-geometry diagnostics; never changes model or labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .age_model import regression_metrics
from .data import digest, inside, write_json
from .stage import masked_crop
from .training_data import decode_rle

FLAG_RULES = {'small_mask_fraction_below':.001,'low_bbox_fill_below':.35,
              'elongated_bbox_ratio_above':3.,'large_mask_fraction_above':.1,'border_tolerance_px':1}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def mask_geometry(ann,width,height):
    x,y,w,h = map(float,ann['bbox']);area = float(ann['area'])
    if (not np.isfinite([x,y,w,h,area]).all() or width<=0 or height<=0 or w<=0 or h<=0
        or area<=0 or x<0 or y<0 or x+w>width or y+h>height or area>w*h):
        raise ValueError('valid COCO area and in-image bbox required')
    return {'mask_fraction':area/(width*height),'bbox_width_fraction':w/width,'bbox_height_fraction':h/height,
            'bbox_fill':area/(w*h),'bbox_aspect_ratio':max(w,h)/min(w,h),
            'touches_border':bool(x<=1 or y<=1 or x+w>=width-1 or y+h>=height-1),
            'bbox_center_x_fraction':(x+w/2)/width,'bbox_center_y_fraction':(y+h/2)/height}


def review_flags(values):
    flags = []
    if values['mask_fraction']<FLAG_RULES['small_mask_fraction_below']:flags.append('small_relative_mask')
    if values['bbox_fill']<FLAG_RULES['low_bbox_fill_below']:flags.append('low_bbox_fill')
    if values['bbox_aspect_ratio']>FLAG_RULES['elongated_bbox_ratio_above']:flags.append('elongated_bbox')
    if values['mask_fraction']>FLAG_RULES['large_mask_fraction_above']:flags.append('large_relative_mask')
    if values['touches_border']:flags.append('image_border_contact')
    return flags


def error_summary(rows):
    if not rows:return None
    m = regression_metrics([r['truth'] for r in rows],[r['predicted'] for r in rows])
    by_day = defaultdict(list)
    for r in rows:by_day[r['truth']].append(abs(r['predicted']-r['truth']))
    return {**m,'DAT_count':len(by_day),'equal_DAT_mae_days':float(np.mean([np.mean(v) for v in by_day.values()]))}


def camera_diagnostics(photos):
    cameras = sorted({r['camera_id'] for r in photos})
    rows = []
    for cam in cameras:
        subset = [r for r in photos if r['camera_id']==cam]
        rows.append({'camera_id':cam,**error_summary(subset),
                     'DAT_min':min(r['truth'] for r in subset),'DAT_max':max(r['truth'] for r in subset)})
    common = sorted(set.intersection(*({r['truth'] for r in photos if r['camera_id']==cam} for cam in cameras)))
    matched = [{'camera_id':cam,**error_summary([r for r in photos if r['camera_id']==cam and r['truth'] in common])}
               for cam in cameras] if common else []
    per_day = []
    for day in sorted({r['truth'] for r in photos}):
        for cam in cameras:
            subset = [r for r in photos if r['truth']==day and r['camera_id']==cam]
            if subset:per_day.append({'DAT_day1':day,'camera_id':cam,**error_summary(subset)})
    return {'all_photos':rows,'common_DAT_days':common,'common_DAT_comparison':matched,'per_DAT_camera':per_day,
            'warning':'Pooled camera errors confound DAT coverage. Common-DAT results are descriptive; no camera cause or independent-plant claim.'}


def age_band(day):
    return '11_14' if day<15 else '15_28' if day<=28 else '29_42' if day<=42 else '43_46'


def select_cases(rows):
    """Error extremes, geometry signals, and same-DAT/camera low-error controls."""
    selected,used = [],set()
    def add(row,role):
        if row['image_id'] in used:return False
        used.add(row['image_id']);selected.append({**row,'selection_role':role})
        return True
    for band in ('11_14','15_28','29_42','43_46'):
        subset = [r for r in rows if age_band(r['truth'])==band]
        start = len(selected);high = []
        # Rotate cameras to avoid one view occupying all high-error examples.
        queues = {cam:sorted([r for r in subset if r['camera_id']==cam],key=lambda r:(-r['absolute_error_days'],r['image_id'],r['annotation_id']))
                  for cam in sorted({r['camera_id'] for r in subset})}
        while len(high)<6:
            changed = False
            for queue in queues.values():
                while queue:
                    row=queue.pop(0)
                    if add(row,'high_error'):
                        high.append(row);changed=True;break
                if len(high)==6:break
            if not changed:break
        n = 0
        for row in sorted([r for r in subset if r['flags']],key=lambda r:(-len(r['flags']),-r['absolute_error_days'],r['image_id'])):
            if add(row,'geometry_signal'):n+=1
            if n==3:break
        for target in high[:3]:
            candidates = [r for r in subset if r['truth']==target['truth'] and r['camera_id']==target['camera_id'] and r['image_id'] not in used]
            for row in sorted(candidates,key=lambda r:(r['absolute_error_days'],r['image_id'],r['annotation_id'])):
                if add(row,'same_DAT_camera_low_error_control'):break
        for row in sorted(subset,key=lambda r:(-r['absolute_error_days'],r['image_id'],r['annotation_id'])):
            if len(selected)-start>=12:break
            add(row,'additional_error_example')
    for n,row in enumerate(selected,1):row['review_id']=f'quality_{n:03d}'
    return selected


def geometry_summary(rows):
    return {'polygon_crop_count':len(rows),'photo_count':len({r['image_id'] for r in rows}),
            'flagged_crop_count':sum(bool(r['flags']) for r in rows),
            'flagged_photo_count':len({r['image_id'] for r in rows if r['flags']}),
            'flag_counts':dict(Counter(f for r in rows for f in r['flags'])),
            'quantiles':{key:dict(zip(('p05','median','p95'),map(float,np.quantile([r[key] for r in rows],[.05,.5,.95]))))
                         for key in ('mask_fraction','bbox_fill','bbox_aspect_ratio')},
            'warning':'Heuristic review signals, not defective-mask labels. No automatic exclusion.'}


def csv_write(path,rows,fields=None):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields or list(rows[0]),extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def build(config_path):
    cfg=read(config_path);source_cfg=read(cfg['age_test_config'])
    out,report=Path(cfg['audit_dir']),Path(cfg['report_dir'])
    if out.exists() or report.exists():raise ValueError('preserve previous audits and reviewer decisions')
    run=Path(source_cfg['run_dir']);evaluation=Path(source_cfg['evaluation_dir'])
    metrics=read(evaluation/'metrics.json');fingerprint=read(evaluation/'fingerprint.json')
    if read(evaluation/'test-consumption.json')['status']!='completed':raise ValueError('completed frozen test required')
    if digest(run/'final.pth')!=metrics['weights_sha256'] or digest(Path(source_cfg['age_labels']))!=fingerprint['age_labels_sha256']:
        raise ValueError('source model or DAT targets changed')
    dataset=read(source_cfg['dataset_config']);specs={s['season_id']:s for s in dataset['datasets']}
    image_index,ann_index,manifests={}, {}, {}
    for season,spec in specs.items():
        manifest=read(spec['manifest']);manifests[season]=manifest
        if digest(Path(spec['coco']))!=manifest['coco_sha256']:raise ValueError('annotation changed')
        image_index[season]={r['image_id']:r for r in manifest['images']}
        coco=read(spec['coco']);ann_index[season]={r['id']:r for r in coco['annotations']}
    def join(season,image_id,ann_id,truth,predicted,capture_date):
        image=image_index[season][image_id];ann=ann_index[season][ann_id]
        if ann['image_id']!=image['coco_image_id'] or capture_date!=image['capture_date']:
            raise ValueError('annotation/photo identity changed')
        geom=mask_geometry(ann,image['width'],image['height'])
        return {'season_id':season,'image_id':image_id,'annotation_id':ann_id,'camera_id':image['camera_id'],
                'capture_date':capture_date,'image_sha256':image['sha256'],'truth':truth,'predicted':predicted,'error_days':predicted-truth,
                'absolute_error_days':abs(predicted-truth),**geom,'flags':review_flags(geom)}
    journal=[json.loads(line) for line in (evaluation/'photos.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(journal)!=metrics['total_photos']:raise ValueError('evaluation journal count changed')
    test,photos=[],[]
    for r in journal:
        if r['source_sha256']!=image_index['2nd'][r['image_id']]['sha256']:raise ValueError('source photo identity changed')
        for c in r['crops']:test.append(join('2nd',r['image_id'],c['annotation_id'],r['truth'],c['predicted'],r['capture_date']))
        if r['crops']:
            photos.append({'image_id':r['image_id'],'capture_date':r['capture_date'],'camera_id':r['camera_id'],
                           'truth':r['truth'],'predicted':float(np.mean([c['predicted'] for c in r['crops']]))})
    training=read(run/'metrics.json')['train']['predictions']
    first=[join('1st',r['image_id'],r['annotation_id'],r['truth'],r['predicted'],r['capture_date']) for r in training]
    cache=np.load(run/'training-features.npz')
    expected=np.array([[r[k] for k in ('mask_fraction','bbox_width_fraction','bbox_height_fraction','bbox_fill')] for r in first])
    if cache['features'].shape[0]!=len(first) or not np.allclose(cache['features'][:,-4:],expected):
        raise ValueError('training cache geometry order differs from archived predictions')
    cameras=camera_diagnostics(photos)
    matched=[]
    for day,cam in sorted({(r['truth'],r['camera_id']) for r in test} & {(r['truth'],r['camera_id']) for r in first}):
        a=[r for r in first if r['truth']==day and r['camera_id']==cam]
        b=[r for r in test if r['truth']==day and r['camera_id']==cam]
        matched.append({'DAT_day1':day,'camera_id':cam,'first_crop_count':len(a),'second_crop_count':len(b),
                        'first_median_mask_fraction':float(np.median([r['mask_fraction'] for r in a])),
                        'second_median_mask_fraction':float(np.median([r['mask_fraction'] for r in b])),
                        'first_median_bbox_fill':float(np.median([r['bbox_fill'] for r in a])),
                        'second_median_bbox_fill':float(np.median([r['bbox_fill'] for r in b]))})
    selected=select_cases(test)
    inputs={'weights_sha256':metrics['weights_sha256'],'test_metrics_sha256':digest(evaluation/'metrics.json'),
            'test_journal_sha256':digest(evaluation/'photos.jsonl'),'age_labels_sha256':fingerprint['age_labels_sha256'],
            'human_stage_manifest_sha256':digest(Path(cfg['human_stage_manifest'])),
            'train_predictions_sha256':digest(run/'metrics.json'),'train_feature_cache_sha256':digest(run/'training-features.npz'),
            'source_manifests':{s:digest(Path(v['manifest'])) for s,v in specs.items()}}
    batch_payload=json.dumps({'inputs':inputs,'selection':[(r['image_id'],r['annotation_id']) for r in selected]},sort_keys=True).encode()
    batch_sha=hashlib.sha256(batch_payload).hexdigest()
    out.mkdir(parents=True);report.mkdir(parents=True)
    result={'inputs':inputs,'camera_diagnostics':cameras,'first_geometry':geometry_summary(first),'second_geometry':geometry_summary(test),
            'heuristic_rules':FLAG_RULES,'matched_DAT_camera_geometry':matched,'review_count':len(selected),'batch_sha256':batch_sha,
            'purpose':'post-test exploratory diagnosis, not a new independent score or mask ground truth',
            'source_predictions_recomputed':False,'model_modified':False,'labels_modified':False,'human_confirmations_created':0,
            'selection':'four DAT strata; high error camera rotation, geometry signals, and same-DAT/camera low-error controls; one crop per source photo'}
    write_json(out/'audit.json',result)
    write_json(out/'selected-cases.json',{'batch_sha256':batch_sha,'records':selected})
    csv_rows=[{**r,'flags':'|'.join(r['flags'])} for r in test]
    csv_write(report/'all_polygon_diagnostics.csv',csv_rows)
    csv_write(report/'camera_overall.csv',cameras['all_photos'])
    csv_write(report/'camera_common_DAT.csv',cameras['common_DAT_comparison'])
    csv_write(report/'camera_by_DAT.csv',cameras['per_DAT_camera'])
    csv_write(report/'matched_season_geometry.csv',matched)
    write_json(report/'summary.json',result)
    render_cases(report,selected,ann_index['2nd'],image_index['2nd'],Path(specs['2nd']['root']),batch_sha)
    return result


def render_cases(report,rows,annotations,images,root,batch_sha):
    from textwrap import shorten
    assets=report/'assets';assets.mkdir()
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
    # Eight cases per sheet; each case shows raw crop and exact neutral-mask crop.
    sheets={}
    for n,r in enumerate(rows):
        source=images[r['image_id']];path=inside(root,source['relative_path'])
        if digest(path)!=source['sha256']:raise ValueError('source photo changed before review rendering')
        with Image.open(path) as original:image=original.convert('RGB')
        ann=annotations[r['annotation_id']];x,y,w,h=ann['bbox'];box=[x,y,x+w,y+h]
        mask=decode_rle(ann['segmentation'],image.width,image.height).astype(bool)
        masked=masked_crop(image,mask,box)
        pad=max(20,round(max(w,h)*.18));bounds=(max(0,int(x-pad)),max(0,int(y-pad)),min(image.width,int(x+w+pad)),min(image.height,int(y+h+pad)))
        raw=image.crop(bounds)
        context=image.copy();draw=ImageDraw.Draw(context);draw.rectangle(box,outline='#ff3c59',width=8)
        context.thumbnail((960,720));context.save(assets/f"{r['review_id']}_context.jpg",quality=86)
        for label,im in [('raw',raw),('mask',masked)]:
            im.thumbnail((440,440));im.save(assets/f"{r['review_id']}_{label}.jpg",quality=92)
        page=n//8
        if page not in sheets:sheets[page]=Image.new('RGB',(1500,4*390),(248,249,246))
        sheet=sheets[page];left=(n%2)*750;top=((n%8)//2)*390;d=ImageDraw.Draw(sheet)
        title=f"{r['review_id']} | {r['camera_id']} | DAT {r['truth']} -> {r['predicted']:.1f} | err {r['error_days']:+.1f}"
        d.text((left+6,top+4),title,fill='#173626',font=font)
        caption=f"{r['selection_role']} | flags: {','.join(r['flags']) or 'none'}"
        d.text((left+6,top+27),shorten(caption,width=82,placeholder='...'),fill='#445446',font=font)
        for k,im in enumerate([raw,masked]):
            thumb=im.copy();thumb.thumbnail((365,330));sheet.paste(thumb,(left+k*375+5,top+55))
    for page,sheet in sheets.items():sheet.save(report/f'contact_{page+1:02d}.jpg',quality=92)
    payload={'batch_sha256':batch_sha,'records':rows}
    write_json(report/'review-data.json',payload)
    template=(Path(__file__).parent/'static'/'quality_review.html').read_text(encoding='utf-8')
    (report/'index.html').write_text(template.replace('__REVIEW_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')


def lighting_probe(config_path):
    """Exploratory input intervention on already-selected cases, not a new test score."""
    import torch
    from PIL import ImageEnhance
    from .age_model import AgePredictor, feature_batch, ridge_predict
    from .age_test import select_polygons
    cfg=read(config_path);source_cfg=read(cfg['age_test_config']);out=Path(cfg['audit_dir'])
    destination=out/'lighting-probe.json'
    if destination.exists():raise ValueError('preserve the existing lighting diagnostic')
    audit=read(out/'audit.json');cases=read(out/'selected-cases.json')['records']
    weights=Path(source_cfg['run_dir'])/'final.pth'
    if digest(weights)!=audit['inputs']['weights_sha256']:raise ValueError('diagnostic model changed')
    dataset=read(source_cfg['dataset_config']);spec=next(s for s in dataset['datasets'] if s['season_id']=='2nd')
    images={r['image_id']:r for r in read(spec['manifest'])['images']}
    annotations={r['id']:r for r in read(spec['coco'])['annotations']}
    by_image=defaultdict(list)
    for ann in annotations.values():by_image[ann['image_id']].append(ann)
    selection_plan=read(source_cfg['test_plan'])
    torch.set_num_threads(4)
    predictor=AgePredictor(weights,source_cfg.get('device','cuda'),allow_research=True)
    factors=[.75,1.,1.25]
    write_json(out/'lighting-probe-plan.json',{'factors':factors,'weights_sha256':digest(weights),
               'batch_sha256':audit['batch_sha256'],'purpose':'exploratory input sensitivity, not original lighting cause or corrected performance',
               'invariant':'same source photo, target mask, geometry, model; outside-mask neutral background reset',
               'no_exclusion_or_tuning':True})
    rows=[]
    for r in cases:
        photo=images[r['image_id']];path=inside(spec['root'],photo['relative_path'])
        if digest(path)!=photo['sha256']:raise ValueError('photo changed')
        with Image.open(path) as im:image=im.convert('RGB')
        masks,boxes,ids,_=select_polygons(image,by_image[photo['coco_image_id']],selection_plan)
        target_index=ids.index(r['annotation_id']);mask=masks[target_index]
        pred={}
        for factor in factors:
            changed=ImageEnhance.Brightness(image).enhance(factor)
            features=feature_batch(predictor.encoder,predictor.projection,changed,masks,boxes,predictor.device)
            pred[str(factor)]=float(ridge_predict(features,predictor.fitted)[target_index])
        if abs(pred['1.0']-r['predicted'])>.001:raise ValueError('unchanged-input prediction does not reproduce frozen source')
        luminance=np.asarray(image.convert('L'))[mask]
        rows.append({'review_id':r['review_id'],'image_id':r['image_id'],'camera_id':r['camera_id'],'truth':r['truth'],
                     'source_mask_luminance_mean_0_255':float(luminance.mean()),'predictions_by_factor':pred,
                     'prediction_span_days':max(pred.values())-min(pred.values()),
                     'dark_minus_original_days':pred['0.75']-pred['1.0'],
                     'bright_minus_original_days':pred['1.25']-pred['1.0']})
    result={'factors':factors,'case_count':len(rows),'weights_sha256':digest(weights),
            'median_prediction_span_days':float(np.median([r['prediction_span_days'] for r in rows])),
            'max_prediction_span_days':max(r['prediction_span_days'] for r in rows),
            'median_dark_minus_original_days':float(np.median([r['dark_minus_original_days'] for r in rows])),
            'median_bright_minus_original_days':float(np.median([r['bright_minus_original_days'] for r in rows])),
            'records':rows,'model_modified':False,'raw_images_modified':False,
            'scope':'48 error/signal/control-selected crops; not representative population, not corrected accuracy, not proof of actual illumination cause'}
    write_json(destination,result)
    csv_write(Path(cfg['report_dir'])/'lighting_probe.csv',[{k:v for k,v in r.items() if k!='predictions_by_factor'}|
               {'prediction_x075':r['predictions_by_factor']['0.75'],'prediction_x100':r['predictions_by_factor']['1.0'],
                'prediction_x125':r['predictions_by_factor']['1.25']} for r in rows])
    return {k:v for k,v in result.items() if k!='records'}


def make_review_handler(directory,port):
    from http.server import SimpleHTTPRequestHandler
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,directory=str(Path(directory).resolve()),**kwargs)
        def log_message(self,*args):pass
        def do_GET(self):
            if self.headers.get('Host') not in {f'127.0.0.1:{port}',f'localhost:{port}'}:
                self.send_error(403);return
            super().do_GET()
        def do_HEAD(self):
            if self.headers.get('Host') not in {f'127.0.0.1:{port}',f'localhost:{port}'}:
                self.send_error(403);return
            super().do_HEAD()
        def end_headers(self):
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; frame-ancestors 'none'")
            super().end_headers()
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--lighting-probe',action='store_true');group.add_argument('--serve',action='store_true')
    p.add_argument('--port',type=int,default=8770);args=p.parse_args()
    if args.serve:
        from http.server import ThreadingHTTPServer
        directory=Path(read(args.config)['report_dir'])
        if not (directory/'index.html').exists():p.error('build review assets first')
        server=ThreadingHTTPServer(('127.0.0.1',args.port),make_review_handler(directory,args.port))
        print(f'Mask quality review: http://127.0.0.1:{args.port}',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:server.server_close()
        return
    if args.lighting_probe:
        print(json.dumps(lighting_probe(args.config),ensure_ascii=False));return
    result=build(args.config)
    print(json.dumps({k:result[k] for k in ('first_geometry','second_geometry','review_count','human_confirmations_created')},ensure_ascii=False))


if __name__=='__main__':main()

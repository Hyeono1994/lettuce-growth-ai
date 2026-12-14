"""Create chronological DAT ground truth from explicitly confirmed transplant dates."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path, PurePosixPath

from .data import NAME, digest, write_json


def validate_config(config):
    if (config.get('confirmed') is not True or config.get('basis') != 'DAT'
        or type(config.get('day_origin')) is not int or config['day_origin'] not in (0,1)
        or config.get('capture_date_source') != 'filename'
        or config.get('confirmation',{}).get('source') != 'user_message'):
        raise ValueError('explicit DAT basis, day origin, filename date and user confirmation required')
    if not config.get('seasons'):
        raise ValueError('confirmed season dates required')
    for season in config['seasons'].values():
        if season.get('confirmed') is not True:
            raise ValueError('season transplant date not confirmed')
        start=date.fromisoformat(season['transplant_date'])
        end=date.fromisoformat(season['end_date']) if season.get('end_date') else None
        if end and end < start:
            raise ValueError('season end precedes transplant')
        for event in season.get('events',[]):
            when=date.fromisoformat(event['date'])
            if when < start or end and when > end:
                raise ValueError('event outside confirmed season interval')


def label_row(row, config):
    validate_config(config)
    season=config['seasons'].get(row['season_id'])
    if season is None:
        raise ValueError('no confirmed transplant date for this season')
    basename=PurePosixPath(row['relative_path'].replace('\\','/')).stem
    match=NAME.fullmatch(basename)
    if not match or basename != row['image_id']:
        raise ValueError('filename and image id mismatch')
    captured=datetime.strptime(match['date']+match['time'],'%Y%m%d%H%M%S').date()
    if row.get('capture_date') != captured.isoformat():
        raise ValueError('metadata capture date differs from filename')
    start=date.fromisoformat(season['transplant_date'])
    elapsed=(captured-start).days
    if elapsed < 0:
        raise ValueError('photo precedes confirmed transplant date')
    if season.get('end_date') and captured > date.fromisoformat(season['end_date']):
        raise ValueError('photo follows confirmed season end')
    return {'image_id':row['image_id'],'season_id':row['season_id'],'capture_date':captured.isoformat(),
            'transplant_date':start.isoformat(),'age_basis':'DAT','day_origin':config['day_origin'],
            'elapsed_days_after_transplant':elapsed,'ground_truth_age_days':elapsed+config['day_origin'],
            'age_label_source':'confirmed_transplant_date_and_filename','age_prediction_days':None,
            'source_sha256':row['sha256']}


def build(config_path, manifests, split_path, out_dir, review_manifest=None):
    out=Path(out_dir)
    if out.exists():
        raise ValueError('output exists; preserve original records and use a new label version')
    cfg=json.loads(Path(config_path).read_text(encoding='utf-8'))
    validate_config(cfg)
    split=json.loads(Path(split_path).read_text(encoding='utf-8'))
    membership={}
    groups={'train':set(),'val':set(),'test':set()}
    for role in ('train','val','test','excluded'):
        for row in split.get(role,[]):
            key=(row['season_id'],row['image_id'])
            if key in membership:
                raise ValueError('image occurs in multiple frozen split roles')
            if role in ('train','val') and row['season_id'] != '1st' or role=='test' and row['season_id'] != '2nd':
                raise ValueError('preserve first-season development and second-season test')
            membership[key]=(role,row)
            if role in groups and row.get('leakage_group_id'):
                groups[role].add(row['leakage_group_id'])
    if groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test']:
        raise ValueError('frozen split has overlapping cultivation groups')
    unique={}; merges=0
    for path in manifests:
        document=json.loads(Path(path).read_text(encoding='utf-8'))
        for row in document['images']:
            label=label_row(row,cfg)
            key=(row['season_id'],row['image_id'])
            if key in unique:
                if unique[key]['source_sha256'] != label['source_sha256'] or unique[key]['capture_date'] != label['capture_date']:
                    raise ValueError('conflicting copies of an image')
                merges+=1
                continue
            role, frozen=membership.get(key,('not_in_pilot_split',None))
            if frozen and (frozen['sha256'] != row['sha256'] or frozen['capture_date'] != row['capture_date']):
                raise ValueError('image differs from frozen split')
            label.update({'split_role':role,'leakage_group_id':frozen.get('leakage_group_id') if frozen else None,
                          'coco_image_id':row.get('coco_image_id'),
                          'segmentation_export_available':row.get('coco_image_id') is not None})
            unique[key]=label
    if set(membership)-set(unique):
        raise ValueError('input manifests do not cover frozen split images')
    rows=sorted(unique.values(),key=lambda r:(r['season_id'],r['image_id']))
    if not rows:
        raise ValueError('no image records to label')
    reviewed=[]
    if review_manifest:
        reviews=json.loads(Path(review_manifest).read_text(encoding='utf-8'))['records']
        for record in reviews:
            label=unique[(record['season_id'],record['image_id'])]
            if label['split_role'] != record['split_role'] or label['source_sha256'] != record['image_sha256']:
                raise ValueError('reviewed instance and age label identity differ')
            reviewed.append({'review_id':record['review_id'],'image_id':record['image_id'],
                             'season_id':record['season_id'],'polygon_annotation_id':record['polygon_annotation_id'],
                             'observed_stage':record['observed_stage'],
                             **{k:label[k] for k in ('age_basis','day_origin','ground_truth_age_days','elapsed_days_after_transplant','split_role')},
                             'age_prediction_days':None})
    by_season={}
    for key, season in cfg['seasons'].items():
        subset=[r for r in rows if r['season_id']==key]
        if not subset:
            continue
        start=date.fromisoformat(season['transplant_date'])
        by_season[key]={'image_count':len(subset),'capture_date_min':min(r['capture_date'] for r in subset),
                        'capture_date_max':max(r['capture_date'] for r in subset),
                        'age_min':min(r['ground_truth_age_days'] for r in subset),'age_max':max(r['ground_truth_age_days'] for r in subset),
                        'split_counts':dict(Counter(r['split_role'] for r in subset)),
                        'events':[{**event,'ground_truth_age_days':(date.fromisoformat(event['date'])-start).days+cfg['day_origin']} for event in season.get('events',[])]}
    report={'schema_version':'1.0','image_count':len(rows),'matching_copies_merged':merges,
            'age_basis':'DAT','day_origin':cfg['day_origin'],'seasons':by_season,
            'reviewed_instances_linked':len(reviewed),'split_counts':dict(Counter(r['split_role'] for r in rows)),
            'config_sha256':digest(Path(config_path)),'split_sha256':digest(Path(split_path)),
            'source_manifest_sha256':[digest(Path(p)) for p in manifests],
            'original_manifests_modified':False,'stage_labels_modified':False,
            'second_season_model_evaluated':False,'age_model_trained':False,'age_predictions_created':False,
            'meaning':'Chronological transplant day index, not inferred physiological age or an individual growth stage.'}
    out.mkdir(parents=True)
    write_json(out/'age-labels.json',{'schema_version':'1.0','age_basis':'DAT','day_origin':cfg['day_origin'],
                                     'config_sha256':report['config_sha256'],'records':rows})
    with (out/'age-labels.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(out/'reviewed-instance-age-labels.json',{'schema_version':'1.0','records':reviewed})
    write_json(out/'audit.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--manifest',action='append',required=True)
    p.add_argument('--split',required=True)
    p.add_argument('--out-dir',required=True)
    p.add_argument('--review-manifest')
    args=p.parse_args()
    try:
        print(json.dumps(build(args.config,args.manifest,args.split,args.out_dir,args.review_manifest),ensure_ascii=False))
    except (ValueError,KeyError,OSError) as exc:
        p.exit(2,f'Age preparation stopped: {exc}\n')


if __name__=='__main__':
    main()

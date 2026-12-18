"""Audit frozen exclusions and propose age-only development splits from metadata."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import date
from itertools import product
from pathlib import Path

from .age import label_row
from .data import digest, split, write_json

ROLES = ('train','val','test','excluded')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def identity(row):
    return row['season_id'],row['image_id']


def exclusion_reason(row,policy):
    if row['leakage_group_id'] in policy.get('excluded_groups',[]):
        return 'buffer_group'
    if row['season_id'] != policy['train_season']:
        raise ValueError('unexpected excluded season')
    if row['leakage_group_id'] in policy['validation_groups']:
        if row['capture_date'] in policy['validation_dates']:
            raise ValueError('validation photo incorrectly marked excluded')
        return 'validation_group_other_date'
    d = date.fromisoformat(row['capture_date'])
    if any(abs((d-date.fromisoformat(v)).days) <= policy['gap_days'] for v in policy['validation_dates']):
        return 'train_group_date_gap'
    raise ValueError('excluded photo does not follow frozen policy')


def age_bin(day):
    # Chronological coverage bands, never biological VG/HI/HE labels.
    return 'up_to_21' if day <= 21 else '22_to_28' if day <= 28 else '29_and_later'


def profile(rows,ages):
    days = Counter(ages[identity(r)] for r in rows)
    return {'photo_count':len(rows),'group_count':len({r['leakage_group_id'] for r in rows}),
            'camera_counts':dict(Counter(r.get('camera_id','unknown') for r in rows)),
            'day_counts':dict(sorted(days.items())),
            'age_bin_counts':dict(Counter(age_bin(ages[identity(r)]) for r in rows))}


def upstream_conflicts(upstream_train,candidate):
    policy = candidate['policy']
    val_ids = {identity(r) for r in candidate['val']}
    val_groups = {r['leakage_group_id'] for r in candidate['val']}
    val_dates = [date.fromisoformat(v) for v in policy['validation_dates']]
    exact = [r for r in upstream_train if identity(r) in val_ids]
    groups = [r for r in upstream_train if r['leakage_group_id'] in val_groups]
    dates = [r for r in upstream_train if any(abs((date.fromisoformat(r['capture_date'])-d).days) <= policy['gap_days'] for d in val_dates)]
    return {'upstream_training_photos_matching_validation_ids':len(exact),
            'upstream_training_photos_matching_validation_groups':len(groups),
            'upstream_training_photos_inside_validation_date_gap':len(dates),
            'upstream_conflicting_dates':sorted({r['capture_date'] for r in dates}),
            'strict_group_date_transfer_compatible':not (exact or groups or dates)}


def propose(manifests,frozen,ages):
    policy = frozen['policy']
    first = [r for m in manifests for r in m['images'] if r['season_id']==policy['train_season']]
    val_groups = set(policy['validation_groups'])-set(policy.get('excluded_groups',[]))
    choices = {k:set() for k in ('up_to_21','22_to_28','29_and_later')}
    for r in first:
        if r['leakage_group_id'] in val_groups:
            choices[age_bin(ages[identity(r)])].add(r['capture_date'])
    candidates = []
    for dates in product(*(sorted(choices[k]) for k in choices)):
        new_policy = {**policy,'validation_dates':list(dates)}
        try:
            candidate = split(manifests,{'split':new_policy})
        except ValueError as exc:
            # The legacy converter also requires all three export-period categories.
            # This is compatibility with that converter, not verified stage coverage.
            if 'missing stages' in str(exc) or 'empty ' in str(exc):
                continue
            raise
        profiles = {role:profile(candidate[role],ages) for role in ('train','val')}
        lo = min(ages[identity(r)] for r in candidate['train'])
        hi = max(ages[identity(r)] for r in candidate['train'])
        outside = sum(not lo <= ages[identity(r)] <= hi for r in candidate['val'])
        train_bins,val_bins = profiles['train']['age_bin_counts'],profiles['val']['age_bin_counts']
        minimum = min(val_bins.get(k,0) for k in choices)
        if minimum < 2 or any(train_bins.get(k,0)==0 for k in choices):
            continue
        score = (train_bins.get('up_to_21',0),minimum,len(candidate['train']),len(candidate['val']))
        conflicts = upstream_conflicts(frozen['train'],candidate)
        candidates.append({'validation_dates':list(dates),'score':list(score),'profiles':profiles,
                           'upstream_conflicts':conflicts,'training_age_range':[lo,hi],
                           'validation_photos_outside_training_age_range':outside})
    candidates.sort(key=lambda c:(tuple(-n for n in c['score']),c['validation_dates']))
    if not candidates:
        raise ValueError('no viable metadata-only draft; preserve original split')
    selected = candidates[0]
    draft = split(manifests,{'split':{**policy,'validation_dates':selected['validation_dates']}})
    draft['status'] = 'draft_only_not_active_no_training_review'
    draft['purpose'] = 'age_regression_development_only; not a new independent benchmark'
    draft['requires_new_encoder_training'] = not selected['upstream_conflicts']['strict_group_date_transfer_compatible']
    draft['camera_overlap_reviewed'] = False
    draft['near_duplicate_reviewed'] = False
    draft['selection'] = {'inputs':'metadata and chronological target coverage only; no model predictions',
                          'age_bins':'<=21 / 22..28 / >=29 DAT; not VG/HI/HE',
                          'ranking':'maximize early training photos, min validation count per bin, total training, total validation',
                          'minimum_validation_photos_per_bin':2,
                          'export_period_category_check':'legacy converter constraint, not human stage verification',
                          'metadata_draft_only':True}
    return draft,candidates


def season_only_plan(manifests,frozen):
    """With unavailable plant identities, do not invent within-season independence."""
    policy = frozen['policy']
    train_season,test_season = policy['train_season'],policy['external_test_season']
    if train_season == test_season:
        raise ValueError('distinct crop seasons required')
    result = {'train':[],'val':[],'test':[],'excluded':[]}
    seen = set()
    for manifest in manifests:
        for row in manifest['images']:
            if identity(row) in seen:
                raise ValueError('duplicate season/photo identity')
            seen.add(identity(row))
            role = 'train' if row['season_id']==train_season else 'test' if row['season_id']==test_season else None
            if role is None:
                raise ValueError('unexpected season')
            result[role].append(row)
    if not result['train'] or not result['test']:
        raise ValueError('both seasons required')
    if {r['sha256'] for r in result['train']} & {r['sha256'] for r in result['test']}:
        raise ValueError('same photo hash in both seasons')
    result.update(schema_version='1.0',protocol_type='cross_season_train_only',
                  status='data_plan_ready_for_train_only_adapter',
                  physical_tray_mapping_available=False,within_season_independent_validation=False,
                  selection='predeclared training recipe; no validation checkpoint selection and no test tuning',
                  test_pixels_used=False,model_trained=False,
                  parent_split_sha256=None,
                  warning='bed IDs are not confirmed persistent physical tray/plant IDs. All first-season records are development/training; no new within-season independent score. Human stage roles and original files unchanged.')
    return result


def build(config_path):
    cfg = read(config_path)
    out = Path(cfg['out_dir'])
    if out.exists():
        raise ValueError('preserve previous audit outputs')
    dataset = read(cfg['dataset_config'])
    frozen_path = Path(dataset['split_file'])
    frozen = read(frozen_path)
    manifests = [read(s['manifest']) for s in dataset['datasets']]
    recomputed = split(manifests,{'split':frozen['policy']})
    if any(recomputed[k] != frozen[k] for k in ROLES):
        raise ValueError('source manifest and frozen split differ')
    labels = read(cfg['age_labels'])
    age_cfg = read(cfg['age_config'])
    if labels['config_sha256'] != digest(Path(cfg['age_config'])):
        raise ValueError('age confirmation changed')
    label_index = {identity(r):r for r in labels['records']}
    if len(label_index) != len(labels['records']):
        raise ValueError('duplicate age identity')
    ages = {}
    for role in ROLES:
        for row in frozen[role]:
            target = label_index[identity(row)]
            expected = label_row(row,age_cfg)
            if target['split_role'] != role or any(target.get(k)!=v for k,v in expected.items()):
                raise ValueError('age labels differ from frozen identity, role or confirmed date')
            ages[identity(row)] = target['ground_truth_age_days']
    lineage = []
    for card_path in cfg['encoder_model_cards']:
        card = read(card_path)
        if card.get('split_sha256') != digest(frozen_path):
            raise ValueError('upstream checkpoint split differs; supply complete verified lineage')
        lineage.append({'model_version':card['model_version'],'split_sha256':card['split_sha256'],
                        'weights_sha256':card['weights_sha256'],'card_sha256':digest(Path(card_path))})
    if not lineage:
        raise ValueError('upstream training lineage is required for split-change audit')
    excluded = []
    for row in frozen['excluded']:
        excluded.append({'image_id':row['image_id'],'season_id':row['season_id'],
                         'capture_date':row['capture_date'],'ground_truth_age_days':ages[identity(row)],
                         'leakage_group_id':row['leakage_group_id'],'camera_id':row.get('camera_id'),
                         'reason':exclusion_reason(row,frozen['policy'])})
    draft,candidates = propose(manifests,frozen,ages)
    old_roles = {identity(r):role for role in ROLES for r in frozen[role]}
    transitions = Counter(f'{old_roles[identity(r)]}->{role}' for role in ROLES for r in draft[role])
    report = {'schema_version':'1.0','frozen_split_sha256':digest(frozen_path),
              'age_labels_sha256':digest(Path(cfg['age_labels'])),
              'source_manifest_sha256':[digest(Path(s['manifest'])) for s in dataset['datasets']],
              'baseline':{role:profile(frozen[role],ages) for role in ROLES},
              'excluded_reason_counts':dict(Counter(r['reason'] for r in excluded)),
              'early_excluded_reason_counts':dict(Counter(r['reason'] for r in excluded if r['ground_truth_age_days']<=21)),
              'draft':{role:profile(draft[role],ages) for role in ROLES},
              'draft_validation_dates':draft['policy']['validation_dates'],
              'draft_transitions':dict(transitions),'candidate_count':len(candidates),
              'selected_upstream_conflicts':candidates[0]['upstream_conflicts'],
              'encoder_lineage':lineage,
              'transfer_compatible_candidates':sum(c['upstream_conflicts']['strict_group_date_transfer_compatible'] for c in candidates),
              'best_transfer_compatible':next((c for c in candidates if c['upstream_conflicts']['strict_group_date_transfer_compatible']),None),
              'second_season_pixels_opened':False,'model_trained':False,'split_activated':False,
              'human_stage_roles_modified':False,
              'limits':'Counts are not unique plants. New validation dates can invalidate old encoders. Camera overlap, near duplicates and polygon identity remain unverified.'}
    out.mkdir(parents=True)
    write_json(out/'audit.json',report)
    write_json(out/'candidate-summaries.json',{'candidates':candidates})
    write_json(out/'age-split-v002.draft.json',draft)
    interpolation = next((c for c in candidates if c['validation_photos_outside_training_age_range']==0),None)
    if interpolation:
        alternative = split(manifests,{'split':{**frozen['policy'],'validation_dates':interpolation['validation_dates']}})
        alternative.update(status='draft_only_not_active_no_training_review',purpose='age_development_interpolation_comparison',
                           requires_new_encoder_training=not interpolation['upstream_conflicts']['strict_group_date_transfer_compatible'],
                           camera_overlap_reviewed=False,near_duplicate_reviewed=False)
        write_json(out/'age-split-interpolation.draft.json',alternative)
    report['selected_training_age_range'] = candidates[0]['training_age_range']
    report['selected_validation_photos_outside_training_age_range'] = candidates[0]['validation_photos_outside_training_age_range']
    report['interpolation_alternative'] = interpolation
    write_json(out/'audit.json',report)
    with (out/'excluded-reasons.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(excluded[0]) if excluded else ['image_id','reason'])
        writer.writeheader();writer.writerows(excluded)
    return report


def visual_audit(config_path):
    """Screen first-season nearest views; this cannot certify plant disjointness."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from .data import inside
    cfg = read(config_path)
    out = Path(cfg['out_dir'])
    if not (out/'audit.json').exists() or (out/'visual-audit.json').exists():
        raise ValueError('metadata audit required; preserve existing visual report')
    dataset = read(cfg['dataset_config'])
    frozen = read(dataset['split_file'])
    first_spec = next(s for s in dataset['datasets'] if s['season_id']==frozen['policy']['train_season'])
    rows = read(first_spec['manifest'])['images']
    ages = {identity(r):r['ground_truth_age_days'] for r in read(cfg['age_labels'])['records']}
    fingerprints = {}
    for n,row in enumerate(rows):
        path = inside(first_spec['root'],row['relative_path'])
        if digest(path) != row['sha256']:
            raise ValueError('source image changed')
        with Image.open(path) as image:
            pixels = np.asarray(image.convert('L').resize((17,16),Image.Resampling.BILINEAR))
            bits = np.packbits(pixels[:,1:] > pixels[:,:-1]).tobytes()
            fingerprints[row['image_id']] = int.from_bytes(bits,'big')
        if (n+1)%100==0 or n+1==len(rows):
            print(json.dumps({'first_season_visual_screen_done':n+1,'total':len(rows)}),flush=True)
    vg,bg = set(frozen['policy']['validation_groups']),set(frozen['policy']['excluded_groups'])
    pairs = []
    for val in rows:
        if val['leakage_group_id'] not in vg:
            continue
        training = [r for r in rows if r['leakage_group_id'] not in vg|bg and r['capture_date']==val['capture_date']]
        if not training:
            continue
        ranked = sorted(training,key=lambda r:((fingerprints[r['image_id']]^fingerprints[val['image_id']]).bit_count(),r['image_id']))
        train = ranked[0]
        pairs.append({'validation_group_image_id':val['image_id'],'train_group_image_id':train['image_id'],
                      'validation_group':val['leakage_group_id'],'train_group':train['leakage_group_id'],
                      'capture_date':val['capture_date'],'ground_truth_age_days':ages[identity(val)],
                      'dhash256_distance':(fingerprints[train['image_id']]^fingerprints[val['image_id']]).bit_count(),
                      'same_camera':val.get('camera_id')==train.get('camera_id'),
                      'human_overlap_judgment':None})
    pairs.sort(key=lambda r:(r['dhash256_distance'],r['validation_group_image_id']))
    selected = []
    for band in ('up_to_21','22_to_28','29_and_later'):
        groups = set()
        for pair in pairs:
            if age_bin(pair['ground_truth_age_days'])==band and pair['validation_group'] not in groups:
                selected.append(pair);groups.add(pair['validation_group'])
                if len(groups)==4:
                    break
    by_id = {r['image_id']:r for r in rows}
    sheet = Image.new('RGB',(1600,330*((len(selected)+1)//2)),(245,247,242))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
    for n,pair in enumerate(selected):
        x,y = (n%2)*800,(n//2)*330
        draw.text((x+8,y+2),f"Pair {n+1} | DAT {pair['ground_truth_age_days']} | dHash {pair['dhash256_distance']}/256 | overlap unverified",fill=(20,45,32),font=font)
        for k,field in enumerate(('train_group_image_id','validation_group_image_id')):
            row = by_id[pair[field]]
            with Image.open(inside(first_spec['root'],row['relative_path'])) as original:
                image = original.convert('RGB');image.thumbnail((388,282))
            sheet.paste(image,(x+6+k*400,y+44))
            draw.text((x+7+k*400,y+24),row['image_id'],fill=(20,45,32),font=font)
    sheet.save(out/'view-neighbors.jpg',quality=92)
    result = {'first_season_images_checked':len(rows),'exact_sha256_duplicates':len(rows)-len({r['sha256'] for r in rows}),
              'second_season_pixels_opened':False,'algorithm':'256-bit grayscale dHash; closest same-date cross-group view',
              'pairs_screened':len(pairs),'contact_sheet_pair_count':len(selected),'contact_sheet_pairs':selected,
              'all_nearest_pairs':pairs,'camera_overlap_reviewed':False,'near_duplicate_reviewed':False,
              'limits':'Image-level similarity only. Growth, translation, rotation and lighting can hide shared plants; similar layouts can be false positives. No auto group merge or exclusion approval.'}
    write_json(out/'visual-audit.json',result)
    return {k:v for k,v in result.items() if k not in ('all_nearest_pairs','contact_sheet_pairs')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--visual',action='store_true')
    args = p.parse_args()
    if args.visual:
        print(json.dumps(visual_audit(args.config),ensure_ascii=False));return
    report = build(args.config)
    print(json.dumps({k:report[k] for k in ('excluded_reason_counts','draft_validation_dates','candidate_count',
                                          'selected_upstream_conflicts','transfer_compatible_candidates')},ensure_ascii=False))
    print(json.dumps({'baseline_train':report['baseline']['train'],'draft_train':report['draft']['train'],
                      'draft_val':report['draft']['val']},ensure_ascii=False))


if __name__ == '__main__':
    main()

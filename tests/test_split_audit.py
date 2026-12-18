import copy
import unittest

from lettuce_ai.age_model import require_encoder_split
from lettuce_ai.split_audit import age_bin, exclusion_reason, profile, propose, season_only_plan, upstream_conflicts


class SplitAuditTests(unittest.TestCase):
    def policy(self):
        return {'train_season':'1st','external_test_season':'2nd','validation_groups':['v'],
                'excluded_groups':['buffer'],'validation_dates':['2025-01-10'],'gap_days':2,
                'pilot':True,'group_identity_confirmed':True}

    def row(self,name,day,group='t',season='1st'):
        return {'image_id':name,'season_id':season,'leakage_group_id':group,'capture_date':day,
                'sha256':name,'annotation_complete':False,'pilot_annotation_included':True,
                'stage_counts':{'VG':1,'HI':1,'HE':1},'camera_id':'cam0'}

    def test_exclusion_reasons_are_disjoint_and_invalid_rows_rejected(self):
        policy = self.policy()
        self.assertEqual(exclusion_reason(self.row('a','2025-01-10','buffer'),policy),'buffer_group')
        self.assertEqual(exclusion_reason(self.row('b','2025-01-01','v'),policy),'validation_group_other_date')
        self.assertEqual(exclusion_reason(self.row('c','2025-01-08'),policy),'train_group_date_gap')
        with self.assertRaises(ValueError):
            exclusion_reason(self.row('d','2025-01-10','v'),policy)
        with self.assertRaises(ValueError):
            exclusion_reason(self.row('e','2025-01-01'),policy)

    def test_upstream_date_exposure_matters_without_shared_groups_or_photos(self):
        policy = self.policy()
        candidate = {'policy':policy,'val':[self.row('val','2025-01-10','v')]}
        result = upstream_conflicts([self.row('train','2025-01-08')],candidate)
        self.assertEqual(result['upstream_training_photos_matching_validation_ids'],0)
        self.assertEqual(result['upstream_training_photos_matching_validation_groups'],0)
        self.assertEqual(result['upstream_training_photos_inside_validation_date_gap'],1)
        self.assertFalse(result['strict_group_date_transfer_compatible'])
        self.assertTrue(upstream_conflicts([self.row('far','2025-01-07')],candidate)['strict_group_date_transfer_compatible'])

    def test_photo_and_group_conflicts_also_block_transfer(self):
        row = self.row('val','2025-01-10','v')
        result = upstream_conflicts([row],{'policy':self.policy(),'val':[row]})
        self.assertEqual(result['upstream_training_photos_matching_validation_ids'],1)
        self.assertEqual(result['upstream_training_photos_matching_validation_groups'],1)

    def test_missing_or_changed_encoder_lineage_blocks_training(self):
        require_encoder_split({'split_sha256':'frozen'},'frozen')
        for card in ({},{'split_sha256':'old'}):
            with self.assertRaisesRegex(ValueError,'encoder training split'):
                require_encoder_split(card,'new')

    def test_chronological_bins_and_counts_do_not_make_stage_labels(self):
        rows = [self.row('a','2025-01-01'),self.row('b','2025-01-02')]
        ages = {('1st','a'):21,('1st','b'):22}
        result = profile(rows,ages)
        self.assertEqual(result['photo_count'],2)
        self.assertEqual(result['group_count'],1)
        self.assertEqual(result['age_bin_counts'],{'up_to_21':1,'22_to_28':1})
        self.assertEqual(age_bin(29),'29_and_later')
        self.assertNotIn('stage',result)

    def test_proposals_preserve_input_roles_and_second_season_and_use_no_predictions(self):
        rows,ages = [],{}
        for day,age in [('2025-01-01',15),('2025-01-10',24),('2025-01-20',34)]:
            for n in range(2):
                row = self.row(f'val-{age}-{n}',day,'v')
                rows.append(row);ages[('1st',row['image_id'])]=age
        for day,age in [('2025-01-05',19),('2025-01-14',28),('2025-01-24',38)]:
            row = self.row(f'train-{age}',day)
            rows.append(row);ages[('1st',row['image_id'])]=age
        external = self.row('test','2026-01-01','external','2nd')
        ages[('2nd','test')]=10
        upstream = self.row('upstream-init','2025-01-02')
        rows.append(upstream);ages[('1st','upstream-init')]=16
        manifests = [{'images':rows},{'images':[external]}]
        frozen = {'policy':self.policy(),'train':[upstream]}
        before = copy.deepcopy(manifests)
        draft,candidates = propose(manifests,frozen,ages)
        self.assertEqual(manifests,before)
        self.assertEqual(draft['test'],[external])
        self.assertIn('draft_only',draft['status'])
        self.assertFalse(draft['camera_overlap_reviewed'])
        self.assertEqual(candidates[0]['validation_photos_outside_training_age_range'],2)
        self.assertTrue(draft['requires_new_encoder_training'])

    def test_season_only_plan_has_no_invented_validation_or_identity_claim(self):
        first = self.row('a','2025-01-01')
        second = self.row('b','2026-01-01','t','2nd')
        plan = season_only_plan([{'images':[first]},{'images':[second]}],{'policy':self.policy()})
        self.assertEqual(plan['train'],[first]);self.assertEqual(plan['test'],[second])
        self.assertEqual(plan['val'],[])
        self.assertFalse(plan['within_season_independent_validation'])
        self.assertFalse(plan['physical_tray_mapping_available'])
        self.assertFalse(plan['test_pixels_used'])
        second['sha256']='a'
        with self.assertRaisesRegex(ValueError,'hash'):
            season_only_plan([{'images':[first]},{'images':[second]}],{'policy':self.policy()})

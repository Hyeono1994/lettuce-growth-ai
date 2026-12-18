import copy
import unittest

from lettuce_ai.review_batch import select_candidates


class BatchSelectionTests(unittest.TestCase):
    def setUp(self):
        self.split = {'train': [], 'val': []}
        self.coco = {'images': [], 'annotations': []}
        for role in ['train', 'val']:
            for period in ['VG', 'HI', 'HE']:
                n = len(self.coco['images']) + 1
                path = f'images/synthetic{n}.jpg'
                self.coco['images'].append({'id': n, 'file_name': path, 'width': 512, 'height': 512})
                self.split[role].append({'season_id': '1st', 'image_id': f'synthetic{n}', 'coco_image_id': n,
                                         'relative_path': path, 'sha256': '0'*64,
                                         'leakage_group_id': f'{role}:{n}', 'stage_counts': {period: 3}})
                for k in range(3):
                    self.coco['annotations'].append({'id': n*10+k, 'image_id': n, 'bbox': [10,10,120,120], 'area': 10000})
        self.previous = {'records': [{'season_id': '1st', 'image_id': 'synthetic1', 'coco_image_id': 1,
                                     'polygon_annotation_id': 10, 'review_id': 'review_001', 'split_role': 'train'}]}

    def select(self, **kwargs):
        return select_candidates(self.split, self.coco, self.previous, {'train': 1, 'val': 1}, **kwargs)

    def test_new_identity_frozen_roles_and_blank_truth(self):
        rows = self.select()
        self.assertEqual(rows, self.select())
        self.assertEqual(len(rows), 6)
        self.assertEqual({r['review_id'] for r in rows}, {f'review_{n:03d}' for n in range(31,37)})
        self.assertNotIn(10, [r['polygon_annotation_id'] for r in rows])
        self.assertTrue(all(r['observed_stage'] == '' and r['review_status'] == 'pending' for r in rows))
        for row in rows:
            self.assertIn(row['coco_image_id'], {r['coco_image_id'] for r in self.split[row['split_role']]})

    def test_second_season_and_overlapping_groups_rejected(self):
        self.split['val'][0]['season_id'] = '2nd'
        with self.assertRaisesRegex(ValueError, 'second season'):
            self.select()
        self.split['val'][0]['season_id'] = '1st'
        self.split['val'][0]['leakage_group_id'] = self.split['train'][0]['leakage_group_id']
        with self.assertRaisesRegex(ValueError, 'groups overlap'):
            self.select()

    def test_split_identity_previous_role_and_id_collisions_rejected(self):
        self.previous['records'][0]['split_role'] = 'val'
        with self.assertRaisesRegex(ValueError, 'previous role'):
            self.select()
        self.previous['records'][0]['split_role'] = 'train'
        with self.assertRaisesRegex(ValueError, 'collides'):
            self.select(id_start=1)
        self.coco['images'][0]['file_name'] = 'different.jpg'
        with self.assertRaisesRegex(ValueError, 'path mismatch'):
            self.select()

    def test_insufficient_eligible_examples_fail_without_repeating(self):
        for ann in self.coco['annotations']:
            if ann['image_id'] == 2:
                ann['bbox'] = [0,0,120,120]
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            self.select()

    def test_duplicate_annotation_and_split_images_rejected(self):
        self.coco['annotations'].append(copy.deepcopy(self.coco['annotations'][0]))
        with self.assertRaisesRegex(ValueError, 'duplicate polygon'):
            self.select()
        self.coco['annotations'].pop()
        self.split['val'][0] = copy.deepcopy(self.split['train'][0])
        with self.assertRaisesRegex(ValueError, 'overlapping split'):
            self.select()

    def test_nonpositive_counts_rejected(self):
        with self.assertRaises(ValueError):
            select_candidates(self.split, self.coco, self.previous, {'train': 0})

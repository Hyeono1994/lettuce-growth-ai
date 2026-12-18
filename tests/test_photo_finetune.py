import unittest

import numpy as np
from PIL import Image, ImageEnhance

from lettuce_ai.age_model import make_encoder, ridge_predict
from lettuce_ai.photo_finetune import (NEUTRAL, chosen_views, crop_pair, date_weights,
                                       illuminate, local_rng, make_tail, weighted_objective)
from lettuce_ai.stage import masked_crop


class PhotoFineTuneTests(unittest.TestCase):
    def test_fast_crop_is_pixel_identical_at_center_and_image_edges(self):
        image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (90, 110, 3), dtype=np.uint8))
        for box in ([0, 0, 35, 30], [30, 20, 80, 70], [80, 70, 110, 90], [5.2, 6.5, 35.8, 40.3]):
            mask = np.zeros((90, 110), bool)
            mask[max(0, int(box[1])):int(box[3]), int(box[0]):int(box[2])] = True
            crop, foreground = crop_pair(image, mask, box)
            np.testing.assert_array_equal(np.array(crop), np.array(masked_crop(image, mask, box)))
            self.assertEqual(foreground.shape, (crop.height, crop.width))
        with self.assertRaises(ValueError): crop_pair(image, np.zeros((3, 4), bool), [0, 0, 2, 2])

    def test_illumination_is_repeatable_and_neutral_background_and_source_survive(self):
        pixels = np.full((50, 60, 3), [120, 150, 90], dtype=np.uint8)
        foreground = np.zeros((50, 60), bool); foreground[5:45, 10:50] = True
        pixels[~foreground] = NEUTRAL
        original = Image.fromarray(pixels)
        for view in (0, 1, 2):
            a = np.array(illuminate(original, foreground, 44, 'synthetic', 7, view))
            b = np.array(illuminate(original, foreground, 44, 'synthetic', 7, view))
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a[~foreground], np.broadcast_to(NEUTRAL, a[~foreground].shape))
            np.testing.assert_array_equal(np.array(original), pixels)
            if view == 0: np.testing.assert_array_equal(a, pixels)
        rng = local_rng(44, 'synthetic', 2)
        no_shadow = ImageEnhance.Brightness(original).enhance(float(rng.uniform(.75, 1.25)))
        no_shadow = np.array(ImageEnhance.Contrast(no_shadow).enhance(float(rng.uniform(.85, 1.15))))
        shadow = np.array(illuminate(original, foreground, 44, 'synthetic', 7, 2))
        self.assertTrue(np.all(shadow[foreground] <= no_shadow[foreground]))
        self.assertTrue(np.any(shadow[foreground] < no_shadow[foreground]))

    def test_each_photo_cycles_three_views_without_using_truth(self):
        ids = ['synthetic_a', 'synthetic_b']
        views = np.stack([chosen_views(44, epoch, ids, True) for epoch in range(12)])
        for i in range(2): self.assertEqual(np.bincount(views[:, i]).tolist(), [4, 4, 4])
        np.testing.assert_array_equal(chosen_views(44, 2, ids, False), [0, 0])

    def test_date_weights_and_ridge_loss_match_photo_objective(self):
        import torch
        weights = date_weights([{'capture_date': 'a'}, {'capture_date': 'b'}, {'capture_date': 'b'}])
        self.assertEqual(weights[0], weights[1]+weights[2])
        p, y = torch.tensor([11., 18.], dtype=torch.float64), torch.tensor([10., 20.], dtype=torch.float64)
        loss = weighted_objective(p, y, torch.tensor([2., .5]), torch.tensor([3., 4.]), 100)
        self.assertAlmostEqual(float(loss), 2.+2.5)

    def test_tail_warm_start_gradient_flow_and_frozen_BN(self):
        import torch
        torch.set_num_threads(2)
        encoder = make_encoder()
        state = {'encoder': encoder.state_dict(), 'projection': torch.randn(2048, 128, dtype=torch.float64)/np.sqrt(2048),
                 'mean': torch.zeros(132, dtype=torch.float64), 'scale': torch.ones(132, dtype=torch.float64),
                 'coef': torch.full((132,), .01, dtype=torch.float64), 'target_mean': torch.tensor(20., dtype=torch.float64)}
        model = make_tail(state, True).eval()
        x = np.random.default_rng(8).normal(size=(3, 132))
        expected = ridge_predict(x, {k: state[k].numpy() for k in ('mean', 'scale', 'coef', 'target_mean')})
        np.testing.assert_allclose(model.from_features(torch.from_numpy(x)).detach().numpy(), expected, rtol=0, atol=1e-12)
        before = {k: v.clone() for k, v in model.layer4.named_buffers()}
        prediction = model(torch.randn(1, 4, 1024, 14, 14), torch.zeros(1, 4, 4, dtype=torch.float64))
        (prediction-30).square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.layer4.parameters()))
        self.assertIsNotNone(model.head.weight.grad)
        for k, v in model.layer4.named_buffers(): self.assertTrue(torch.equal(v, before[k]))
        fixed = make_tail(state, False)
        self.assertTrue(all(not p.requires_grad for p in fixed.layer4.parameters()))

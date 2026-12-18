import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lettuce_ai.data import write_json
from lettuce_ai.training_data import decode_rle, load_bundle, rle_statistics
from lettuce_ai.yolo_prepare import roi_rle
from test_training import synthetic_bundle


class RoiRleTests(unittest.TestCase):
    def test_full_image_rle_matches_canvas_at_edges_and_internal_roi(self):
        for points in ([[0, 0], [1, 0], [0, 1]], [[0.2, 0.3], [0.8, 0.4], [0.5, 0.9]],
                       [[0.95, 0.95], [1, 0.95], [1, 1]]):
            width, height = 20, 10
            rle, area, bbox = roi_rle(points, width, height)
            expected = Image.new("L", (width, height))
            xy = np.clip(np.floor(np.array(points) * [width, height]).astype(int), [0, 0], [width-1, height-1])
            ImageDraw.Draw(expected).polygon([tuple(p) for p in xy], fill=1)
            decoded = decode_rle(rle, width, height)
            self.assertTrue(np.array_equal(np.asarray(expected), decoded))
            self.assertEqual(area, int(decoded.sum()))
            self.assertGreaterEqual(bbox[2], 1)
            box, fast_area = rle_statistics(rle, width, height)
            self.assertEqual(fast_area, area)
            self.assertEqual(box, [bbox[0], bbox[1], bbox[0]+bbox[2], bbox[1]+bbox[3]])


class PilotGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = synthetic_bundle(self.root)

    def test_pilot_only_manifest_is_blocked_for_formal_run(self):
        manifest = self.root / "1st/manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["pilot_only"] = True
        write_json(manifest, data)
        with self.assertRaisesRegex(ValueError, "pilot-only"):
            load_bundle(self.config)

    def test_pending_review_only_allowed_as_explicit_authorized_pilot(self):
        config = json.loads(self.config.read_text(encoding="utf-8"))
        config["experiment_kind"] = "pilot"
        write_json(self.config, config)
        review_file = self.root / "split-review.json"
        review = json.loads(review_file.read_text(encoding="utf-8"))
        review.update({"near_duplicate_reviewed": False, "camera_overlap_reviewed": False, "pilot_authorized": True})
        write_json(review_file, review)
        load_bundle(self.config)
        review["pilot_authorized"] = False
        write_json(review_file, review)
        with self.assertRaisesRegex(ValueError, "review"):
            load_bundle(self.config)

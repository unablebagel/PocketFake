import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "learned extra (torch) not installed")
class PatchHeadTests(unittest.TestCase):
    def test_head_separates_shifted_features_and_round_trips(self):
        from genedittrace.learned.detector import PatchHead

        rng = np.random.default_rng(3)
        negatives = rng.normal(0, 1, (400, 12))
        positives = rng.normal(0, 1, (80, 12))
        positives[:, 4] += 3.0
        features = np.vstack([negatives, positives]).astype(np.float32)
        labels = np.r_[np.zeros(400), np.ones(80)]
        head = PatchHead.fit(features, labels)
        probabilities = head.predict(features)
        self.assertGreater(probabilities[400:].mean(), 0.8)
        self.assertLess(probabilities[:400].mean(), 0.2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.npz"
            head.save(path, metadata={"note": "test"})
            loaded = PatchHead.load(path)
        np.testing.assert_allclose(loaded.predict(features), probabilities, rtol=1e-5)
        self.assertEqual(loaded.metadata["note"], "test")

    def test_image_score_prefers_compact_region_over_scattered_noise(self):
        from genedittrace.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from genedittrace.learned.analysis import find_learned_regions
        from genedittrace.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from genedittrace.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from genedittrace.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)


if __name__ == "__main__":
    unittest.main()

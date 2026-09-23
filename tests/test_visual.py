import unittest

import numpy as np

from genedittrace.patches import generate_patches
from genedittrace.visual import visual_features


class VisualFeatureTests(unittest.TestCase):
    def test_distant_copied_patch_has_strong_duplicate_similarity(self):
        rng = np.random.default_rng(31)
        gray = rng.random((128, 128), dtype=np.float32)
        gray[96:128, 96:128] = gray[0:32, 0:32]
        rgb = np.repeat(gray[..., None], 3, axis=2)
        patches = generate_patches(128, 128, patch_size=32, stride=32)
        values = visual_features(rgb, gray, patches)
        source = next(item for patch, item in zip(patches, values) if patch.x == 0 and patch.y == 0)
        target = next(item for patch, item in zip(patches, values) if patch.x == 96 and patch.y == 96)
        self.assertGreater(source["duplicate_similarity"], 0.95)
        self.assertGreater(target["duplicate_similarity"], 0.95)
        self.assertEqual((target["duplicate_match_x"], target["duplicate_match_y"]), (16.0, 16.0))

    def test_soft_center_scores_above_uniform_texture(self):
        rng = np.random.default_rng(83)
        gray = np.clip(0.5 + rng.normal(0, 0.12, (96, 192)), 0, 1).astype(np.float32)
        gray[24:72, 24:72] = 0.5
        rgb = np.repeat(gray[..., None], 3, axis=2)
        patches = generate_patches(192, 96, patch_size=96, stride=96)
        values = visual_features(rgb, gray, patches)
        self.assertGreater(values[0]["softness_ratio"], values[1]["softness_ratio"] + 1.0)


if __name__ == "__main__":
    unittest.main()

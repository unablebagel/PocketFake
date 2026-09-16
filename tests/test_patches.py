import unittest

import numpy as np

from genedittrace.patches import generate_patches, rasterize_patch_scores


class PatchTests(unittest.TestCase):
    def test_patches_cover_entire_image(self):
        patches = generate_patches(173, 129, patch_size=64, stride=32)
        coverage = rasterize_patch_scores(patches, np.ones(len(patches)), (129, 173))
        self.assertTrue(np.allclose(coverage, 1.0))
        self.assertEqual(max(patch.x2 for patch in patches), 173)
        self.assertEqual(max(patch.y2 for patch in patches), 129)


if __name__ == "__main__":
    unittest.main()


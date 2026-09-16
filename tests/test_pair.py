import unittest

import numpy as np

from genedittrace.pair import align_original_to_edit, derive_reference_mask


class PairTests(unittest.TestCase):
    def test_crop_alignment_and_dominant_edit_mask(self):
        rng = np.random.default_rng(91)
        original = np.uint8(np.clip(120 + rng.normal(0, 8, (144, 128, 3)), 0, 255))
        edited = original[:136].copy()
        edited[45:105, 38:92] = 205
        aligned, alignment = align_original_to_edit(original, edited)
        mask, _, details = derive_reference_mask(aligned, edited)
        expected = np.zeros(mask.shape, dtype=bool)
        expected[45:105, 38:92] = True
        intersection = np.sum(mask & expected)
        union = np.sum(mask | expected)
        self.assertEqual(alignment["vertical_offset"], 0)
        self.assertGreater(intersection / union, 0.70)
        self.assertIsNotNone(details["mask_bbox"])


if __name__ == "__main__":
    unittest.main()

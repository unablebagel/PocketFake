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

    def test_mask_keeps_every_separate_edit(self):
        rng = np.random.default_rng(92)
        original = np.uint8(np.clip(120 + rng.normal(0, 8, (200, 240, 3)), 0, 255))
        edited = original.copy()
        edited[20:80, 20:90] = 205  # the larger removal
        edited[120:170, 160:210] = 30  # a second, separate removal
        mask, _, details = derive_reference_mask(original, edited)
        self.assertGreater(mask[20:80, 20:90].mean(), 0.9)
        self.assertGreater(mask[120:170, 160:210].mean(), 0.9)
        self.assertEqual(details["regions"], 2)

    def test_mask_leaves_out_weak_separate_changes(self):
        rng = np.random.default_rng(93)
        original = np.uint8(np.clip(120 + rng.normal(0, 3, (200, 240, 3)), 0, 255))
        edited = original.copy()
        edited[20:80, 20:90] = 205  # a removal
        edited[120:170, 160:210] = np.uint8(np.clip(original[120:170, 160:210].astype(int) + 15, 0, 255))  # re-blending
        mask, _, details = derive_reference_mask(original, edited)
        self.assertGreater(mask[20:80, 20:90].mean(), 0.9)
        self.assertLess(mask[120:170, 160:210].mean(), 0.1)
        self.assertEqual(details["regions"], 1)


if __name__ == "__main__":
    unittest.main()

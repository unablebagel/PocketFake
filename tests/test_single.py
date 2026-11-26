import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "learned extra (torch) not installed")
class PatchHeadTests(unittest.TestCase):
    def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

    def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
       
        self.assertEqual(original["verdict"], "no_provenance_markers")
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        
        
        self.assertEqual(original["verdict"], "no_provenance_markers")

if __name__ == "__main__":
    unittest.main()


import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "learned extra (torch) not installed")
class PatchHeadTests(unittest.TestCase):
    def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

    def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
       
        self.assertEqual(original["verdict"], "no_provenance_markers")
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        
        
        self.assertEqual(original["verdict"], "no_provenance_markers")

if __name__ == "__main__":
    unittest.main()


import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "learned extra (torch) not installed")
class PatchHeadTests(unittest.TestCase):
    def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

    def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")
        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
        self.assertEqual(original["verdict"], "no_provenance_markers")

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])

        def test_head_separates_shifted_features_and_round_trips(self):
        from pocketfake.learned.detector import PatchHead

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
        from pocketfake.learned.detector import image_score

        compact = np.full((60, 80), 0.05, dtype=np.float32)
        compact[20:26, 30:38] = 0.9
        scattered = np.full((60, 80), 0.05, dtype=np.float32)
        scattered.flat[np.random.default_rng(1).choice(scattered.size, 48, replace=False)] = 0.9
        self.assertGreater(image_score(compact), image_score(scattered) + 0.3)

    def test_regions_are_pixel_boxes_of_connected_patches(self):
        from pocketfake.learned.analysis import find_learned_regions
        from pocketfake.learned.features import PATCH

        grid = np.zeros((10, 10), dtype=np.float32)
        grid[2:4, 3:6] = 0.9
        grid[8, 8] = 0.95  # a single patch is below the minimum region size
        regions = find_learned_regions(grid, threshold=0.5)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox"], [3 * PATCH, 2 * PATCH, 6 * PATCH, 4 * PATCH])
        self.assertEqual(regions[0]["patch_count"], 6)

    def test_rank_is_uniform_and_order_preserving(self):
        from pocketfake.learned.analysis import _rank

        values = np.array([[0.3, 10.0], [-2.0, 0.31]])
        ranks = _rank(values)
        np.testing.assert_allclose(sorted(ranks.ravel()), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual(float(ranks[0, 1]), 1.0)
        self.assertEqual(float(ranks[1, 0]), 0.0)

    def test_patch_labels_ignore_blend_halo(self):
        from pocketfake.learned.features import PATCH, patch_labels

        alpha = np.zeros((4 * PATCH, 4 * PATCH), dtype=np.float32)
        alpha[:PATCH, :PATCH] = 1.0
        alpha[:PATCH, PATCH : 2 * PATCH] = 0.3
        labels = patch_labels(alpha)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], -1)
        self.assertEqual(labels[3, 3], 0)
        
    def _scan(self, data: bytes, name: str = "sample.jpg") -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return scan_provenance(path)

    def test_plain_jpeg_has_no_provenance_markers(self):
        result = self._scan(_jpeg())
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertFalse(result["xmp"]["present"])
        self.assertFalse(result["c2pa"]["present"])

    def test_apple_clean_up_xmp_declaration_is_detected(self):
        result = self._scan(_jpeg(xmp=APPLE_XMP.encode()))
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["xmp"]["credit"], "Apple Photos Generative Edit: Clean Up")
        self.assertEqual(result["xmp"]["digital_source_type"], "compositeWithTrainedAlgorithmicMedia")

    def test_iptc_credit_alone_still_identifies_clean_up(self):
        data = _insert_segment(_jpeg(), 0xED, _iptc_app13(b"Apple Photos Clean Up"))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertEqual(result["iptc"]["credit"], "Apple Photos Clean Up")
        self.assertFalse(result["xmp"]["present"])

    def test_c2pa_generative_action_is_reported_as_generic_declaration(self):
        manifest = (
            b"jumb\x00\x00jumdc2pa\x00c2pa.assertions c2pa.actions.v2 actionlc2pa.deleted"
            b"qdigitalSourceTypexShttp://cv.iptc.org/newscodes/digitalsourcetype/"
            b"compositeWithTrainedAlgorithmicMedia Google C2PA SDK for Android c2pa.signature"
        )
        data = _insert_segment(_jpeg(), 0xEB, b"JP\x00\x00\x00\x00\x00\x01" + manifest)
        result = self._scan(data)
        self.assertEqual(result["verdict"], "declared_generative_edit")
        self.assertTrue(result["c2pa"]["present"])
        self.assertIn("c2pa.deleted", result["c2pa"]["actions"])
        self.assertIn("Google", result["c2pa"]["signer_hints"])
        self.assertFalse(result["c2pa"]["signature_verified"])

    def test_render_with_stale_exif_dimensions_is_flagged_without_declaration(self):
        # Editors bake the orientation into the pixels when they render an edit but keep the
        # capture-time PixelXDimension/PixelYDimension, so the stored size is their transpose.
        data = _jpeg(size=(24, 40), exif=_apple_exif(orientation=1, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "undeclared_post_capture_render")
        self.assertTrue(result["apple"]["camera_exif"])
        self.assertEqual(result["structure"]["exif_dimension_check"], "transposed")

    def test_untouched_apple_capture_is_not_flagged(self):
        data = _jpeg(size=(40, 24), exif=_apple_exif(orientation=6, pixel_x=40, pixel_y=24))
        result = self._scan(data)
        self.assertEqual(result["verdict"], "no_provenance_markers")
        self.assertEqual(result["structure"]["exif_dimension_check"], "consistent")

    def test_non_image_bytes_are_still_scanned(self):
        # HEIC and other containers are scanned as raw bytes even when Pillow cannot decode them.
        result = self._scan(b"\x00\x00\x00\x18ftypheic" + APPLE_XMP.encode(), name="IMG_0001.HEIC")
        self.assertEqual(result["verdict"], "declared_apple_clean_up")
        self.assertIsNone(result["structure"]["exif_dimension_check"])

    @unittest.skipUnless((REPOSITORY / "dataset/apple/case_B001/edited.JPG").is_file(), "dataset missing")
    def test_real_apple_clean_up_export(self):
        edited = scan_provenance(REPOSITORY / "dataset/apple/case_B001/edited.JPG")
        original = scan_provenance(REPOSITORY / "dataset/apple/case_B001/original.JPG")
        self.assertEqual(edited["verdict"], "declared_apple_clean_up")
        self.assertEqual(edited["structure"]["exif_dimension_check"], "transposed")
        self.assertTrue(edited["apple"]["arot_segment"])
       
        self.assertEqual(original["verdict"], "no_provenance_markers")
        self.assertEqual(original["verdict"], "no_provenance_markers")
        
        
        
        self.assertEqual(original["verdict"], "no_provenance_markers")

if __name__ == "__main__":
    unittest.main()
gi
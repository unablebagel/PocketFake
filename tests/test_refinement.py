import io
import json
import unittest
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from genedittrace.context import gaussian_float
from genedittrace.compression import lattice_features
from genedittrace.noise import compute_noise_residual
from genedittrace.patches import generate_patches
from genedittrace.pipeline import analyze_image
import tempfile
from pathlib import Path


class RefinementTests(unittest.TestCase):
    def test_unedited_jpeg_to_png_and_workflow_metadata_do_not_flag(self):
        rng = np.random.default_rng(612)
        pixels = np.uint8(np.clip(128+rng.normal(0,28,(256,256,3)),0,255))
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, format='JPEG', quality=85)
        stream.seek(0)
        with Image.open(stream) as source:
            decoded = source.convert('RGB')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            decoded.save(root/'plain.png')
            metadata = PngInfo()
            metadata.add_text('prompt', json.dumps({'1': {'class_type': 'ExampleNode'}}))
            decoded.save(root/'tagged.png', pnginfo=metadata)
            plain = analyze_image(root/'plain.png', root/'plain')
            tagged = analyze_image(root/'tagged.png', root/'tagged')
            self.assertTrue(plain['compression_history']['lattice_detected'])
            self.assertEqual(plain['suspicious_regions'], [])
            self.assertEqual([p['score'] for p in plain['patches']],
                             [p['score'] for p in tagged['patches']])
            self.assertEqual(plain['provenance_evidence'], [])
            self.assertTrue(tagged['provenance_evidence'])

    def test_constant_image_cannot_establish_compression_history(self):
        rgb = np.full((64,64,3), .5, dtype=np.float32)
        patches = generate_patches(64,64,32,16)
        features, info = lattice_features(rgb, patches)
        self.assertFalse(info['lattice_detected'])
        self.assertEqual(info['active_coefficient_count'], 0)
        self.assertTrue(all(np.isfinite(f['dct_lattice_error']) for f in features))

    def test_float_residual_preserves_constant_and_sub_byte_noise(self):
        rgb = np.full((48,48,3), .5037, dtype=np.float32)
        self.assertLess(float(np.max(np.abs(compute_noise_residual(rgb)))), 1e-6)
        rng = np.random.default_rng(18)
        gray = .5 + rng.normal(0, .0002, (48,48)).astype(np.float32)
        residual = gray - gaussian_float(gray,1.25)
        self.assertGreater(float(residual.std()), .0001)
        self.assertLess(float(residual.std()), .0003)

    def test_png_retains_local_break_in_jpeg_history(self):
        rng = np.random.default_rng(712)
        pixels = np.uint8(np.clip(128+rng.normal(0,28,(256,256,3)),0,255))
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, format='JPEG', quality=85)
        stream.seek(0)
        rgb = np.array(Image.open(stream), dtype=np.float32)/255
        rgb[96:160,96:160] = np.clip(.5+rng.normal(0,.10,(64,64,3)),0,1)
        patches = generate_patches(256,256,32,16)
        features, info = lattice_features(rgb,patches)
        inside = [f['dct_lattice_error'] for p,f in zip(patches,features)
                  if p.x>=96 and p.y>=96 and p.x2<=160 and p.y2<=160]
        outside = [f['dct_lattice_error'] for p,f in zip(patches,features)
                   if p.x2<=96 or p.x>=160 or p.y2<=96 or p.y>=160]
        self.assertTrue(info['lattice_detected'])
        self.assertEqual(info['estimated_prior_quality'],85)
        self.assertGreater(float(np.mean(inside)),float(np.mean(outside))+.08)

    def test_balanced_preserves_jpeg_scores_and_oriented_coordinates(self):
        rng = np.random.default_rng(78)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.fromarray(rng.integers(40,200,(128,160,3),dtype=np.uint8))
            exif=Image.Exif()
            exif[274]=6
            image.save(root/'oriented.jpg',quality=87,exif=exif)
            legacy=analyze_image(root/'oriented.jpg',root/'old',profile='legacy')
            balanced=analyze_image(root/'oriented.jpg',root/'new')
            self.assertEqual(balanced['image']['analysis_resolution'],{'width':128,'height':160})
            self.assertEqual([p['score'] for p in legacy['patches']],
                             [p['score'] for p in balanced['patches']])


if __name__ == '__main__':
    unittest.main()

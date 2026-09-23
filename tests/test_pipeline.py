import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from genedittrace.pipeline import analyze_image


class PipelineTests(unittest.TestCase):
    def test_smooth_local_replacement_is_measurably_different(self):
        rng = np.random.default_rng(17)
        image = np.clip(0.5 + rng.normal(0, 0.045, (192, 256, 3)), 0, 1)
        y, x = np.mgrid[0:192, 0:256]
        image += (0.08 * np.sin(x / 6.0))[..., None]
        image[64:128, 96:160] = 0.58 + rng.normal(0, 0.003, (64, 64, 3))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edit.png"
            Image.fromarray(np.uint8(np.clip(image * 255, 0, 255))).save(path)
            report = analyze_image(path, Path(directory) / "out")
            self.assertEqual(report["configuration"]["patch_size"], 48)
            self.assertEqual(report["configuration"]["stride"], 24)
            patch_records = report["patches"]
            inside = [
                item["score"] for item in patch_records
                if 108 <= item["center"][0] <= 148 and 76 <= item["center"][1] <= 116
            ]
            outside = [
                item["score"] for item in patch_records
                if not (80 <= item["center"][0] <= 176 and 48 <= item["center"][1] <= 144)
            ]
            self.assertGreater(float(np.mean(inside)), float(np.median(outside)) + 0.10)
            self.assertTrue((Path(directory) / "out" / "heatmap.png").is_file())
            self.assertTrue((Path(directory) / "out" / "analyzed_image.png").is_file())
            self.assertFalse((Path(directory) / "out" / "original.png").exists())
            self.assertTrue((Path(directory) / "out" / "report.json").is_file())


if __name__ == "__main__":
    unittest.main()

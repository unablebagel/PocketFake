import tempfile
import unittest
from pathlib import Path

from PIL import Image

from genedittrace.metadata import extract_metadata


class MetadataTests(unittest.TestCase):
    def test_jpeg_properties_are_extracted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality85.jpg"
            Image.new("RGB", (32, 32), "gray").save(path, quality=85)
            metadata = extract_metadata(path)
            self.assertEqual(metadata["format"], "JPEG")
            self.assertIsNotNone(metadata["jpeg"]["quality_estimate"])
            self.assertTrue(metadata["jpeg"]["quantization_tables"])


if __name__ == "__main__":
    unittest.main()


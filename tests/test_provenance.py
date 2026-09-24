import io
import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from genedittrace.provenance import scan_provenance

REPOSITORY = Path(__file__).resolve().parents[1]

APPLE_XMP = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
    'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
    'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" xmp:CreatorTool="27.0" '
    'photoshop:Credit="Apple Photos Generative Edit: Clean Up" '
    'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/'
    'compositeWithTrainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>'
)


def _jpeg(size=(32, 32), **save_options) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "gray").save(buffer, "JPEG", **save_options)
    return buffer.getvalue()


def _insert_segment(jpeg: bytes, marker: int, payload: bytes) -> bytes:
    segment = bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload
    return jpeg[:2] + segment + jpeg[2:]


def _iptc_app13(credit: bytes) -> bytes:
    record = b"\x1c\x02\x6e" + struct.pack(">H", len(credit)) + credit
    if len(record) % 2:
        record += b"\x00"
    return b"Photoshop 3.0\x00" + b"8BIM\x04\x04\x00\x00" + struct.pack(">I", len(record)) + record


def _apple_exif(orientation: int, pixel_x: int, pixel_y: int) -> bytes:
    exif = Image.Exif()
    exif[0x010F] = "Apple"
    exif[0x0110] = "iPhone 18 Pro"
    exif[0x0112] = orientation
    sub = exif.get_ifd(0x8769)
    sub[0xA002] = pixel_x
    sub[0xA003] = pixel_y
    return exif.tobytes()


class ProvenanceTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

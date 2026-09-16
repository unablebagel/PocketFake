"""Metadata, EXIF, and container-level image properties."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, JpegImagePlugin


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value[:64].hex() + ("..." if len(value) > 64 else "")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return str(value)


def estimate_jpeg_quality(quantization: dict[int, list[int]] | None) -> int | None:
    """Estimate IJG-style JPEG quality from the luminance quantization table."""
    if not quantization or 0 not in quantization or len(quantization[0]) != 64:
        return None
    standard = [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ]
    ratios = [100.0 * q / s for q, s in zip(quantization[0], standard, strict=True) if q > 0]
    scale = sorted(ratios)[len(ratios) // 2]
    quality = (200.0 - scale) / 2.0 if scale <= 100 else 5000.0 / scale
    return int(max(1, min(100, round(quality))))


def extract_metadata(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    with Image.open(path) as image:
        exif: dict[str, Any] = {}
        try:
            for tag_id, value in image.getexif().items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                exif[name] = _json_value(value)
        except (AttributeError, TypeError, ValueError):
            pass

        result: dict[str, Any] = {
            "path": str(path.resolve()),
            "filename": path.name,
            "sha256": digest,
            "file_size_bytes": path.stat().st_size,
            "format": image.format,
            "mode": image.mode,
            "resolution": {"width": image.width, "height": image.height},
            "exif": exif,
            "container_info": {key: _json_value(value) for key, value in image.info.items()},
            "jpeg": None,
        }
        if image.format == "JPEG":
            tables = getattr(image, "quantization", None)
            try:
                sampling = JpegImagePlugin.get_sampling(image)
            except (AttributeError, TypeError, ValueError):
                sampling = None
            result["jpeg"] = {
                "quality_estimate": estimate_jpeg_quality(tables),
                "progressive": bool(image.info.get("progressive") or image.info.get("progression")),
                "subsampling_code": sampling,
                "quantization_tables": {
                    str(key): [int(item) for item in value] for key, value in (tables or {}).items()
                },
            }
        return result

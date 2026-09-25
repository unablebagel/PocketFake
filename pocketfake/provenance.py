"""Declared-provenance and editor-structure markers for generative edits.

Vendors that ship on-device generative editing label their output: Apple Photos writes an
IPTC/XMP Credit and DigitalSourceType after Clean Up, while Google Photos and Samsung Galaxy AI
embed C2PA manifests. These declarations are the strongest available evidence of a generative
edit, but they are removed by most re-sharing paths and can be edited or forged, so their
absence proves nothing. The scan reads raw bytes, so it also covers HEIC and other containers
that the pixel pipeline cannot decode.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

# IPTC NewsCodes digital source types that declare trained-model or algorithmic synthesis.
GENERATIVE_SOURCE_TYPES = {
    "trainedAlgorithmicMedia",
    "compositeWithTrainedAlgorithmicMedia",
    "algorithmicMedia",
    "compositeSynthetic",
}
_XMP_PACKET = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.S)
_SOURCE_TYPE_URI = re.compile(rb"digitalsourcetype/([A-Za-z]+)")
_C2PA_ACTION = re.compile(
    rb"c2pa\.(created|opened|edited|deleted|placed|cropped|resized|filtered|color_adjustments"
    rb"|converted|drawing|orientation|published|removed|transcoded|repackaged|unknown)"
)
_SIGNER_VENDORS = ("Apple", "Google", "Samsung", "Adobe", "Microsoft", "OpenAI", "Meta", "Qualcomm")
_ORIENTATIONS_WITH_TRANSPOSE = {5, 6, 7, 8}


def _xmp_field(packets: list[bytes], name: str) -> str | None:
    """Return a namespaced XMP property written as an attribute, element, or rdf:resource."""
    patterns = (
        rb"[A-Za-z0-9]+:" + name.encode() + rb'\s*=\s*"([^"]*)"',
        rb"<[A-Za-z0-9]+:" + name.encode() + rb"[^>]*rdf:resource=\"([^\"]*)\"",
        rb"<[A-Za-z0-9]+:" + name.encode() + rb">\s*(?:<rdf:Alt>\s*<rdf:li[^>]*>)?([^<]+)<",
    )
    for packet in packets:
        for pattern in patterns:
            match = re.search(pattern, packet)
            if match:
                return match.group(1).decode("utf-8", "replace").strip()
    return None


def _source_type_name(value: str | None) -> str | None:
    if not value:
        return None
    return value.rstrip("/").rsplit("/", 1)[-1]


def _iptc_datasets(data: bytes) -> dict[str, str]:
    """Read IPTC-IIM application records (record 2) from Photoshop 8BIM IPTC resources."""
    wanted = {110: "credit", 65: "originating_program", 80: "byline", 115: "source"}
    result: dict[str, str] = {}
    for resource in re.finditer(rb"8BIM\x04\x04", data):
        name_length = data[resource.end()] if resource.end() < len(data) else 0
        cursor = resource.end() + 1 + name_length + ((1 + name_length) % 2)
        if cursor + 4 > len(data):
            continue
        size = struct.unpack(">I", data[cursor : cursor + 4])[0]
        block = data[cursor + 4 : cursor + 4 + size]
        offset = 0
        while offset + 5 <= len(block) and block[offset] == 0x1C:
            record, dataset = block[offset + 1], block[offset + 2]
            length = struct.unpack(">H", block[offset + 3 : offset + 5])[0]
            value = block[offset + 5 : offset + 5 + length]
            if record == 2 and dataset in wanted:
                result.setdefault(wanted[dataset], value.decode("utf-8", "replace").strip())
            offset += 5 + length
    return result


def _jpeg_segments(data: bytes, marker: int) -> list[bytes]:
    """Return the payloads of every JPEG marker segment of one type before the scan data."""
    payloads = []
    offset = 2
    while data[:2] == b"\xff\xd8" and offset + 4 <= len(data) and data[offset] == 0xFF:
        code = data[offset + 1]
        if code in (0xDA, 0xD9):
            break
        length = struct.unpack(">H", data[offset + 2 : offset + 4])[0]
        if code == marker:
            payloads.append(data[offset + 4 : offset + 2 + length])
        offset += 2 + length
    return payloads


def _c2pa(data: bytes) -> dict[str, Any]:
    # JPEG carries C2PA JUMBF boxes in APP11; restricting the search there keeps entropy-coded
    # scan data from producing chance string matches. Other containers are searched whole.
    manifest = b"".join(_jpeg_segments(data, 0xEB)) if data[:2] == b"\xff\xd8" else data
    if not (b"jumb" in manifest and b"c2pa" in manifest):
        return {"present": False, "actions": [], "digital_source_types": [], "signer_hints": [],
                "signature_verified": False}
    actions = sorted({"c2pa." + match.group(1).decode() for match in _C2PA_ACTION.finditer(manifest)})
    source_types = sorted({match.group(1).decode() for match in _SOURCE_TYPE_URI.finditer(manifest)})
    signers = [vendor for vendor in _SIGNER_VENDORS if vendor.encode() in manifest]
    return {
        "present": True,
        "actions": actions,
        "digital_source_types": source_types,
        "signer_hints": signers,
        # Signature and hash validation need a C2PA SDK (for example c2pa-python); the
        # strings above are unauthenticated until the manifest is validated.
        "signature_verified": False,
    }


def _image_structure(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect decodable images for Apple capture EXIF and post-capture rendering."""
    apple = {"camera_exif": False, "model": None, "software": None, "icc_manufacturer_apple": False}
    structure: dict[str, Any] = {
        "stored_size": None, "exif_pixel_dimensions": None, "orientation": None,
        "exif_dimension_check": None,
    }
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            icc = image.info.get("icc_profile") or b""
            stored = image.size
    except (UnidentifiedImageError, OSError, ValueError):
        return apple, structure
    make = str(exif.get(0x010F, "")).strip()
    apple["camera_exif"] = make == "Apple"
    apple["model"] = exif.get(0x0110)
    apple["software"] = exif.get(0x0131)
    apple["icc_manufacturer_apple"] = len(icc) >= 52 and icc[48:52] == b"APPL"
    sub = exif.get_ifd(0x8769)
    orientation = int(exif.get(0x0112, 1) or 1)
    structure["stored_size"] = list(stored)
    structure["orientation"] = orientation
    if 0xA002 in sub and 0xA003 in sub:
        declared = (int(sub[0xA002]), int(sub[0xA003]))
        structure["exif_pixel_dimensions"] = list(declared)
        if declared == stored:
            structure["exif_dimension_check"] = "consistent"
        elif declared == stored[::-1] and orientation not in _ORIENTATIONS_WITH_TRANSPOSE:
            # The encoder rotated the pixels and reset Orientation, but the capture-time
            # dimensions survived: Apple Photos, Google Photos, and Galaxy editors all do this
            # when they render an edit.
            structure["exif_dimension_check"] = "transposed"
        else:
            structure["exif_dimension_check"] = "different"
    return apple, structure


def scan_provenance(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = path.read_bytes()
    packets = _XMP_PACKET.findall(data)
    xmp_source = _xmp_field(packets, "DigitalSourceType")
    xmp = {
        "present": bool(packets),
        "credit": _xmp_field(packets, "Credit"),
        "digital_source_type": _source_type_name(xmp_source),
        "creator_tool": _xmp_field(packets, "CreatorTool"),
    }
    iptc = _iptc_datasets(data)
    iptc_result = {"present": bool(iptc), **{key: iptc.get(key) for key in
                   ("credit", "originating_program", "byline", "source")}}
    c2pa = _c2pa(data)
    apple, structure = _image_structure(path)
    apple["maker_note"] = b"Apple iOS\x00" in data
    # APP10 "AROT" is written by Apple's JPEG encoder, in camera captures and Photos renders alike.
    apple["arot_segment"] = any(payload.startswith(b"AROT") for payload in _jpeg_segments(data, 0xEA))

    credits = [value for value in (xmp["credit"], iptc_result["credit"]) if value]
    source_types = {value for value in [xmp["digital_source_type"], *c2pa["digital_source_types"]] if value}
    generative_types = sorted(source_types & GENERATIVE_SOURCE_TYPES)
    apple_clean_up = any("apple photos" in value.lower() and "clean up" in value.lower() for value in credits)

    findings: list[str] = []
    if apple_clean_up:
        verdict = "declared_apple_clean_up"
        findings.append(f"Credit declares Apple Photos Clean Up: {credits[0]!r}")
    elif generative_types or c2pa["present"]:
        verdict = "declared_generative_edit"
    elif structure["exif_dimension_check"] == "transposed":
        verdict = "undeclared_post_capture_render"
        findings.append(
            "Capture EXIF survives but the orientation is baked into the pixels and the capture "
            "dimensions are stale: an editor rendered this file after capture (an edit, crop, or "
            "rotation) and it carries no generative-edit declaration. Declarations may have been "
            "stripped; examine the pixels."
        )
    else:
        verdict = "no_provenance_markers"
    if generative_types:
        findings.append("Digital source type declares algorithmic media: " + ", ".join(generative_types))
    if c2pa["present"]:
        signers = ", ".join(c2pa["signer_hints"]) or "unknown signer"
        actions = ", ".join(c2pa["actions"]) or "no recognised actions"
        findings.append(f"Unverified C2PA manifest ({signers}; {actions})")
    return {
        "verdict": verdict,
        "findings": findings,
        "xmp": xmp,
        "iptc": iptc_result,
        "c2pa": c2pa,
        "apple": apple,
        "structure": structure,
        "limitations": (
            "Declarations are self-reported metadata. Re-encoding, screenshots, and most messaging "
            "and social platforms remove them, and they can be edited or forged. Their absence is "
            "not evidence that an image is unedited."
        ),
    }

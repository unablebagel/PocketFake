"""End-to-end GenEditTrace analysis pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .frequency import frequency_features
from .fusion import find_regions, fuse_features
from .jpeg import jpeg_features
from .metadata import extract_metadata
from .noise import compute_noise_residual, luminance, noise_features
from .patches import generate_patches, rasterize_patch_scores
from .report import write_report
from .texture import texture_features
from .visual import visual_features
from .visualization import save_visualizations


def _merge_features(*groups: list[dict[str, float]]) -> list[dict[str, float]]:
    merged = []
    for values in zip(*groups, strict=True):
        combined: dict[str, float] = {}
        for item in values:
            combined.update(item)
        merged.append(combined)
    return merged


def _summary(records: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = np.asarray([record["measurements"][key] for record in records], dtype=np.float64)
    return {
        "min": round(float(np.min(values)), 8),
        "median": round(float(np.median(values)), 8),
        "max": round(float(np.max(values)), 8),
    }


def analyze_image(
    image_path: str | Path,
    output_dir: str | Path = "output",
    patch_size: int | None = None,
    stride: int | None = None,
    profile: str = "visual",
) -> dict[str, Any]:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    metadata = extract_metadata(image_path)
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = luminance(rgb)
    if patch_size is None:
        scaled = int(round((min(image.width, image.height) / 32.0) / 8.0) * 8)
        patch_size = max(48, min(160, scaled))
    if stride is None:
        stride = max(1, patch_size // 2)
    actual_patch_size = min(patch_size, image.width, image.height)
    actual_stride = min(stride, actual_patch_size)
    patches = generate_patches(image.width, image.height, actual_patch_size, actual_stride)
    residual = compute_noise_residual(rgb)
    noise = noise_features(residual, gray, patches)
    texture = texture_features(rgb, gray, patches)
    visual = visual_features(rgb, gray, patches)
    frequency = frequency_features(gray, patches)
    is_jpeg = metadata["format"] == "JPEG"
    jpeg = jpeg_features(gray, patches, is_jpeg)
    features = _merge_features(noise, texture, visual, frequency, jpeg)
    records, score_arrays = fuse_features(
        patches, features, is_jpeg, actual_stride, profile=profile
    )
    regions = find_regions(
        patches, records, is_jpeg, actual_stride, profile=profile
    )
    heatmap = rasterize_patch_scores(patches, score_arrays["fused"], (image.height, image.width))
    component_maps = {
        name: rasterize_patch_scores(patches, values, (image.height, image.width))
        for name, values in score_arrays.items()
        if name != "fused" and (name != "jpeg" or is_jpeg)
    }
    output_paths = save_visualizations(rgb, heatmap, residual, component_maps, regions, output_dir)
    report: dict[str, Any] = {
        "tool": {"name": "GenEditTrace", "version": "0.1.0"},
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope_statement": (
            "This analysis localizes statistical inconsistencies compatible with localized synthesis. "
            "It does not identify a specific editing product, prove manipulation, or recover erased content."
        ),
        "image": metadata,
        "configuration": {
            "analysis_profile": profile,
            "decision_rule": (
                "fused score at or above max(0.10, 85th patch-score percentile)"
                if profile == "visual"
                else "fused score at or above max(0.50, 90th patch-score percentile)"
            ),
            "decision_floor": 0.10 if profile == "visual" else 0.50,
            "decision_quantile": 0.85 if profile == "visual" else 0.90,
            "patch_size": actual_patch_size,
            "stride": actual_stride,
            "patch_count": len(patches),
            "signals": [
                "noise residual", "texture", "visual clone and boundary cues",
                "FFT frequency", "JPEG block artifacts",
            ],
        },
        "measurement_summary": {
            key: _summary(records, key)
            for key in [
                "noise_std", "noise_to_gradient", "gradient_mean", "lbp_entropy",
                "fft_high_frequency_ratio", "fft_spectral_flatness", "jpeg_blockiness",
                "duplicate_similarity", "orientation_discontinuity", "luminance_seam",
                "softness_ratio", "shadow_residual", "reflection_residual",
            ]
        },
        "suspicious_regions": regions,
        "patches": records,
        "outputs": output_paths,
    }
    report_path = write_report(report, output_dir)
    report["outputs"]["report"] = str(report_path)
    write_report(report, output_dir)
    return report

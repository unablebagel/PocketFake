"""End-to-end GenEditTrace analysis pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json

import numpy as np
from PIL import Image, ImageOps

from .frequency import frequency_features
from .context import extract_context, score_context
from .compression import lattice_features
from .fusion import find_regions, fuse_features
from .jpeg import jpeg_features
from .metadata import extract_metadata
from .noise import compute_noise_residual, luminance, noise_features
from .patches import generate_patches, rasterize_patch_scores
from .report import write_report
from .texture import texture_features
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


def _workflow_evidence(metadata: dict[str, Any]) -> list[dict[str, str]]:
    if metadata['format'] != 'PNG':
        return []
    for key in ('prompt', 'workflow'):
        try:
            value = json.loads(metadata['container_info'].get(key, 'null'))
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and (
            isinstance(value.get('nodes'), list) or
            any(isinstance(node, dict) and 'class_type' in node for node in value.values())
        ):
            return [{'type': 'embedded_generation_workflow',
                     'description': 'PNG text contains a generation workflow. Metadata can be changed and does not locate edited pixels.'}]
    return []


def analyze_image(
    image_path: str | Path,
    output_dir: str | Path = "output",
    patch_size: int | None = None,
    stride: int | None = None,
    profile: str = 'balanced',
) -> dict[str, Any]:
    if profile not in ('balanced', 'legacy', 'contextual'):
        raise ValueError('profile must be balanced, legacy or contextual')
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    metadata = extract_metadata(image_path)
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = luminance(rgb)
    metadata['analysis_resolution'] = {'width': image.width, 'height': image.height}
    if patch_size is None:
        scaled = int(round((min(image.width, image.height) / 32.0) / 8.0) * 8)
        minimum = 32 if profile == 'contextual' or (profile == 'balanced' and metadata['format'] == 'PNG') else 48
        patch_size = max(minimum, min(160, scaled))
    if stride is None:
        stride = max(1, patch_size // 2)
    actual_patch_size = min(patch_size, image.width, image.height)
    actual_stride = min(stride, actual_patch_size)
    patches = generate_patches(image.width, image.height, actual_patch_size, actual_stride)
    residual = compute_noise_residual(rgb, legacy=profile == 'legacy')
    # Preserve the existing v0.1 scoring branch. The float residual and its
    # measurements remain separate from that branch for reproducibility.
    scoring_residual = compute_noise_residual(rgb, legacy=True) if profile == 'balanced' else residual
    noise = noise_features(scoring_residual, gray, patches)
    texture = texture_features(rgb, gray, patches)
    frequency = frequency_features(gray, patches)
    is_jpeg = metadata["format"] == "JPEG"
    jpeg = jpeg_features(gray, patches, is_jpeg)
    features = _merge_features(noise, texture, frequency, jpeg)
    records, score_arrays = fuse_features(patches, features, is_jpeg, actual_stride)
    compression_info = None
    if profile == 'contextual' or (profile == 'balanced' and metadata['format'] == 'PNG'):
        if profile == 'contextual':
            contextual = extract_context(gray, patches)
            context_scores, deviations, peer_counts, names = score_context(contextual, patches)
        lattice, compression_info = lattice_features(rgb, patches)
        errors = np.array([f['dct_lattice_error'] for f in lattice])
        support = np.array([f['dct_lattice_support'] for f in lattice])
        base_error = compression_info['global_lattice_error']
        compression_scores = np.zeros(len(patches))
        if compression_info['lattice_detected']:
            compression_scores = np.clip((errors - base_error - .035) / max(.06, .25 - base_error - .035), 0, 1)
            compression_scores *= np.clip(support / 64, 0, 1)
        if profile == 'contextual':
            score_arrays['context'] = context_scores
        score_arrays['compression_history'] = compression_scores
        if profile == 'contextual':
            score_arrays['fused'] = np.maximum.reduce([
                score_arrays['fused'], context_scores, .95 * compression_scores,
            ])
        elif metadata['format'] == 'PNG' and compression_info['lattice_detected'] and base_error < .12:
            # A strong retained lattice in a lossless container provides a more
            # specific reference than content-driven texture anomalies.
            score_arrays['fused'] = .85 * compression_scores + .15 * score_arrays['fused']
        for i, record in enumerate(records):
            record['score'] = round(float(score_arrays['fused'][i]), 6)
            record['signal_scores']['compression_history'] = round(float(compression_scores[i]), 6)
            record['measurements'].update(lattice[i])
            if profile == 'contextual':
                record['signal_scores']['context'] = round(float(context_scores[i]), 6)
                record['measurements'].update(contextual[i])
                record['context_peer_count'] = int(peer_counts[i])
                record['context_deviations'] = dict(zip(names, deviations[i].tolist()))
            record['extra_fusion_signals'] = (
                ['context', 'compression_history'] if profile == 'contextual' else
                ['compression_history'] if metadata['format'] == 'PNG' and compression_info['lattice_detected'] and base_error < .12 else []
            )
    regions = find_regions(patches, records, is_jpeg, actual_stride)
    heatmap = rasterize_patch_scores(patches, score_arrays["fused"], (image.height, image.width))
    component_maps = {
        name: rasterize_patch_scores(patches, values, (image.height, image.width))
        for name, values in score_arrays.items()
        if name != "fused" and (name != "jpeg" or is_jpeg)
    }
    output_paths = save_visualizations(rgb, heatmap, residual, component_maps, regions, output_dir)
    report: dict[str, Any] = {
        "tool": {"name": "GenEditTrace", "version": "0.2.0"},
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope_statement": (
            "This analysis localizes statistical inconsistencies compatible with localized synthesis. "
            "It does not identify a specific editing product, prove manipulation, or recover erased content."
        ),
        "image": metadata,
        "configuration": {
            "profile": profile,
            "context_used_in_fusion": profile == 'contextual',
            "legacy_noise_branch": profile != 'contextual',
            "score_interpretation": "uncalibrated anomaly strength, not probability of AI editing",
            "analysis_profile": "localized object removal and generative fill",
            "patch_size": actual_patch_size,
            "stride": actual_stride,
            "patch_count": len(patches),
            "signals": ["noise residual", "texture", "FFT frequency", "JPEG block artifacts"],
        },
        "compression_history": compression_info,
        "provenance_evidence": _workflow_evidence(metadata),
        "measurement_summary": {
            key: _summary(records, key)
            for key in [
                "noise_std", "noise_to_gradient", "gradient_mean", "lbp_entropy",
                "fft_high_frequency_ratio", "fft_spectral_flatness", "jpeg_blockiness",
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

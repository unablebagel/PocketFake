"""Paired original/edited alignment, reference-mask derivation, and evaluation."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .metadata import extract_metadata
from .patches import Patch, rasterize_patch_scores
from .visualization import colorize_heatmap


def _load_oriented_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as source:
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8)


def _crop_score(original: np.ndarray, edited: np.ndarray, x: int, y: int) -> tuple[float, float]:
    step = max(4, int(round(min(edited.shape[:2]) / 500)))
    candidate = original[y : y + edited.shape[0] : step, x : x + edited.shape[1] : step]
    target = edited[::step, ::step]
    difference = np.mean(np.abs(candidate.astype(np.int16) - target.astype(np.int16)), axis=2)
    return float(np.median(difference)), float(np.mean(np.clip(difference, 0, 30)))


def align_original_to_edit(
    original: np.ndarray, edited: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align an orientation-corrected pair when the edit is an unchanged crop."""
    oh, ow = original.shape[:2]
    eh, ew = edited.shape[:2]
    if oh < eh or ow < ew:
        raise ValueError("Oriented original must be at least as large as the edited image")
    delta_y, delta_x = oh - eh, ow - ew
    candidates: list[tuple[float, float, int, int]] = []
    if delta_x == 0:
        for y in range(delta_y + 1):
            median, clipped_mean = _crop_score(original, edited, 0, y)
            candidates.append((median, clipped_mean, 0, y))
    elif delta_y == 0:
        for x in range(delta_x + 1):
            median, clipped_mean = _crop_score(original, edited, x, 0)
            candidates.append((median, clipped_mean, x, 0))
    elif delta_x <= 64 and delta_y <= 64:
        for y in range(delta_y + 1):
            for x in range(delta_x + 1):
                median, clipped_mean = _crop_score(original, edited, x, y)
                candidates.append((median, clipped_mean, x, y))
    else:
        raise ValueError(
            "Pair requires scale, rotation, or two-axis crop registration, which this baseline does not support"
        )
    median, clipped_mean, x, y = min(candidates)
    aligned = original[y : y + eh, x : x + ew]
    return aligned, {
        "method": "EXIF orientation correction plus robust crop search",
        "original_oriented_size": [ow, oh],
        "edited_oriented_size": [ew, eh],
        "crop_from_original": [x, y, x + ew, y + eh],
        "horizontal_offset": x,
        "vertical_offset": y,
        "median_absolute_channel_difference": round(median, 6),
        "clipped_mean_difference": round(clipped_mean, 6),
    }


# A changed region other than the largest is kept as a further edit only if it covers at least
# this fraction of the frame and its mean difference is at least this many 8-bit levels. Weaker
# regions (about 12-17 levels in the dataset) follow shadows and Apple's re-blending around a fill.
MIN_REGION_FRACTION = 0.0002
MIN_REGION_DIFFERENCE = 25.0


def _components(binary: np.ndarray) -> list[np.ndarray]:
    """8-connected components of ``binary``, largest first."""
    height, width = binary.shape
    visited = np.zeros(binary.shape, dtype=bool)
    found: list[np.ndarray] = []
    for start_y, start_x in zip(*np.nonzero(binary), strict=True):
        if visited[start_y, start_x]:
            continue
        members: list[tuple[int, int]] = []
        queue = deque([(int(start_y), int(start_x))])
        visited[start_y, start_x] = True
        while queue:
            y, x = queue.popleft()
            members.append((y, x))
            for ny in range(max(0, y - 1), min(height, y + 2)):
                for nx in range(max(0, x - 1), min(width, x + 2)):
                    if binary[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
        component = np.zeros(binary.shape, dtype=bool)
        ys, xs = zip(*members, strict=True)
        component[np.asarray(ys), np.asarray(xs)] = True
        found.append(component)
    return sorted(found, key=lambda component: -int(component.sum()))


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    height, width = binary.shape
    outside = np.zeros(binary.shape, dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    for x in range(width):
        for y in (0, height - 1):
            if not binary[y, x] and not outside[y, x]:
                outside[y, x] = True
                queue.append((y, x))
    for y in range(height):
        for x in (0, width - 1):
            if not binary[y, x] and not outside[y, x]:
                outside[y, x] = True
                queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < height and 0 <= nx < width and not binary[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                queue.append((ny, nx))
    return binary | (~binary & ~outside)


def derive_reference_mask(
    original_aligned: np.ndarray, edited: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    difference = np.mean(
        np.abs(original_aligned.astype(np.int16) - edited.astype(np.int16)), axis=2
    ).astype(np.float32)
    median = float(np.median(difference))
    mad = float(np.median(np.abs(difference - median)))
    robust_sigma = 1.4826 * mad
    threshold = max(8.0, median + 8.0 * robust_sigma)
    scale = max(1, int(math.ceil(max(difference.shape) / 1000)))
    small_size = (
        int(math.ceil(difference.shape[1] / scale)),
        int(math.ceil(difference.shape[0] / scale)),
    )
    small_difference = np.asarray(
        Image.fromarray(difference, mode="F").resize(small_size, Image.Resampling.BOX),
        dtype=np.float32,
    )
    rough = Image.fromarray(np.uint8(small_difference > threshold) * 255, mode="L")
    rough = rough.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    # A photo can have several separate Clean Up edits: keep the largest changed region, plus every
    # other region that is large and strong enough to be a fill rather than re-blending.
    regions = [_fill_holes(component) for component in _components(np.asarray(rough) > 0)]
    kept = regions[:1] + [
        region for region in regions[1:]
        if region.mean() >= MIN_REGION_FRACTION and float(small_difference[region].mean()) >= MIN_REGION_DIFFERENCE
    ]
    combined = np.logical_or.reduce(kept) if kept else np.zeros(small_difference.shape, dtype=bool)
    mask = np.asarray(
        Image.fromarray(np.uint8(combined) * 255, mode="L").resize(
            (difference.shape[1], difference.shape[0]), Image.Resampling.NEAREST
        )
    ) > 0
    ys, xs = np.nonzero(mask)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)] if len(xs) else None
    details = {
        "method": (f"robust paired RGB difference, morphological closing and hole filling; the largest changed "
                   f"region plus every other region covering at least {100 * MIN_REGION_FRACTION:g}% of the frame "
                   f"with a mean difference of at least {MIN_REGION_DIFFERENCE:g} levels"),
        "regions": len(kept),
        "difference_threshold_8bit": round(threshold, 6),
        "background_difference_median": round(median, 6),
        "background_difference_mad": round(mad, 6),
        "processing_scale": scale,
        "mask_bbox": bbox,
        "mask_pixels": int(np.sum(mask)),
        "mask_fraction": round(float(np.mean(mask)), 8),
        "status": "paired-difference reference mask, not an editor-exported ground-truth selection",
    }
    return mask, difference, details


def _histogram_auc(scores: np.ndarray, labels: np.ndarray, bins: int = 4096) -> float:
    positive = np.histogram(scores[labels], bins=bins, range=(0.0, 1.0))[0].astype(np.float64)
    negative = np.histogram(scores[~labels], bins=bins, range=(0.0, 1.0))[0].astype(np.float64)
    negative_below = np.cumsum(negative) - negative
    favorable = np.sum(positive * (negative_below + 0.5 * negative))
    return float(favorable / max(1.0, np.sum(positive) * np.sum(negative)))


def evaluate_report(report: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    patches = []
    scores = []
    for item in report["patches"]:
        x1, y1, x2, y2 = item["bbox"]
        patches.append(Patch(item["index"], x1, y1, x2 - x1, y2 - y1))
        scores.append(item["score"])
    patch_scores = np.asarray(scores, dtype=np.float32)
    score_map = rasterize_patch_scores(patches, patch_scores, mask.shape)
    configuration = report.get("configuration", {})
    floor = float(configuration.get("decision_floor", 0.50))
    quantile = float(configuration.get("decision_quantile", 0.90))
    threshold = max(floor, float(np.quantile(patch_scores, quantile)))
    predicted = score_map >= threshold
    tp = int(np.sum(predicted & mask))
    fp = int(np.sum(predicted & ~mask))
    fn = int(np.sum(~predicted & mask))
    return {
        "decision_rule": configuration.get(
            "decision_rule", "fused score at or above max(0.50, 90th patch-score percentile)"
        ),
        "decision_threshold": round(threshold, 8),
        "mean_score_inside_mask": round(float(np.mean(score_map[mask])), 8),
        "mean_score_outside_mask": round(float(np.mean(score_map[~mask])), 8),
        "iou": round(tp / max(1, tp + fp + fn), 8),
        "precision": round(tp / max(1, tp + fp), 8),
        "recall": round(tp / max(1, tp + fn), 8),
        "pixel_auroc_histogram_approximation": round(_histogram_auc(score_map, mask), 8),
        "true_positive_pixels": tp,
        "false_positive_pixels": fp,
        "false_negative_pixels": fn,
    }


def compare_pair(
    edited_path: str | Path,
    original_path: str | Path,
    output_dir: str | Path,
    forensic_report_path: str | Path | None = None,
) -> dict[str, Any]:
    edited_path, original_path = Path(edited_path), Path(original_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    original = _load_oriented_rgb(original_path)
    edited = _load_oriented_rgb(edited_path)
    original_aligned, alignment = align_original_to_edit(original, edited)
    mask, difference, mask_details = derive_reference_mask(original_aligned, edited)

    mask_path = output_dir / "paired_reference_mask.png"
    difference_path = output_dir / "paired_difference.png"
    overlay_path = output_dir / "paired_mask_overlay.png"
    aligned_path = output_dir / "aligned_original.png"
    Image.fromarray(np.uint8(mask) * 255, mode="L").save(mask_path, compress_level=2)
    limit = float(np.quantile(difference, 0.995)) + 1e-6
    Image.fromarray(colorize_heatmap(np.clip(difference / limit, 0.0, 1.0))).save(difference_path, compress_level=2)
    overlay = edited.astype(np.float32)
    tint = np.zeros_like(overlay)
    tint[..., 0] = 255
    tint[..., 2] = 80
    alpha = (0.48 * mask.astype(np.float32))[..., None]
    overlay = np.uint8(np.clip(overlay * (1.0 - alpha) + tint * alpha, 0, 255))
    Image.fromarray(overlay).save(overlay_path, compress_level=2)
    Image.fromarray(original_aligned).save(aligned_path, compress_level=2)

    result: dict[str, Any] = {
        "edited": extract_metadata(edited_path),
        "original": extract_metadata(original_path),
        "alignment": alignment,
        "reference_mask": mask_details,
        "evaluation": None,
        "outputs": {
            "aligned_original": str(aligned_path.resolve()),
            "paired_difference": str(difference_path.resolve()),
            "paired_reference_mask": str(mask_path.resolve()),
            "paired_mask_overlay": str(overlay_path.resolve()),
        },
    }
    if forensic_report_path is not None:
        report_path = Path(forensic_report_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["image"]["sha256"] != result["edited"]["sha256"]:
            raise ValueError("Forensic report does not belong to the supplied edited image")
        result["evaluation"] = evaluate_report(report, mask)
        result["forensic_report"] = str(report_path.resolve())
    pair_report_path = output_dir / "pair_report.json"
    result["outputs"]["pair_report"] = str(pair_report_path.resolve())
    pair_report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


"""Learned pixel evidence for ``analyze --learned``: heatmap, overlay, and calibrated regions."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..visualization import colorize_heatmap, draw_ranked_boxes
from .detector import PatchHead, image_score, score_map, smooth_patches
from .features import DEFAULT_BACKBONE, PATCH, DinoPatchFeatures

DEFAULT_HEAD = Path(__file__).resolve().parent / "weights" / "head.npz"


@lru_cache(maxsize=2)
def _extractor(backbone: str) -> DinoPatchFeatures:
    """The frozen DINOv2 backbone, loaded once per process: a long-running caller such as the
    dashboard would otherwise reload its weights (about 6 s) for every photo."""
    return DinoPatchFeatures(backbone)


def _components(binary: np.ndarray) -> list[list[tuple[int, int]]]:
    seen = np.zeros(binary.shape, dtype=bool)
    components = []
    for start in zip(*np.nonzero(binary)):
        if seen[start]:
            continue
        seen[start] = True
        queue, members = deque([start]), []
        while queue:
            y, x = queue.popleft()
            members.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < binary.shape[0] and 0 <= nx < binary.shape[1] and binary[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        components.append(members)
    return components


def find_learned_regions(
    smoothed: np.ndarray, threshold: float, min_patches: int = 3, max_regions: int = 8
) -> list[dict[str, Any]]:
    regions = []
    for members in _components(smoothed >= threshold):
        if len(members) < min_patches:
            continue
        ys, xs = np.asarray([m[0] for m in members]), np.asarray([m[1] for m in members])
        values = smoothed[ys, xs]
        regions.append({
            "bbox": [int(xs.min() * PATCH), int(ys.min() * PATCH), int((xs.max() + 1) * PATCH),
                     int((ys.max() + 1) * PATCH)],
            "score": round(float(values.max()), 4),
            "mean_probability": round(float(values.mean()), 4),
            "patch_count": len(members),
        })
    regions.sort(key=lambda region: region["score"], reverse=True)
    return regions[:max_regions]


def _rank(values: np.ndarray) -> np.ndarray:
    """Within-image rank in [0, 1], so maps with different calibrations can be averaged."""
    ranks = np.empty(values.size, dtype=np.float32)
    ranks[np.argsort(values.ravel(), kind="mergesort")] = np.arange(values.size, dtype=np.float32)
    return (ranks / max(1, values.size - 1)).reshape(values.shape)


def _pool_to_patches(pixel_map: np.ndarray, rows: int, columns: int) -> np.ndarray:
    cropped = pixel_map[: rows * PATCH, : columns * PATCH]
    return cropped.reshape(rows, PATCH, columns, PATCH).mean(axis=(1, 3))


def _to_pixels(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    rows, columns = grid.shape
    upsampled = np.asarray(
        Image.fromarray(grid.astype(np.float32), mode="F").resize(
            (columns * PATCH, rows * PATCH), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    result = np.zeros((height, width), dtype=np.float32)
    result[: rows * PATCH, : columns * PATCH] = upsampled
    return result


def _save_map(rgb: np.ndarray, heatmap: np.ndarray, boxes: list[tuple[list[dict[str, Any]], str, Path]],
              heatmap_path: Path) -> None:
    """Save the coloured heatmap, and one overlay per (regions, label prefix, path) in ``boxes``."""
    colored = colorize_heatmap(heatmap)
    alpha = (0.15 + 0.6 * heatmap)[..., None]
    base = Image.fromarray(np.uint8(np.clip(rgb * (1 - alpha) + colored * alpha, 0, 255)))
    Image.fromarray(colored).save(heatmap_path, compress_level=2)
    for regions, prefix, overlay_path in boxes:
        overlay = base.copy() if len(boxes) > 1 else base
        draw_ranked_boxes(overlay, regions, prefix)
        overlay.save(overlay_path, compress_level=2)


def learned_analysis(
    rgb: np.ndarray, output_dir: str | Path, head_path: str | Path | None = None,
    visual_heatmap: np.ndarray | None = None, candidate_rank: float = 0.98,
) -> dict[str, Any]:
    """Learned patch probabilities (primary), plus their rank-average with the visual heatmap.

    With 19 real Apple pairs, the learned map alone localized better than its fusion with the
    handcrafted visual map on held-out cases, so the learned map is primary and the fused map
    is kept as a secondary output for examiners.
    """
    head_path = Path(head_path) if head_path else DEFAULT_HEAD
    if not head_path.is_file():
        raise FileNotFoundError(
            f"Learned head not found at {head_path}; train one with scripts/train_patch_head.py"
        )
    head = PatchHead.load(head_path)
    backbone = head.metadata.get("backbone", DEFAULT_BACKBONE)
    extractor = _extractor(backbone)
    probabilities = score_map(extractor, head, rgb)
    smoothed = smooth_patches(probabilities)
    threshold = float(head.metadata.get("region_threshold", 0.5))
    calibrated = find_learned_regions(smoothed, threshold)
    # Ranked candidates: the top 2% of this image's learned map, whatever the absolute level.
    candidates = find_learned_regions(_rank(smoothed), candidate_rank)

    height, width = rgb.shape[:2]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"learned_heatmap": output_dir / "learned_heatmap.png",
             "learned_overlay": output_dir / "learned_overlay.png"}
    boxes = [(calibrated or candidates, "L" if calibrated else "C", paths["learned_overlay"])]
    if calibrated:
        # The main overlay shows the calibrated regions; the ranked candidates get an overlay of
        # their own, so C1, C2... can be seen on the photo too, not only as coordinates.
        paths["learned_candidates_overlay"] = output_dir / "learned_candidates_overlay.png"
        boxes.append((candidates, "C", paths["learned_candidates_overlay"]))
    _save_map(rgb, _to_pixels(smoothed, height, width), boxes, paths["learned_heatmap"])
    if visual_heatmap is not None:
        rows, columns = smoothed.shape
        fused = _rank(0.5 * _rank(smoothed) + 0.5 * _rank(_pool_to_patches(visual_heatmap, rows, columns)))
        paths["fused_heatmap"] = output_dir / "fused_heatmap.png"
        paths["fused_overlay"] = output_dir / "fused_overlay.png"
        _save_map(rgb, _to_pixels(fused, height, width),
                  [(find_learned_regions(fused, candidate_rank), "F", paths["fused_overlay"])], paths["fused_heatmap"])
    return {
        "model": (f"frozen DINOv2 {backbone} patch features (blocks 3, 6, 9, 12) plus their differences "
                  "from the surrounding ring of patches and the image mean, with a logistic head"
                  if head.weights.size == 3 * extractor.dims else
                  f"frozen DINOv2 {backbone} patch features (blocks 3, 6, 9, 12) with a logistic head"),
        "head": str(head_path.resolve()),
        "training": head.metadata,
        "image_score": round(image_score(probabilities), 4),
        "region_threshold": round(threshold, 4),
        "calibrated_regions": calibrated,
        "candidate_rank": candidate_rank,
        "ranked_candidates": candidates,
        "outputs": {name: str(path.resolve()) for name, path in paths.items()},
        "limitations": (
            "Trained on 40 real Apple Clean Up pairs (26 of iPhone photos) and 44 untouched iPhone "
            "photos, all original camera exports. Calibrated regions exceed a probability that only 0.1% "
            "of patches in untouched photos exceed, but about 1 in 4 untouched native iPhone photos "
            "still raises one. Localisation is weaker on iPhone-source photos and on edits inside "
            "busy foliage, fine repeated structure or plain sky, and has not been validated on "
            "re-shared or re-compressed copies. Ranked candidates are the top 2% of every image, so "
            "they also appear in unedited images: use them to decide where to look, not whether the "
            "image was edited."
        ),
    }

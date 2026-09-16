"""Patch texture and local structure measurements."""

from __future__ import annotations

import numpy as np

from .patches import Patch


def _entropy(values: np.ndarray, bins: int, value_range: tuple[float, float]) -> float:
    histogram, _ = np.histogram(values, bins=bins, range=value_range)
    probabilities = histogram.astype(np.float64)
    probabilities /= max(1.0, probabilities.sum())
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _lbp_entropy(block: np.ndarray) -> float:
    if min(block.shape) < 3:
        return 0.0
    center = block[1:-1, 1:-1]
    neighbors = [
        block[:-2, :-2], block[:-2, 1:-1], block[:-2, 2:], block[1:-1, 2:],
        block[2:, 2:], block[2:, 1:-1], block[2:, :-2], block[1:-1, :-2],
    ]
    codes = np.zeros(center.shape, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        codes |= ((neighbor >= center).astype(np.uint8) << bit)
    return _entropy(codes, 256, (0, 256))


def texture_features(rgb: np.ndarray, gray: np.ndarray, patches: list[Patch]) -> list[dict[str, float]]:
    gy, gx = np.gradient(gray)
    gradient = np.hypot(gx, gy)
    laplacian = np.zeros_like(gray)
    laplacian[1:-1, 1:-1] = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    result = []
    for patch in patches:
        ys = slice(patch.y, patch.y2)
        xs = slice(patch.x, patch.x2)
        block = gray[ys, xs]
        grad = gradient[ys, xs]
        lap = laplacian[ys, xs]
        colors = rgb[ys, xs]
        result.append(
            {
                "gradient_mean": float(np.mean(grad)),
                "gradient_std": float(np.std(grad)),
                "edge_density": float(np.mean(grad > 0.035)),
                "laplacian_mean_abs": float(np.mean(np.abs(lap))),
                "intensity_entropy": _entropy(block, 32, (0.0, 1.0)),
                "lbp_entropy": _lbp_entropy(block),
                "color_variance": float(np.mean(np.var(colors.reshape(-1, 3), axis=0))),
            }
        )
    return result


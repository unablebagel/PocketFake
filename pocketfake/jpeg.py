"""JPEG 8 by 8 block artifact measurements."""

from __future__ import annotations

import numpy as np

from .patches import Patch


def _safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else 0.0


def jpeg_features(gray: np.ndarray, patches: list[Patch], is_jpeg: bool) -> list[dict[str, float]]:
    if not is_jpeg:
        return [{"jpeg_blockiness": 0.0, "jpeg_boundary_difference": 0.0} for _ in patches]
    horizontal_diff = np.abs(np.diff(gray, axis=1))
    vertical_diff = np.abs(np.diff(gray, axis=0))
    result = []
    for patch in patches:
        x_indices = np.arange(patch.x + 1, patch.x2)
        y_indices = np.arange(patch.y + 1, patch.y2)
        hblock = horizontal_diff[patch.y : patch.y2, patch.x : patch.x2 - 1]
        vblock = vertical_diff[patch.y : patch.y2 - 1, patch.x : patch.x2]
        x_boundary = (x_indices % 8) == 0
        y_boundary = (y_indices % 8) == 0
        boundary_values = np.concatenate((hblock[:, x_boundary].ravel(), vblock[y_boundary, :].ravel()))
        interior_values = np.concatenate((hblock[:, ~x_boundary].ravel(), vblock[~y_boundary, :].ravel()))
        boundary_mean = _safe_mean(boundary_values)
        interior_mean = _safe_mean(interior_values)
        result.append(
            {
                "jpeg_blockiness": boundary_mean / (interior_mean + 1e-6),
                "jpeg_boundary_difference": boundary_mean - interior_mean,
            }
        )
    return result


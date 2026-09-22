"""Camera and image-noise residual measurements."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .patches import Patch
from .context import gaussian_float


def luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(
        np.float32
    )


def compute_noise_residual(rgb: np.ndarray, radius: float = 1.25, legacy: bool = False) -> np.ndarray:
    """High-pass residual after a small Gaussian denoising operation."""
    gray = luminance(rgb)
    if not legacy:
        return gray - gaussian_float(gray, radius)
    image = Image.fromarray(np.uint8(np.clip(gray * 255.0, 0, 255)), mode="L")
    smooth = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0
    return gray - smooth


def _autocorrelation(block: np.ndarray) -> float:
    centered = block - float(block.mean())
    variance = float(np.mean(centered * centered)) + 1e-9
    correlations = []
    if block.shape[1] > 1:
        correlations.append(float(np.mean(centered[:, :-1] * centered[:, 1:]) / variance))
    if block.shape[0] > 1:
        correlations.append(float(np.mean(centered[:-1, :] * centered[1:, :]) / variance))
    return float(np.mean(correlations)) if correlations else 0.0


def noise_features(residual: np.ndarray, gray: np.ndarray, patches: list[Patch]) -> list[dict[str, float]]:
    gy, gx = np.gradient(gray)
    gradient = np.hypot(gx, gy)
    result = []
    for patch in patches:
        block = residual[patch.y : patch.y2, patch.x : patch.x2]
        local_gradient = gradient[patch.y : patch.y2, patch.x : patch.x2]
        median = float(np.median(block))
        mad = float(np.median(np.abs(block - median)))
        std = float(np.std(block))
        gradient_mean = float(np.mean(local_gradient))
        result.append(
            {
                "noise_std": std,
                "noise_mad": mad,
                "noise_autocorrelation": _autocorrelation(block),
                "noise_to_gradient": std / (gradient_mean + 0.005),
            }
        )
    return result

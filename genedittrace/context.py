"""Content-matched, two-sided residual analysis without a trained model."""
from __future__ import annotations

import numpy as np

from .patches import Patch


def gaussian_float(values: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian filter that retains sub-byte residual precision."""
    radius = int(np.ceil(3 * sigma))
    axis = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (axis / sigma) ** 2)
    kernel /= kernel.sum()
    result = values.astype(np.float32)
    for dimension in (0, 1):
        padding = [(0, 0)] * result.ndim
        padding[dimension] = (radius, radius)
        padded = np.pad(result, padding, mode='reflect')
        filtered = np.zeros_like(result)
        for offset, weight in enumerate(kernel):
            slices = [slice(None)] * result.ndim
            slices[dimension] = slice(offset, offset + result.shape[dimension])
            filtered += weight * padded[tuple(slices)]
        result = filtered
    return result


def extract_context(gray: np.ndarray, patches: list[Patch]) -> list[dict[str, float]]:
    smooth = gaussian_float(gray, 1.25)
    coarse = gaussian_float(gray, 3.0)
    residual = gray - smooth
    scale_detail = smooth - coarse
    gy, gx = np.gradient(coarse)
    structure = np.hypot(gx, gy)
    records = []
    for patch in patches:
        ys, xs = slice(patch.y, patch.y2), slice(patch.x, patch.x2)
        block = gray[ys, xs]
        r = residual[ys, xs]
        centered = r - np.median(r)
        fine = float(np.sqrt(np.mean(centered ** 2)))
        median_noise = float(1.4826 * np.median(np.abs(centered)))
        h, w = block.shape
        b = block[:h // 2 * 2, :w // 2 * 2]
        hh = (b[::2, ::2] - b[1::2, ::2] - b[::2, 1::2] + b[1::2, 1::2]) / 2
        wavelet_noise = float(1.4826 * np.median(np.abs(hh - np.median(hh))))
        coarse_energy = float(np.std(scale_detail[ys, xs]))
        covariance = float(np.mean(centered[:, 1:] * centered[:, :-1]) +
                           np.mean(centered[1:] * centered[:-1])) / 2
        records.append({
            'context_brightness': float(np.mean(block)),
            'context_structure': float(np.median(structure[ys, xs])),
            'float_noise_rms': fine,
            'float_noise_mad': median_noise,
            'haar_noise_mad': wavelet_noise,
            'noise_scale_ratio': (median_noise + 1e-5) / (coarse_energy + 1e-5),
            'noise_hh_ratio': (wavelet_noise + 1e-5) / (median_noise + 1e-5),
            'float_noise_correlation': covariance / (fine ** 2 + 1e-10),
        })
    return records


def score_context(features: list[dict[str, float]], patches: list[Patch]):
    """Compare noise to patches with similar brightness and coarse structure.

    Peers are selected using image content only. Neither original images, masks,
    editor identity nor fixed image coordinates participate in detection.
    """
    names = ['float_noise_mad', 'haar_noise_mad', 'noise_scale_ratio',
             'noise_hh_ratio', 'float_noise_correlation']
    values = np.array([[f[n] for n in names] for f in features])
    values[:, :4] = np.log(values[:, :4] + 1e-5)
    content = np.array([[f['context_brightness'], np.log(f['context_structure'] + .0001)]
                        for f in features])
    content /= np.array([.15, 1.0])
    centers = np.array([p.center for p in patches])
    z = np.zeros_like(values)
    counts = np.zeros(len(patches), dtype=int)
    for i, patch in enumerate(patches):
        distance = np.sum((content - content[i]) ** 2, axis=1)
        # Overlapping patches share pixels and should not set the reference.
        overlap = np.max(np.abs(centers - centers[i]), axis=1) < patch.width
        distance[overlap] = np.inf
        k = min(64, int(np.sum(np.isfinite(distance))))
        if k < 12:
            continue
        peers = np.argpartition(distance, k - 1)[:k]
        counts[i] = k
        reference = values[peers]
        median = np.median(reference, axis=0)
        scale = np.maximum(1.4826 * np.median(np.abs(reference - median), axis=0),
                           np.array([.30, .35, .30, .22, .10]))
        z[i] = np.clip((values[i] - median) / scale, -8, 8)
    # Require support from both residual amplitude and residual structure.
    amplitude = np.mean(np.abs(z[:, :2]), axis=1)
    structure = np.mean(np.sort(np.abs(z[:, 2:]), axis=1)[:, -2:], axis=1)
    score = np.sqrt(np.clip(1 - np.exp(-np.maximum(amplitude - .35, 0) / 1.8), 0, 1) *
                    np.clip(1 - np.exp(-np.maximum(structure - .35, 0) / 1.8), 0, 1))
    return score, z, counts, names

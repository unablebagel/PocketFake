"""Frequency-domain patch measurements based on the 2D FFT."""

from __future__ import annotations

import numpy as np

from .patches import Patch


def _frequency_metrics(block: np.ndarray) -> dict[str, float]:
    height, width = block.shape
    window = np.outer(np.hanning(height), np.hanning(width))
    centered = (block - float(np.mean(block))) * window
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.hypot(fx[None, :], fy[:, None])
    non_dc = radius > 0.025
    total = float(np.sum(power[non_dc])) + 1e-12
    mid = float(np.sum(power[(radius >= 0.10) & (radius < 0.28)])) / total
    high = float(np.sum(power[radius >= 0.28])) / total
    selected = power[non_dc]
    flatness = float(np.exp(np.mean(np.log(selected + 1e-12))) / (np.mean(selected) + 1e-12))
    horizontal = float(np.sum(power[(np.abs(fy[:, None]) < 0.06) & (radius > 0.1)]))
    vertical = float(np.sum(power[(np.abs(fx[None, :]) < 0.06) & (radius > 0.1)]))
    anisotropy = abs(horizontal - vertical) / (horizontal + vertical + 1e-12)
    return {
        "fft_mid_frequency_ratio": mid,
        "fft_high_frequency_ratio": high,
        "fft_spectral_flatness": flatness,
        "fft_axis_anisotropy": float(anisotropy),
    }


def frequency_features(gray: np.ndarray, patches: list[Patch]) -> list[dict[str, float]]:
    return [
        _frequency_metrics(gray[patch.y : patch.y2, patch.x : patch.x2]) for patch in patches
    ]


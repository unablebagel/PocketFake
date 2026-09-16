"""Overlapping image patch generation and score rasterization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Patch:
    index: int
    x: int
    y: int
    width: int
    height: int

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def as_bbox(self) -> list[int]:
        return [self.x, self.y, self.x2, self.y2]


def _positions(length: int, size: int, stride: int) -> list[int]:
    if length <= size:
        return [0]
    values = list(range(0, length - size + 1, stride))
    last = length - size
    if values[-1] != last:
        values.append(last)
    return values


def generate_patches(
    width: int, height: int, patch_size: int = 64, stride: int = 32
) -> list[Patch]:
    """Return overlapping patches with guaranteed coverage of all image borders."""
    if width < 16 or height < 16:
        raise ValueError("Images must be at least 16 by 16 pixels")
    if patch_size < 16 or stride < 1:
        raise ValueError("patch_size must be >= 16 and stride must be >= 1")
    size = min(patch_size, width, height)
    stride = min(stride, size)
    result: list[Patch] = []
    for y in _positions(height, size, stride):
        for x in _positions(width, size, stride):
            result.append(Patch(len(result), x, y, size, size))
    return result


def rasterize_patch_scores(
    patches: list[Patch], scores: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Blend patch scores into a smooth full-resolution map."""
    height, width = shape
    total = np.zeros((height, width), dtype=np.float32)
    weight = np.zeros((height, width), dtype=np.float32)
    for patch, score in zip(patches, scores, strict=True):
        wy = 0.2 + 0.8 * np.hanning(max(patch.height, 3))
        wx = 0.2 + 0.8 * np.hanning(max(patch.width, 3))
        window = np.outer(wy[: patch.height], wx[: patch.width]).astype(np.float32)
        total[patch.y : patch.y2, patch.x : patch.x2] += float(score) * window
        weight[patch.y : patch.y2, patch.x : patch.x2] += window
    return np.divide(total, weight, out=np.zeros_like(total), where=weight > 0)


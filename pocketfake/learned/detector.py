"""Linear patch head over frozen DINOv2 features, and full-image probability maps."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .features import DinoPatchFeatures, context, feature_grid, with_context


@dataclass
class PatchHead:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(cls, features: np.ndarray, labels: np.ndarray, l2: float = 1e-2, steps: int = 200) -> "PatchHead":
        """Class-balanced L2 logistic regression on standardized features (L-BFGS).

        Features may be float16; they are standardized into float32 in row blocks so that only
        one float32 copy of the training rows is held in memory."""
        blocks = range(0, len(features), 16384)
        mean = sum(features[i : i + 16384].astype(np.float64).sum(axis=0) for i in blocks) / len(features)
        squares = sum(((features[i : i + 16384].astype(np.float64) - mean) ** 2).sum(axis=0) for i in blocks)
        mean, scale = mean.astype(np.float32), (np.sqrt(squares / len(features)) + 1e-6).astype(np.float32)
        standardized = np.empty(features.shape, dtype=np.float32)
        for i in blocks:
            standardized[i : i + 16384] = (features[i : i + 16384].astype(np.float32) - mean) / scale
        x = torch.from_numpy(standardized)
        y = torch.from_numpy(labels.astype(np.float32))
        positive = float(y.mean())
        sample_weight = torch.where(y > 0.5, 0.5 / max(positive, 1e-6), 0.5 / max(1 - positive, 1e-6))
        w = torch.zeros(x.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        optimizer = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            logits = x @ w + b
            loss = (sample_weight * torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y, reduction="none")).mean() + l2 * (w * w).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return cls(mean.astype(np.float32), scale.astype(np.float32), w.detach().numpy().astype(np.float32),
                   float(b.item()))

    def predict(self, features: np.ndarray) -> np.ndarray:
        logits = ((features - self.mean) / self.scale) @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))

    def save(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        meta = {**self.metadata, **(metadata or {})}
        np.savez_compressed(path, mean=self.mean, scale=self.scale, weights=self.weights,
                            bias=np.float32(self.bias), metadata=json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> "PatchHead":
        data = np.load(path)
        return cls(data["mean"], data["scale"], data["weights"], float(data["bias"]),
                   json.loads(str(data["metadata"])))


def score_map(extractor: DinoPatchFeatures, head: PatchHead, rgb: np.ndarray) -> np.ndarray:
    """Per-patch (14 px) edit probability for a whole image."""
    rows, columns = extractor.grid_shape(*rgb.shape[:2])
    result = np.zeros((rows, columns), dtype=np.float32)
    # A context head has three blocks per patch: features, minus the ring mean, minus the image mean.
    if head.weights.size == 3 * extractor.dims:
        grid = feature_grid(extractor, rgb)
        ring, image_mean = context(grid)
        for band in range(0, rows, 32):
            features = with_context(grid[band : band + 32], ring[band : band + 32], image_mean, np.s_[:, :])
            result[band : band + 32] = head.predict(features.astype(np.float32).reshape(-1, features.shape[-1])).reshape(-1, columns)
        return result
    for tile in extractor.tiles(rgb):
        tile_rows, tile_columns = tile.features.shape[:2]
        flat = tile.features.reshape(-1, tile.features.shape[-1])
        result[tile.row : tile.row + tile_rows, tile.column : tile.column + tile_columns] = head.predict(
            flat).reshape(tile_rows, tile_columns)
    return result


def smooth_patches(values: np.ndarray) -> np.ndarray:
    """3x3 box average of a patch-probability grid."""
    padded = np.pad(values, 1, mode="edge")
    return sum(padded[dy : dy + values.shape[0], dx : dx + values.shape[1]]
               for dy in range(3) for dx in range(3)) / 9.0


def image_score(probabilities: np.ndarray, fraction: float = 0.0025) -> float:
    """Mean of the top 0.25% of 3x3-smoothed patch probabilities: a compact contiguous edit
    raises it, while isolated false-positive patches are damped by the smoothing."""
    smoothed = smooth_patches(probabilities).ravel()
    count = max(4, int(fraction * smoothed.size))
    return float(np.mean(np.sort(smoothed)[-count:]))

"""Frozen DINOv2 patch features at native resolution.

Forensic traces of inpainting are local and high-frequency, so images are never resized.
The frame is cut into 518-pixel tiles (37 by 37 tokens of 14 pixels), and tokens from several
depths are concatenated: early blocks keep low-level texture and resampling cues, and late
blocks add semantic context.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

PATCH = 14
TILE = 37 * PATCH
LAYERS = (2, 5, 8, 11)
DEFAULT_BACKBONE = "dinov2_vits14"  # heads record their backbone in metadata["backbone"]
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class TileFeatures:
    row: int  # first patch row covered by this tile
    column: int  # first patch column covered by this tile
    features: np.ndarray  # (rows, columns, dims) float32, valid (unpadded) patches only


class DinoPatchFeatures:
    def __init__(self, model_name: str = DEFAULT_BACKBONE, layers: tuple[int, ...] = LAYERS):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.hub.load("facebookresearch/dinov2", model_name, verbose=False).eval().to(self.device)
        self.layers = layers
        self.dims = self.model.embed_dim * len(layers)

    @staticmethod
    def grid_shape(height: int, width: int) -> tuple[int, int]:
        return height // PATCH, width // PATCH

    def tiles(
        self, rgb: np.ndarray, keep: np.ndarray | None = None
    ) -> Iterator[TileFeatures]:
        """Yield features tile by tile. ``keep`` is an optional patch-grid boolean mask; tiles
        with no kept patch are skipped so training can focus compute near sampled regions."""
        rows, columns = self.grid_shape(*rgb.shape[:2])
        normalized = (rgb[: rows * PATCH, : columns * PATCH].astype(np.float32) / 255.0 - _MEAN) / _STD
        step = TILE // PATCH
        for row in range(0, rows, step):
            for column in range(0, columns, step):
                tile_rows, tile_columns = min(step, rows - row), min(step, columns - column)
                if keep is not None and not keep[row : row + tile_rows, column : column + tile_columns].any():
                    continue
                block = normalized[
                    row * PATCH : (row + tile_rows) * PATCH, column * PATCH : (column + tile_columns) * PATCH
                ]
                tensor = torch.from_numpy(np.ascontiguousarray(block.transpose(2, 0, 1)))[None].to(self.device)
                with torch.inference_mode():
                    outputs = self.model.get_intermediate_layers(tensor, n=list(self.layers), reshape=True)
                stacked = torch.cat(list(outputs), dim=1)[0].permute(1, 2, 0).cpu().numpy()
                yield TileFeatures(row, column, stacked.astype(np.float32))


# Context ring, in patches: the mean of the window of radius CONTEXT_OUTER minus the window of
# radius CONTEXT_INNER around each patch.
CONTEXT_OUTER, CONTEXT_INNER = 16, 3


def feature_grid(extractor: DinoPatchFeatures, rgb: np.ndarray) -> np.ndarray:
    """All patch features of an image as one (rows, columns, dims) float16 grid."""
    rows, columns = extractor.grid_shape(*rgb.shape[:2])
    grid = np.zeros((rows, columns, extractor.dims), dtype=np.float16)
    for tile in extractor.tiles(rgb):
        height, width = tile.features.shape[:2]
        grid[tile.row : tile.row + height, tile.column : tile.column + width] = tile.features
    return grid


def _box_sums(values: np.ndarray, radius: int) -> np.ndarray:
    """Sum over a (2r+1)^2 window clipped at the borders, for a (rows, columns, channels) array."""
    rows, columns = values.shape[:2]
    integral = np.zeros((rows + 1, columns + 1, values.shape[2]), dtype=np.float64)
    integral[1:, 1:] = values.cumsum(axis=0).cumsum(axis=1)
    y0 = np.clip(np.arange(rows) - radius, 0, rows)
    y1 = np.clip(np.arange(rows) + radius + 1, 0, rows)
    x0 = np.clip(np.arange(columns) - radius, 0, columns)
    x1 = np.clip(np.arange(columns) + radius + 1, 0, columns)
    return integral[y1][:, x1] - integral[y0][:, x1] - integral[y1][:, x0] + integral[y0][:, x0]


def _torch_box_sums(values: torch.Tensor, radius: int) -> torch.Tensor:
    """Sum over a (2r+1)^2 window clipped at the borders, for a (channels, rows, columns) tensor.
    Zero padding makes the clipped window exact; each output is a direct sum, not a difference of
    large running totals, so float32 is enough."""
    return torch.nn.functional.avg_pool2d(values[None], 2 * radius + 1, stride=1, padding=radius,
                                          divisor_override=1)[0]


def context(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch ring mean of the surrounding features, and the whole-image mean feature.

    Computed with torch on the GPU when there is one (on the CPU otherwise): at 24 MP the ViT-B grid
    holds about 380 million values, which took around 28 s with float64 numpy integral images."""
    rows, columns, dims = grid.shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ring = np.empty(grid.shape, dtype=np.float16)
    total = torch.zeros(dims, dtype=torch.float64, device=device)
    with torch.inference_mode():
        ones = torch.ones((1, rows, columns), dtype=torch.float32, device=device)
        count = _torch_box_sums(ones, CONTEXT_OUTER) - _torch_box_sums(ones, CONTEXT_INNER)
        for start in range(0, dims, 256):
            chunk = torch.from_numpy(np.ascontiguousarray(grid[..., start : start + 256].transpose(2, 0, 1)))
            chunk = chunk.to(device).float()
            total[start : start + 256] = chunk.double().sum(dim=(1, 2))
            mean = (_torch_box_sums(chunk, CONTEXT_OUTER) - _torch_box_sums(chunk, CONTEXT_INNER)) / count
            ring[..., start : start + 256] = mean.half().permute(1, 2, 0).cpu().numpy()
    image_mean = (total / (rows * columns)).float().cpu().numpy()
    return ring, image_mean


def with_context(grid: np.ndarray, ring: np.ndarray, image_mean: np.ndarray, where) -> np.ndarray:
    """Features at ``where`` followed by their difference from the ring and from the image mean.

    Foliage, asphalt and fine repeated structure look like fill everywhere in an iPhone photo; the
    differences let the head ask whether a patch is unlike the rest of its own photo."""
    raw = grid[where].astype(np.float32)
    return np.concatenate([raw, raw - ring[where].astype(np.float32), raw - image_mean], axis=-1).astype(np.float16)


def patch_labels(alpha: np.ndarray, positive: float = 0.6, negative: float = 0.02) -> np.ndarray:
    """Per-patch label from a soft edit alpha: 1 edited, 0 untouched, -1 ambiguous (ignored)."""
    rows, columns = alpha.shape[0] // PATCH, alpha.shape[1] // PATCH
    mean = alpha[: rows * PATCH, : columns * PATCH].reshape(rows, PATCH, columns, PATCH).mean(axis=(1, 3))
    labels = np.full((rows, columns), -1, dtype=np.int8)
    labels[mean >= positive] = 1
    labels[mean <= negative] = 0
    return labels

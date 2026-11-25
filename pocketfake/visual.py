"""Visual cues associated with clone fills and imperfect inpainting boundaries."""

from __future__ import annotations

import numpy as np

from .patches import Patch


def _pool_grid(block: np.ndarray, size: int = 8) -> np.ndarray:
    """Average a two-dimensional block into a small fixed grid."""
    rows = np.array_split(np.arange(block.shape[0]), size)
    columns = np.array_split(np.arange(block.shape[1]), size)
    return np.asarray(
        [[float(np.mean(block[np.ix_(ys, xs)])) for xs in columns] for ys in rows],
        dtype=np.float32,
    )


def _texture_descriptors(gray: np.ndarray, patches: list[Patch]) -> np.ndarray:
    descriptors = []
    for patch in patches:
        block = gray[patch.y : patch.y2, patch.x : patch.x2]
        pooled = _pool_grid(block)
        pooled -= float(np.mean(pooled))
        scale = float(np.std(pooled))
        descriptors.append((pooled / max(scale, 0.015)).ravel())
    return np.asarray(descriptors, dtype=np.float32)


def _duplicate_matches(
    gray: np.ndarray, patches: list[Patch], batch_size: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Find the closest non-neighboring normalized texture for every patch."""
    descriptors = _texture_descriptors(gray, patches)
    squared_norms = np.sum(descriptors * descriptors, axis=1)
    centers = np.asarray([patch.center for patch in patches], dtype=np.float32)
    exclusion_radius = 1.6 * max(patch.width for patch in patches)
    best_distance = np.full(len(patches), np.inf, dtype=np.float32)
    best_index = np.full(len(patches), -1, dtype=np.int32)

    for start in range(0, len(patches), batch_size):
        end = min(len(patches), start + batch_size)
        query = descriptors[start:end]
        distances = (
            squared_norms[start:end, None]
            + squared_norms[None, :]
            - 2.0 * query @ descriptors.T
        ) / descriptors.shape[1]
        spatial_distance = np.max(
            np.abs(centers[start:end, None, :] - centers[None, :, :]), axis=2
        )
        distances[spatial_distance <= exclusion_radius] = np.inf
        indices = np.argmin(distances, axis=1)
        rows = np.arange(end - start)
        best_distance[start:end] = distances[rows, indices]
        best_index[start:end] = indices

    # Exact or near-exact reused texture approaches one. Unrelated texture is
    # rapidly suppressed, while the raw distance remains available for review.
    similarity = np.exp(-np.maximum(best_distance, 0.0) / 0.08)
    similarity[~np.isfinite(best_distance)] = 0.0
    return similarity.astype(np.float32), best_index


def _structure(block_gx: np.ndarray, block_gy: np.ndarray) -> tuple[float, float, float]:
    xx = float(np.mean(block_gx * block_gx))
    yy = float(np.mean(block_gy * block_gy))
    xy = float(np.mean(block_gx * block_gy))
    energy = xx + yy
    coherence = float(np.hypot(xx - yy, 2.0 * xy) / max(energy, 1e-9))
    angle = 0.5 * float(np.arctan2(2.0 * xy, xx - yy))
    return angle, coherence, energy


def _split_discontinuity(gx: np.ndarray, gy: np.ndarray, axis: int) -> float:
    midpoint = gx.shape[axis] // 2
    if midpoint < 2:
        return 0.0
    if axis == 1:
        first = (gx[:, :midpoint], gy[:, :midpoint])
        second = (gx[:, midpoint:], gy[:, midpoint:])
    else:
        first = (gx[:midpoint], gy[:midpoint])
        second = (gx[midpoint:], gy[midpoint:])
    angle_a, coherence_a, energy_a = _structure(*first)
    angle_b, coherence_b, energy_b = _structure(*second)
    orientation_mismatch = 1.0 - abs(float(np.cos(angle_a - angle_b)))
    coherent_mismatch = orientation_mismatch * min(coherence_a, coherence_b)
    energy_imbalance = abs(np.log((energy_a + 1e-7) / (energy_b + 1e-7)))
    line_termination = 0.20 * min(4.0, energy_imbalance) * max(coherence_a, coherence_b)
    return float(max(coherent_mismatch, line_termination))


def visual_features(
    rgb: np.ndarray, gray: np.ndarray, patches: list[Patch]
) -> list[dict[str, float]]:
    """Measure repeated texture, seams, structure breaks, blur, and ghost-like shading."""
    gy, gx = np.gradient(gray)
    gradient = np.hypot(gx, gy)
    laplacian = np.zeros_like(gray)
    laplacian[1:-1, 1:-1] = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    duplicate_similarity, duplicate_indices = _duplicate_matches(gray, patches)

    result: list[dict[str, float]] = []
    for index, patch in enumerate(patches):
        ys = slice(patch.y, patch.y2)
        xs = slice(patch.x, patch.x2)
        block = gray[ys, xs]
        block_rgb = rgb[ys, xs]
        block_gx = gx[ys, xs]
        block_gy = gy[ys, xs]
        block_gradient = gradient[ys, xs]
        block_laplacian = laplacian[ys, xs]
        height, width = block.shape
        margin_y = max(2, height // 4)
        margin_x = max(2, width // 4)
        center = block[margin_y : height - margin_y, margin_x : width - margin_x]
        center_gradient = block_gradient[
            margin_y : height - margin_y, margin_x : width - margin_x
        ]
        center_laplacian = block_laplacian[
            margin_y : height - margin_y, margin_x : width - margin_x
        ]
        ring_mask = np.ones(block.shape, dtype=bool)
        ring_mask[margin_y : height - margin_y, margin_x : width - margin_x] = False
        ring = block[ring_mask]
        ring_laplacian = block_laplacian[ring_mask]

        center_detail = float(np.var(center_laplacian))
        ring_detail = float(np.var(ring_laplacian))
        softness_ratio = max(0.0, float(np.log((ring_detail + 1e-8) / (center_detail + 1e-8))))

        strip = max(2, min(height, width) // 12)
        mid_x, mid_y = width // 2, height // 2
        vertical_seam = abs(
            float(np.mean(block[:, max(0, mid_x - strip) : mid_x]))
            - float(np.mean(block[:, mid_x : min(width, mid_x + strip)]))
        )
        horizontal_seam = abs(
            float(np.mean(block[max(0, mid_y - strip) : mid_y, :]))
            - float(np.mean(block[mid_y : min(height, mid_y + strip), :]))
        )
        luminance_scale = float(np.std(block)) + 0.03
        luminance_seam = max(vertical_seam, horizontal_seam) / luminance_scale

        orientation_discontinuity = max(
            _split_discontinuity(block_gx, block_gy, axis=0),
            _split_discontinuity(block_gx, block_gy, axis=1),
        )

        center_mean = float(np.mean(center))
        ring_mean = float(np.mean(ring))
        center_edge_density = float(np.mean(center_gradient > 0.035))
        chroma = np.max(block_rgb, axis=2) - np.min(block_rgb, axis=2)
        center_chroma = chroma[
            margin_y : height - margin_y, margin_x : width - margin_x
        ]
        low_chroma = float(np.exp(-3.0 * np.mean(center_chroma)))
        soft_region = float(np.exp(-2.5 * center_edge_density))
        local_scale = float(np.std(block)) + 0.04
        shadow_residual = max(0.0, ring_mean - center_mean) / local_scale * low_chroma * soft_region
        reflection_residual = max(0.0, center_mean - ring_mean) / local_scale * low_chroma * soft_region

        match_index = int(duplicate_indices[index])
        match_center = patches[match_index].center if match_index >= 0 else (-1.0, -1.0)
        result.append(
            {
                "duplicate_similarity": float(duplicate_similarity[index]),
                "duplicate_match_x": float(match_center[0]),
                "duplicate_match_y": float(match_center[1]),
                "orientation_discontinuity": orientation_discontinuity,
                "luminance_seam": float(luminance_seam),
                "softness_ratio": softness_ratio,
                "shadow_residual": float(shadow_residual),
                "reflection_residual": float(reflection_residual),
            }
        )
    return result

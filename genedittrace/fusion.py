"""Explainable normalization and fusion of forensic signals."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np

from .patches import Patch


def robust_zscores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values, axis=0)
    mad = np.median(np.abs(values - median), axis=0)
    fallback = np.std(values, axis=0)
    scale = np.where(mad > 1e-9, mad / 0.67448975, np.where(fallback > 1e-9, fallback, 1.0))
    return (values - median) / scale


def _local_zscores(values: np.ndarray, patches: list[Patch], radius: float) -> np.ndarray:
    centers = np.asarray([patch.center for patch in patches], dtype=np.float64)
    result = np.zeros_like(values, dtype=np.float64)
    for index, center in enumerate(centers):
        distances = np.max(np.abs(centers - center), axis=1)
        neighbors = values[distances <= radius]
        if len(neighbors) < 5:
            continue
        median = np.median(neighbors, axis=0)
        mad = np.median(np.abs(neighbors - median), axis=0)
        scale = np.where(mad > 1e-9, mad / 0.67448975, np.std(neighbors, axis=0) + 1e-9)
        result[index] = (values[index] - median) / scale
    return np.clip(result, -8.0, 8.0)


def _anomaly(zvalues: np.ndarray) -> np.ndarray:
    magnitude = np.mean(np.sort(np.abs(zvalues), axis=1)[:, -min(2, zvalues.shape[1]) :], axis=1)
    return np.clip(1.0 - np.exp(-np.maximum(0.0, magnitude - 0.35) / 1.8), 0.0, 1.0)


def _tail_anomaly(zvalues: np.ndarray, modes: list[str]) -> np.ndarray:
    """Score expected removal/fill tails while allowing selected two-sided cues."""
    directed = np.zeros_like(zvalues, dtype=np.float64)
    for column, mode in enumerate(modes):
        if mode == "low":
            directed[:, column] = np.maximum(0.0, -zvalues[:, column])
        elif mode == "high":
            directed[:, column] = np.maximum(0.0, zvalues[:, column])
        elif mode == "both":
            directed[:, column] = np.abs(zvalues[:, column])
        else:
            raise ValueError(f"Unknown anomaly-tail mode: {mode}")
    magnitude = np.mean(
        np.sort(directed, axis=1)[:, -min(2, directed.shape[1]) :], axis=1
    )
    return np.clip(1.0 - np.exp(-np.maximum(0.0, magnitude - 0.35) / 1.8), 0.0, 1.0)


def fuse_features(
    patches: list[Patch], features: list[dict[str, float]], is_jpeg: bool, stride: int
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    groups = {
        "noise": ["noise_std", "noise_autocorrelation", "noise_to_gradient"],
        "texture": [
            "gradient_mean", "gradient_std", "edge_density", "laplacian_mean_abs",
            "intensity_entropy", "lbp_entropy", "color_variance",
        ],
        "frequency": [
            "fft_mid_frequency_ratio", "fft_high_frequency_ratio",
            "fft_spectral_flatness", "fft_axis_anisotropy",
        ],
        "jpeg": ["jpeg_blockiness", "jpeg_boundary_difference"],
    }
    removal_fill_tails = {
        "noise": ["low", "both", "low"],
        "texture": ["low", "low", "low", "low", "low", "low", "low"],
        "frequency": ["low", "low", "low", "both"],
        "jpeg": ["both", "both"],
    }
    signal_scores: dict[str, np.ndarray] = {}
    z_by_feature: dict[str, np.ndarray] = {}
    for group, names in groups.items():
        matrix = np.asarray([[item[name] for name in names] for item in features], dtype=np.float64)
        global_z = np.clip(robust_zscores(matrix), -8.0, 8.0)
        local_z = _local_zscores(matrix, patches, radius=max(2.5 * stride, 1.0))
        combined_z = 0.70 * global_z + 0.30 * local_z
        for col, name in enumerate(names):
            z_by_feature[name] = combined_z[:, col]
        symmetric = _anomaly(combined_z)
        directed = _tail_anomaly(combined_z, removal_fill_tails[group])
        # Object-removal fills commonly suppress sensor noise and fine texture.
        # Keep a smaller symmetric term for synthesis that instead adds artifacts.
        signal_scores[group] = symmetric if group == "jpeg" else 0.80 * directed + 0.20 * symmetric
    if not is_jpeg:
        signal_scores["jpeg"][:] = 0.0

    weights = {"noise": 0.30, "texture": 0.28, "frequency": 0.27, "jpeg": 0.15}
    if not is_jpeg:
        weights = {"noise": 0.35, "texture": 0.33, "frequency": 0.32, "jpeg": 0.0}
    raw = sum(weights[name] * signal_scores[name] for name in weights)
    consensus = sum((signal_scores[name] >= 0.55).astype(np.int32) for name in weights if weights[name] > 0)
    raw = np.clip(raw + 0.06 * np.maximum(0, consensus - 1), 0.0, 1.0)

    centers = np.asarray([patch.center for patch in patches])
    smoothed = np.zeros_like(raw)
    for index, center in enumerate(centers):
        neighbor_mask = np.max(np.abs(centers - center), axis=1) <= 1.1 * stride
        smoothed[index] = 0.80 * raw[index] + 0.20 * float(np.mean(raw[neighbor_mask]))

    records: list[dict[str, Any]] = []
    for index, (patch, feature) in enumerate(zip(patches, features, strict=True)):
        records.append(
            {
                "index": patch.index,
                "bbox": patch.as_bbox(),
                "center": [round(value, 2) for value in patch.center],
                "score": round(float(smoothed[index]), 6),
                "signal_scores": {
                    name: round(float(values[index]), 6) for name, values in signal_scores.items()
                },
                "measurements": {name: round(float(value), 8) for name, value in feature.items()},
                "standardized_deviations": {
                    name: round(float(values[index]), 5) for name, values in z_by_feature.items()
                },
            }
        )
    signal_scores["fused"] = smoothed
    return records, signal_scores


def _touches(a: Patch, b: Patch, stride: int) -> bool:
    ax, ay = a.center
    bx, by = b.center
    return abs(ax - bx) <= 1.1 * stride and abs(ay - by) <= 1.1 * stride


def _evidence_for(indices: list[int], records: list[dict[str, Any]], is_jpeg: bool) -> list[dict[str, Any]]:
    signals = defaultdict(list)
    deviations = defaultdict(list)
    for index in indices:
        for name, value in records[index]["signal_scores"].items():
            signals[name].append(value)
        for name, value in records[index]["standardized_deviations"].items():
            deviations[name].append(value)
    average_signal = {name: float(np.mean(values)) for name, values in signals.items()}
    average_z = {name: float(np.mean(values)) for name, values in deviations.items()}
    def mixed_direction(name: str) -> bool:
        values = np.asarray(deviations[name], dtype=np.float64)
        return float(np.quantile(values, 0.25)) < -1.0 and float(np.quantile(values, 0.75)) > 1.0

    evidence: list[dict[str, Any]] = []
    if average_signal["noise"] >= 0.30:
        z = average_z["noise_to_gradient"]
        if mixed_direction("noise_to_gradient"):
            description = "spatially inconsistent noise residual relative to nearby detail"
        else:
            description = "suppressed noise residual relative to nearby detail" if z < 0 else "elevated noise residual relative to nearby detail"
        evidence.append({"signal": "noise", "description": description, "strength": round(average_signal["noise"], 4)})
    if average_signal["frequency"] >= 0.30:
        z = average_z["fft_high_frequency_ratio"]
        description = "reduced local high-frequency detail" if z < 0 else "unusually elevated local high-frequency energy"
        evidence.append({"signal": "frequency", "description": description, "strength": round(average_signal["frequency"], 4)})
    if average_signal["texture"] >= 0.30:
        z = average_z["lbp_entropy"]
        description = "reduced or simplified texture statistics" if z < 0 else "inconsistent texture statistics"
        evidence.append({"signal": "texture", "description": description, "strength": round(average_signal["texture"], 4)})
    if is_jpeg and average_signal["jpeg"] >= 0.30:
        z = average_z["jpeg_blockiness"]
        if mixed_direction("jpeg_blockiness"):
            description = "spatially inconsistent 8 by 8 compression boundaries"
        else:
            description = "weaker 8 by 8 compression boundaries" if z < 0 else "stronger 8 by 8 compression boundaries"
        evidence.append({"signal": "jpeg", "description": description, "strength": round(average_signal["jpeg"], 4)})
    extra_active = set().union(*(set(records[i].get('extra_fusion_signals', [])) for i in indices))
    if 'context' in extra_active and average_signal.get('context', 0) >= .30:
        evidence.append({'signal': 'context', 'description': 'noise amplitude and correlation differ from patches with similar brightness and structure',
                         'strength': round(average_signal['context'], 4)})
    if 'compression_history' in extra_active and average_signal.get('compression_history', 0) >= .30:
        evidence.append({'signal': 'compression_history', 'description': 'local DCT coefficients break the dominant JPEG quantization pattern',
                         'strength': round(average_signal['compression_history'], 4)})
    if not evidence:
        name = max((key for key in average_signal if key != "jpeg" or is_jpeg), key=average_signal.get)
        evidence.append({"signal": name, "description": f"relative {name} inconsistency", "strength": round(average_signal[name], 4)})
    return evidence


def find_regions(
    patches: list[Patch], records: list[dict[str, Any]], is_jpeg: bool, stride: int, max_regions: int = 8
) -> list[dict[str, Any]]:
    scores = np.asarray([record["score"] for record in records])
    # Region boxes should describe only the strongest anomaly cores. The full
    # continuous score distribution remains available in the heatmap and JSON.
    threshold = max(0.50, float(np.quantile(scores, 0.90)))
    selected = {index for index, score in enumerate(scores) if score >= threshold}
    components: list[list[int]] = []
    while selected:
        start = selected.pop()
        component = [start]
        queue = deque([start])
        while queue:
            current = queue.popleft()
            joined = [candidate for candidate in selected if _touches(patches[current], patches[candidate], stride)]
            for candidate in joined:
                selected.remove(candidate)
                component.append(candidate)
                queue.append(candidate)
        components.append(component)
    regions = []
    for indices in components:
        member_scores = scores[indices]
        bbox = [
            min(patches[index].x for index in indices),
            min(patches[index].y for index in indices),
            max(patches[index].x2 for index in indices),
            max(patches[index].y2 for index in indices),
        ]
        regions.append(
            {
                "bbox": bbox,
                "score": round(float(0.65 * np.max(member_scores) + 0.35 * np.mean(member_scores)), 6),
                "patch_count": len(indices),
                "patch_indices": sorted(indices),
                "evidence": _evidence_for(indices, records, is_jpeg),
            }
        )
    regions.sort(key=lambda item: item["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for candidate in regions:
        x1, y1, x2, y2 = candidate["bbox"]
        candidate_area = max(1, (x2 - x1) * (y2 - y1))
        nested = False
        for accepted in kept:
            ax1, ay1, ax2, ay2 = accepted["bbox"]
            intersection = max(0, min(x2, ax2) - max(x1, ax1)) * max(
                0, min(y2, ay2) - max(y1, ay1)
            )
            accepted_area = max(1, (ax2 - ax1) * (ay2 - ay1))
            if intersection / min(candidate_area, accepted_area) >= 0.60:
                nested = True
                break
        if not nested:
            kept.append(candidate)
        if len(kept) >= max_regions:
            break
    return kept

"""Forensic heatmap and overlay rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def colorize_heatmap(values: np.ndarray) -> np.ndarray:
    values = np.clip(values.astype(np.float32), 0.0, 1.0)
    stops = np.asarray([0.0, 0.20, 0.45, 0.70, 0.88, 1.0], dtype=np.float32)
    colors = np.asarray(
        [[8, 6, 30], [33, 34, 110], [15, 145, 170], [246, 210, 55], [239, 81, 24], [150, 0, 20]],
        dtype=np.float32,
    )
    output = np.zeros((*values.shape, 3), dtype=np.float32)
    for channel in range(3):
        output[..., channel] = np.interp(values, stops, colors[:, channel])
    return np.uint8(np.clip(output, 0, 255))


def save_visualizations(
    rgb: np.ndarray,
    heatmap: np.ndarray,
    residual: np.ndarray,
    component_maps: dict[str, np.ndarray],
    regions: list[dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    original = np.uint8(np.clip(rgb * 255.0, 0, 255))
    colored = colorize_heatmap(heatmap)
    alpha = (0.15 + 0.55 * heatmap)[..., None]
    overlay = np.uint8(np.clip(original * (1.0 - alpha) + colored * alpha, 0, 255))
    overlay_image = Image.fromarray(overlay)
    draw = ImageDraw.Draw(overlay_image)
    for number, region in enumerate(regions, start=1):
        x1, y1, x2, y2 = region["bbox"]
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=(255, 255, 255), width=3)
        draw.text((x1 + 4, y1 + 4), f"R{number} {region['score']:.2f}", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))

    residual_limit = float(np.quantile(np.abs(residual), 0.99)) + 1e-9
    residual_image = np.uint8(np.clip(127.5 + residual * (127.5 / residual_limit), 0, 255))
    paths = {
        "analyzed_image": output_dir / "analyzed_image.png",
        "heatmap": output_dir / "heatmap.png",
        "overlay": output_dir / "overlay.png",
        "noise_residual": output_dir / "noise_residual.png",
    }
    Image.fromarray(original).save(paths["analyzed_image"], compress_level=2)
    Image.fromarray(colored).save(paths["heatmap"], compress_level=2)
    overlay_image.save(paths["overlay"], compress_level=2)
    Image.fromarray(residual_image, mode="L").save(paths["noise_residual"], compress_level=2)
    for name, values in component_maps.items():
        component_path = output_dir / f"{name}_heatmap.png"
        Image.fromarray(colorize_heatmap(values)).save(component_path, compress_level=2)
        paths[f"{name}_heatmap"] = component_path
    return {name: str(path.resolve()) for name, path in paths.items()}


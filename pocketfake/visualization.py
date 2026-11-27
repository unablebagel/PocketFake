"""Forensic heatmap and overlay rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOP_BOX = (255, 214, 0)  # the most suspicious box: yellow and thicker, so "check this first" is obvious
OTHER_BOX = (255, 255, 255)


def draw_ranked_boxes(image: Image.Image, regions: list[dict[str, Any]], prefix: str) -> None:
    """Outline regions in rank order with a numbered badge (prefix + rank) sized to the photo.

    Labels scale with the image so they stay readable when a 12-24 MP overlay is shown a few hundred
    pixels wide. Box 1 is drawn last, on top, in yellow with a thicker line; the rank is always in the
    badge as text, so colour is never the only cue.
    """
    draw = ImageDraw.Draw(image)
    width, height = image.size
    font = ImageFont.load_default(size=max(16, min(width, height) // 28))
    pad = max(4, font.size // 5)
    for number, region in reversed(list(enumerate(regions, start=1))):
        x1, y1, x2, y2 = region["bbox"]
        colour = TOP_BOX if number == 1 else OTHER_BOX
        line = max(3, min(width, height) // (180 if number == 1 else 360))
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=colour, width=line)
        text = f"{prefix}{number}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        badge_w, badge_h = right - left + 2 * pad, bottom - top + 2 * pad
        bx = min(max(0, x1), width - badge_w)
        by = y1 - badge_h if y1 - badge_h >= 0 else min(y1, height - badge_h)  # above the box if it fits
        draw.rectangle((bx, by, bx + badge_w, by + badge_h), fill=colour, outline=(0, 0, 0), width=2)
        draw.text((bx + pad - left, by + pad - top), text, fill=(0, 0, 0), font=font)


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
    draw_ranked_boxes(overlay_image, regions, "R")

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


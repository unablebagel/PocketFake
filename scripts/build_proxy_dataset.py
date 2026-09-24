"""Synthesize Clean Up-like object removals with LaMa to train the learned patch detector.

Apple Clean Up cannot be scripted, so training uses a proxy from the same model family (local
inpainting, not text-to-image diffusion). Each removal mimics the traits measured on the Apple
pairs: the network runs on a context crop at reduced resolution, the result is upsampled, and it
is feathered into the frame with a soft halo. Each composite is then written twice: once as a
native high-quality JPEG, and once as a messaging-app style 1280 px re-encode.

Apple cases are never used as sources, so evaluation on them stays out-of-scene.

Requires the optional learned dependencies (torch) and models/big-lama.pt.
Usage: python scripts/build_proxy_dataset.py --output output/proxy [--per-image 3]
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch

REPOSITORY = Path(__file__).resolve().parents[1]
EXCLUDED_SOURCES = {"apple"}


def source_images(root: Path) -> list[Path]:
    paths = []
    for path in sorted(root.glob("dataset/*/*/original.*")):
        if path.parts[-3] not in EXCLUDED_SOURCES:
            paths.append(path)
    return paths


def random_object_mask(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Union of rotated ellipses with an optional tall 'person' body, 0.4% to 6% of the frame."""
    target = rng.uniform(0.004, 0.06) * width * height
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = rng.uniform(0.15, 0.85) * width, rng.uniform(0.2, 0.9) * height
    scale = math.sqrt(target / math.pi)
    tall = rng.random() < 0.4
    mask = np.zeros((height, width), dtype=bool)
    for _ in range(int(rng.integers(2, 6))):
        rx = scale * rng.uniform(0.35, 0.9) * (0.55 if tall else 1.0)
        ry = scale * rng.uniform(0.35, 0.9) * (1.8 if tall else 1.0)
        ox, oy = rng.normal(0, 0.35 * scale), rng.normal(0, 0.5 * scale)
        angle = rng.uniform(0, math.pi)
        dx, dy = x - (cx + ox), y - (cy + oy)
        u = dx * math.cos(angle) + dy * math.sin(angle)
        v = -dx * math.sin(angle) + dy * math.cos(angle)
        mask |= (u / rx) ** 2 + (v / ry) ** 2 <= 1.0
    image = Image.fromarray(np.uint8(mask) * 255).filter(ImageFilter.GaussianBlur(max(2, scale * 0.08)))
    return np.asarray(image) > 127


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    # A box blur is O(1) per pixel regardless of radius (MaxFilter is O(radius^2)), and any
    # nonzero response marks a pixel within the square neighbourhood of the mask.
    image = Image.fromarray(np.uint8(mask) * 255)
    return np.asarray(image.filter(ImageFilter.BoxBlur(radius))) > 0


def lama_inpaint(model, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    pad_h, pad_w = (-height) % 8, (-width) % 8
    image = torch.from_numpy(rgb).float().permute(2, 0, 1)[None] / 255.0
    hole = torch.from_numpy(mask.astype(np.float32))[None, None]
    image = torch.nn.functional.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
    hole = torch.nn.functional.pad(hole, (0, pad_w, 0, pad_h), mode="reflect")
    with torch.inference_mode():
        result = model(image, hole)[0, :, :height, :width]
    return np.clip(result.permute(1, 2, 0).numpy() * 255.0, 0, 255)


def synthesize_removal(model, rgb: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    height, width = rgb.shape[:2]
    mask = random_object_mask(width, height, rng)
    ys, xs = np.nonzero(mask)
    box_w, box_h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    context = rng.uniform(2.0, 3.2)
    side = int(max(box_w, box_h) * context)
    x1 = int(np.clip((xs.min() + xs.max()) / 2 - side / 2, 0, max(0, width - side)))
    y1 = int(np.clip((ys.min() + ys.max()) / 2 - side / 2, 0, max(0, height - side)))
    x2, y2 = min(width, x1 + side), min(height, y1 + side)
    crop, crop_mask = rgb[y1:y2, x1:x2], mask[y1:y2, x1:x2]
    grow = max(2, int(0.02 * side))
    hole = _dilate(crop_mask, grow)
    # On-device inpainting runs at a fixed working size; the result is upsampled into the frame.
    working = int(rng.choice([384, 512, 768]))
    factor = min(1.0, working / max(crop.shape[:2]))
    size = (max(8, int(crop.shape[1] * factor)), max(8, int(crop.shape[0] * factor)))
    small = np.asarray(Image.fromarray(crop).resize(size, Image.Resampling.BICUBIC))
    small_hole = np.asarray(Image.fromarray(np.uint8(hole) * 255).resize(size, Image.Resampling.NEAREST)) > 0
    generated = lama_inpaint(model, small, small_hole)
    generated = np.asarray(
        Image.fromarray(np.uint8(generated)).resize((crop.shape[1], crop.shape[0]), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    feather = rng.uniform(0.01, 0.04) * side
    alpha = np.asarray(
        Image.fromarray(np.uint8(_dilate(hole, int(feather))) * 255).filter(ImageFilter.GaussianBlur(feather)),
        dtype=np.float32,
    ) / 255.0
    alpha = np.maximum(alpha, hole.astype(np.float32))
    composite = rgb.astype(np.float32).copy()
    composite[y1:y2, x1:x2] = alpha[..., None] * generated + (1 - alpha[..., None]) * crop
    full_alpha = np.zeros((height, width), dtype=np.float32)
    full_alpha[y1:y2, x1:x2] = alpha
    return np.uint8(np.clip(np.round(composite), 0, 255)), full_alpha


def encode(rgb: np.ndarray, alpha: np.ndarray, variant: str, rng: np.random.Generator):
    image = Image.fromarray(rgb)
    alpha_image = Image.fromarray(np.uint8(np.round(alpha * 255)))
    if variant == "shared":
        scale = 1280 / max(image.size)
        if scale < 1:
            size = (round(image.width * scale), round(image.height * scale))
            image = image.resize(size, Image.Resampling.LANCZOS)
            alpha_image = alpha_image.resize(size, Image.Resampling.BILINEAR)
        quality, progressive = int(rng.integers(75, 91)), bool(rng.random() < 0.7)
    else:
        quality, progressive = int(rng.integers(90, 98)), False
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality, subsampling=2, progressive=progressive)
    return buffer.getvalue(), alpha_image, quality


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=REPOSITORY / "output" / "proxy")
    parser.add_argument("--model", type=Path, default=REPOSITORY / "models" / "big-lama.pt")
    parser.add_argument("--per-image", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    model = torch.jit.load(str(args.model), map_location="cpu").eval()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for source in source_images(REPOSITORY):
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(source)).convert("RGB"))
        stem = f"{source.parts[-3]}_{source.parts[-2]}"
        for index in range(args.per_image):
            composite, alpha = synthesize_removal(model, rgb, rng)
            for variant in ("native", "shared"):
                data, alpha_image, quality = encode(composite, alpha, variant, rng)
                name = f"{stem}_{index}_{variant}"
                (args.output / f"{name}.jpg").write_bytes(data)
                alpha_image.save(args.output / f"{name}_alpha.png")
                manifest.append({"image": f"{name}.jpg", "alpha": f"{name}_alpha.png", "source": str(source),
                                 "variant": variant, "quality": quality})
            print(f"{stem} #{index}: mask {float(np.mean(alpha > 0.5)):.2%}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

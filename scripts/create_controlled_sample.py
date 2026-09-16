"""Create a reproducible surrogate localized-edit sample and ground-truth mask."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageDraw


def main() -> None:
    output = Path("samples")
    output.mkdir(exist_ok=True)
    rng = np.random.default_rng(4281)
    height, width = 256, 320
    y, x = np.mgrid[0:height, 0:width]
    background = np.zeros((height, width, 3), dtype=np.float32)
    background[..., 0] = 0.70 + 0.12 * np.sin(x / 13.0) + 0.06 * np.cos(y / 7.0)
    background[..., 1] = 0.66 + 0.10 * np.sin(x / 15.0 + y / 31.0)
    background[..., 2] = 0.60 + 0.09 * np.cos(y / 11.0)
    background += rng.normal(0, 0.022, background.shape)
    source = Image.fromarray(np.uint8(np.clip(background * 255, 0, 255)))
    draw = ImageDraw.Draw(source)
    draw.rounded_rectangle((54, 48, 267, 211), radius=14, fill=(218, 213, 204), outline=(64, 62, 59), width=5)
    draw.rounded_rectangle((77, 70, 244, 190), radius=9, fill=(184, 180, 172), outline=(102, 98, 91), width=3)
    draw.rectangle((105, 92, 217, 172), fill=(70, 104, 129), outline=(24, 32, 39), width=4)
    draw.ellipse((185, 105, 202, 122), fill=(24, 30, 34))
    draw.ellipse((185, 130, 202, 147), fill=(24, 30, 34))
    authentic = np.asarray(source, dtype=np.int16)
    authentic = np.clip(authentic + rng.normal(0, 4.0, authentic.shape), 0, 255).astype(np.uint8)

    edited = Image.fromarray(authentic)
    synthesized = Image.new("RGB", (112, 80), (226, 224, 219))
    synth_arr = np.asarray(synthesized, dtype=np.int16)
    smooth_gradient = np.linspace(-7, 7, synth_arr.shape[0], dtype=np.float32)[:, None, None]
    synth_arr = np.clip(synth_arr + smooth_gradient + rng.normal(0, 0.7, synth_arr.shape), 0, 255).astype(np.uint8)
    synthesized = Image.fromarray(synth_arr).filter(ImageFilter.GaussianBlur(1.4))
    edited.paste(synthesized, (105, 92))
    edited = edited.filter(ImageFilter.GaussianBlur(0.15))
    edited.save(output / "controlled_localized_edit.jpg", quality=92, subsampling=0)
    Image.fromarray(authentic).save(output / "controlled_original.jpg", quality=92, subsampling=0)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[92:172, 105:217] = 255
    Image.fromarray(mask, mode="L").save(output / "controlled_ground_truth.png")


if __name__ == "__main__":
    main()


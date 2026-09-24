"""Probe whether single-image pixel statistics separate an edit from its surroundings.

For every paired case, the reference mask is derived from the original, and each blind signal is
computed from the edited image alone on a 16-pixel block grid. Two AUROCs are reported: fill blocks
against the whole image, and fill blocks against a same-scene ring just outside the blend halo.
An AUROC near 0.5 means no separation; below 0.5 means the effect runs the opposite way. A signal
is only useful if it lands on the same side of 0.5 for every case.

Usage: python scripts/probe_blind_signals.py dataset/apple [--case case_B001 ...]
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genedittrace.pair import align_original_to_edit, derive_reference_mask

BLOCK = 16


def _blocks(values: np.ndarray, size: int = BLOCK) -> np.ndarray:
    height, width = values.shape[:2]
    values = values[: height // size * size, : width // size * size]
    return values.reshape(height // size, size, width // size, size).swapaxes(1, 2)


def _block_mean(values: np.ndarray) -> np.ndarray:
    return _blocks(values).mean(axis=(2, 3))


def _laplacian(y: np.ndarray) -> np.ndarray:
    result = np.zeros_like(y)
    result[1:-1, 1:-1] = 4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]
    return result


def _gaussian(y: np.ndarray, sigma: float) -> np.ndarray:
    radius = int(3 * sigma)
    kernel = np.exp(-np.arange(-radius, radius + 1) ** 2 / (2 * sigma**2))
    kernel /= kernel.sum()
    padded = np.pad(y, radius, mode="reflect")
    rows = sum(k * padded[:, i : i + y.shape[1]] for i, k in enumerate(kernel))
    return sum(k * rows[i : i + y.shape[0], :] for i, k in enumerate(kernel))


def recompression_change(raw: Image.Image, image: Image.Image, ycc: np.ndarray) -> np.ndarray | None:
    """Luma change after re-encoding with the file's own quantization tables (JPEG idempotency)."""
    if raw.format != "JPEG":
        return None
    tables = raw.quantization
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", qtables=[tables[key] for key in sorted(tables)], subsampling=2)
    again = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("YCbCr"), dtype=np.float32)
    return _block_mean(np.abs(ycc[..., 0] - again[..., 0]))


def high_frequency_energy(ycc: np.ndarray) -> np.ndarray:
    return np.log(_block_mean(_laplacian(ycc[..., 0]) ** 2) + 1e-3)


def band_limit(ycc: np.ndarray) -> np.ndarray:
    """Fine detail relative to sigma-2 structure; generated-then-upscaled content should be low."""
    y = ycc[..., 0]
    fine = _block_mean(_laplacian(y) ** 2)
    coarse = _block_mean(_laplacian(_gaussian(y, 2.0)) ** 2)
    return np.log(fine + 1e-3) - np.log(coarse + 1e-3)


def noise_level(ycc: np.ndarray) -> np.ndarray:
    """Robust per-block median of an Immerkaer-style second-difference noise operator."""
    y = ycc[..., 0]
    response = np.zeros_like(y)
    response[1:-1, 1:-1] = (
        y[:-2, :-2] + y[:-2, 2:] + y[2:, :-2] + y[2:, 2:]
        - 2 * (y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:])
        + 4 * y[1:-1, 1:-1]
    )
    blocks = _blocks(np.abs(response))
    return np.log(np.median(blocks.reshape(*blocks.shape[:2], -1), axis=2) + 1e-2)


def chroma_to_luma_detail(ycc: np.ndarray) -> np.ndarray:
    luma = _block_mean(_laplacian(ycc[..., 0]) ** 2) + 1e-2
    chroma = _block_mean(_laplacian(ycc[..., 1]) ** 2 + _laplacian(ycc[..., 2]) ** 2) + 1e-2
    return np.log(chroma) - np.log(luma)


def resampling_periodicity(ycc: np.ndarray) -> np.ndarray:
    """Kirchner fixed-predictor p-map; per 32-pixel block, spectral peak over median."""
    y = ycc[..., 0]
    prediction = np.zeros_like(y)
    prediction[1:-1, 1:-1] = 0.5 * (y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]) - 0.25 * (
        y[:-2, :-2] + y[:-2, 2:] + y[2:, :-2] + y[2:, 2:]
    )
    blocks = _blocks(np.exp(-np.abs(y - prediction) / 2.0), 2 * BLOCK)
    window = np.outer(np.hanning(2 * BLOCK), np.hanning(2 * BLOCK))
    result = np.zeros(blocks.shape[:2], dtype=np.float32)
    for row in range(blocks.shape[0]):
        for column in range(blocks.shape[1]):
            block = blocks[row, column]
            power = np.abs(np.fft.fft2((block - block.mean()) * window))
            power[0, 0] = 0.0
            result[row, column] = np.log(power.max() / (np.median(power) + 1e-6))
    return np.kron(result, np.ones((2, 2), dtype=np.float32))


SIGNALS = {
    "recompression_change": None,
    "high_frequency_energy": high_frequency_energy,
    "band_limit": band_limit,
    "noise_level": noise_level,
    "chroma_to_luma_detail": chroma_to_luma_detail,
    "resampling_periodicity": resampling_periodicity,
}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores, labels = scores.ravel(), labels.ravel()
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(1, len(scores) + 1)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / max(1, positives * negatives))


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    image = Image.fromarray(np.uint8(mask) * 255)
    return np.asarray(image.filter(ImageFilter.MaxFilter(2 * radius + 1))) > 0


def probe_case(case: Path) -> dict[str, tuple[float, float]] | None:
    edited_path = next(iter(sorted(case.glob("edited.*"))), None)
    original_path = next(iter(sorted(case.glob("original.*"))), None)
    if edited_path is None or original_path is None:
        return None
    raw = Image.open(edited_path)
    edited = ImageOps.exif_transpose(raw).convert("RGB")
    original = np.asarray(ImageOps.exif_transpose(Image.open(original_path)).convert("RGB"))
    aligned, _ = align_original_to_edit(original, np.asarray(edited))
    mask, _, _ = derive_reference_mask(aligned, np.asarray(edited))
    fill = _block_mean(mask.astype(np.float32)) > 0.5
    # Skip two blocks of blend halo, then compare against the next ten blocks of the same scene.
    ring = _dilate(fill, 12) & ~_dilate(fill, 2)
    ycc = np.asarray(edited.convert("YCbCr"), dtype=np.float32)
    results = {}
    for name, function in SIGNALS.items():
        values = recompression_change(raw, edited, ycc) if function is None else function(ycc)
        if values is None:
            continue
        rows, columns = min(values.shape[0], fill.shape[0]), min(values.shape[1], fill.shape[1])
        values, labels, near = values[:rows, :columns], fill[:rows, :columns], ring[:rows, :columns]
        local = labels | near
        results[name] = (auroc(values, labels), auroc(values[local], labels[local]))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="dataset source folder, e.g. dataset/apple")
    parser.add_argument("--case", action="append", help="limit to these case folder names")
    args = parser.parse_args()
    cases = [path for path in sorted(args.source.iterdir()) if path.is_dir()]
    if args.case:
        cases = [path for path in cases if path.name in set(args.case)]
    print(f"{'case':12s} {'signal':24s} {'AUROC all':>10s} {'AUROC ring':>11s}")
    for case in cases:
        try:
            results = probe_case(case)
        except ValueError as error:
            print(f"{case.name:12s} skipped: {error}")
            continue
        if results is None:
            continue
        for name, (whole, local) in results.items():
            print(f"{case.name:12s} {name:24s} {whole:10.3f} {local:11.3f}")


if __name__ == "__main__":
    main()

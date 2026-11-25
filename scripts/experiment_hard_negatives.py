"""Ablation: does hard-negative mining lower false alarms on untouched iPhone photos?

scripts/train_patch_head.py samples 1600 random patches from each untouched photo, out of about
125,000. The image score is the mean of the top 0.25% of patches, so the few clean patches that
decide it are almost never trained on. This experiment adds them:

  1. Fit the usual heads on the cached random rows (leave-one-case-out, cross-fitted untouched).
  2. Score every untouched photo, and every pair's original, with a head that never saw it, and
     keep its highest-scoring patches as extra negatives ("mined" rows).
  3. Refit with the mined rows and repeat the evaluation of train_patch_head.py.

Variants: base (no mined rows), U (mined from untouched photos), UO (untouched photos and pair
originals). A photo's mined rows are left out of any head that scores that photo.

Everything runs on the GPU when there is one. Feature extraction and scoring follow
pocketfake.learned (same float16 rounding); --selftest compares them on one photo.

Usage: python scripts/experiment_hard_negatives.py [--selftest]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pocketfake.learned.analysis import _rank, find_learned_regions
from pocketfake.learned.detector import PatchHead, image_score, score_map, smooth_patches
from pocketfake.learned.features import (CONTEXT_INNER, CONTEXT_OUTER, PATCH, TILE, _MEAN, _STD,
                                         DinoPatchFeatures, patch_labels)
from render_held_out_cases import CANDIDATE_RANK, evaluate
from train_patch_head import (APPLE, REPOSITORY, _load, auroc, camera_native, group, load_pair,
                              other_originals, untouched_photos)

BACKBONE = "dinov2_vitb14"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VARIANTS = {"base": ("rand",), "U": ("rand", "mined_untouched"), "UO": ("rand", "mined_untouched", "mined_original")}
FOLDS = 4
CHUNK = 32768


# ---------------------------------------------------------------- features and scoring (GPU)

@torch.inference_mode()
def gpu_features(extractor: DinoPatchFeatures, rgb: np.ndarray):
    """Patch grid, ring mean and image mean as float32 GPU tensors, rounded to float16 where
    pocketfake.learned.features stores float16."""
    rows, columns = extractor.grid_shape(*rgb.shape[:2])
    normalized = (rgb[: rows * PATCH, : columns * PATCH].astype(np.float32) / 255.0 - _MEAN) / _STD
    grid = torch.zeros((rows, columns, extractor.dims), device=DEVICE)
    step = TILE // PATCH
    full, rest = [], []
    for row in range(0, rows, step):
        for column in range(0, columns, step):
            tile = (row, column, min(step, rows - row), min(step, columns - column))
            (full if tile[2] == step and tile[3] == step else rest).append(tile)

    def run(batch):
        blocks = np.stack([normalized[r * PATCH : (r + h) * PATCH, c * PATCH : (c + w) * PATCH].transpose(2, 0, 1)
                           for r, c, h, w in batch])
        outputs = extractor.model.get_intermediate_layers(
            torch.from_numpy(np.ascontiguousarray(blocks)).to(DEVICE), n=list(extractor.layers), reshape=True)
        stacked = torch.cat(list(outputs), dim=1).permute(0, 2, 3, 1)
        for index, (r, c, h, w) in enumerate(batch):
            grid[r : r + h, c : c + w] = stacked[index]

    for start in range(0, len(full), 8):
        run(full[start : start + 8])
    for tile in rest:
        run([tile])
    grid = grid.half().float()

    def bounds(size, radius):
        index = torch.arange(size, device=DEVICE)
        return (index - radius).clamp(0, size), (index + radius + 1).clamp(0, size)

    def box(integral, radius):
        (y0, y1), (x0, x1) = bounds(rows, radius), bounds(columns, radius)
        return integral[y1][:, x1] - integral[y0][:, x1] - integral[y1][:, x0] + integral[y0][:, x0]

    def integral_of(values):
        result = torch.zeros((rows + 1, columns + 1, values.shape[2]), dtype=torch.float64, device=DEVICE)
        result[1:, 1:] = values.cumsum(0).cumsum(1)
        return result

    ones = integral_of(torch.ones((rows, columns, 1), dtype=torch.float64, device=DEVICE))
    count = box(ones, CONTEXT_OUTER) - box(ones, CONTEXT_INNER)
    ring = torch.empty_like(grid)
    for start in range(0, extractor.dims, 256):
        integral = integral_of(grid[..., start : start + 256].double())
        ring[..., start : start + 256] = ((box(integral, CONTEXT_OUTER) - box(integral, CONTEXT_INNER)) / count).float()
    ring = ring.half().float()
    image_mean = grid.double().reshape(-1, extractor.dims).mean(0).float()
    return grid, ring, image_mean


def _rows(features, where=None) -> torch.Tensor:
    grid, ring, image_mean = features
    raw, around = (grid, ring) if where is None else (grid[where], ring[where])
    return torch.cat([raw, raw - around, raw - image_mean], dim=-1).half()


@torch.inference_mode()
def gpu_scores(features, heads: list[tuple]) -> list[np.ndarray]:
    """Patch-probability map of one image for each head (mean, scale, weights, bias)."""
    grid, ring, image_mean = features
    rows, columns, _ = grid.shape
    maps = [torch.empty((rows, columns), device=DEVICE) for _ in heads]
    for start in range(0, rows, 48):
        block = _rows((grid[start : start + 48], ring[start : start + 48], image_mean)).float()
        block = block.reshape(-1, block.shape[-1])
        for index, (mean, scale, weights, bias) in enumerate(heads):
            logits = ((block - mean) / scale) @ weights + bias
            maps[index][start : start + 48] = torch.sigmoid(logits.clamp(-30, 30)).reshape(-1, columns)
    return [m.cpu().numpy() for m in maps]


# ---------------------------------------------------------------- head fitting (GPU)

class Rows:
    """Training rows on the GPU with, per row, the image it came from and how it was chosen."""

    def __init__(self):
        self.x = None
        self.y = np.zeros(0, dtype=np.float32)
        self.source = np.zeros(0, dtype=object)
        self.kind = np.zeros(0, dtype=object)

    def add(self, blocks: list[tuple[np.ndarray, np.ndarray, str, str]]) -> None:
        x = torch.from_numpy(np.concatenate([b[0] for b in blocks])).to(DEVICE)
        self.x = x if self.x is None else torch.cat([self.x, x])
        self.y = np.concatenate([self.y, *[b[1].astype(np.float32) for b in blocks]])
        self.source = np.concatenate([self.source, *[np.full(len(b[1]), b[2], dtype=object) for b in blocks]])
        self.kind = np.concatenate([self.kind, *[np.full(len(b[1]), b[3], dtype=object) for b in blocks]])

    def select(self, kinds: tuple[str, ...], without: set[str]) -> np.ndarray:
        return np.flatnonzero(np.isin(self.kind, kinds) & ~np.isin(self.source, list(without)))


def fit(rows: Rows, index: np.ndarray, l2: float = 1e-2, steps: int = 200) -> tuple:
    """The objective of PatchHead.fit (class-balanced L2 logistic regression, L-BFGS), in row
    chunks on the GPU."""
    chosen = torch.from_numpy(index).to(DEVICE)
    y = torch.from_numpy(rows.y[index]).to(DEVICE)
    positive = float(y.mean())
    sample_weight = torch.where(y > 0.5, 0.5 / max(positive, 1e-6), 0.5 / max(1 - positive, 1e-6)) / len(index)
    dims = rows.x.shape[1]
    total = torch.zeros(dims, dtype=torch.float64, device=DEVICE)
    for start in range(0, len(index), CHUNK):
        total += rows.x[chosen[start : start + CHUNK]].double().sum(0)
    mean = total / len(index)
    squares = torch.zeros_like(total)
    for start in range(0, len(index), CHUNK):
        squares += ((rows.x[chosen[start : start + CHUNK]].double() - mean) ** 2).sum(0)
    mean, scale = mean.float(), (torch.sqrt(squares / len(index)) + 1e-6).float()
    w = torch.zeros(dims, device=DEVICE, requires_grad=True)
    b = torch.zeros(1, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        gradient_w, gradient_b = torch.zeros_like(w), torch.zeros_like(b)
        loss = torch.zeros((), device=DEVICE)
        with torch.no_grad():
            for start in range(0, len(index), CHUNK):
                x = (rows.x[chosen[start : start + CHUNK]].float() - mean) / scale
                logits = x @ w + b
                target, weight = y[start : start + CHUNK], sample_weight[start : start + CHUNK]
                loss += (weight * torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, target, reduction="none")).sum()
                residual = weight * (torch.sigmoid(logits) - target)
                gradient_w += x.T @ residual
                gradient_b += residual.sum()
            loss += l2 * (w * w).sum()
            gradient_w += 2 * l2 * w
        w.grad, b.grad = gradient_w, gradient_b
        return loss

    optimizer.step(closure)
    return mean, scale, w.detach(), b.detach()


def fit_all(rows: Rows, kinds: tuple[str, ...], cases: list[str], photos: list[str], path: Path) -> dict:
    """Leave-one-case-out heads, cross-fitted untouched-fold heads and the final head (cached)."""
    if path.is_file():
        return torch.load(path, map_location=DEVICE)
    started = time.time()
    heads = {"case": {}, "fold": {}}
    for case in cases:
        heads["case"][case] = fit(rows, rows.select(kinds, {case}))
    for fold in range(FOLDS):
        heads["fold"][fold] = fit(rows, rows.select(kinds, {p for i, p in enumerate(photos) if i % FOLDS == fold}))
    heads["final"] = fit(rows, rows.select(kinds, set()))
    torch.save(heads, path)
    print(f"  fitted {len(cases) + FOLDS + 1} heads on {kinds} in {time.time() - started:.0f}s", flush=True)
    return heads


def to_patch_head(head: tuple, metadata: dict) -> PatchHead:
    mean, scale, weights, bias = head
    return PatchHead(mean.cpu().numpy(), scale.cpu().numpy(), weights.cpu().numpy(), float(bias.item()), metadata)


# ---------------------------------------------------------------- experiment

def mine(features, head: tuple, share: float, most: int) -> tuple[np.ndarray, float]:
    """Context rows of the highest-scoring patches of a clean image, and its image score."""
    probabilities = gpu_scores(features, [head])[0]
    smoothed = smooth_patches(probabilities)
    count = int(np.clip(share * smoothed.size, 64, most))
    order = np.argsort(smoothed.ravel())[::-1][:count]
    where = np.unravel_index(np.sort(order), smoothed.shape)
    where = tuple(torch.from_numpy(axis).to(DEVICE) for axis in where)
    return _rows(features, where).cpu().numpy(), image_score(probabilities)


def selftest(extractor: DinoPatchFeatures, head_path: Path) -> None:
    path = min(untouched_photos(), key=lambda p: p.stat().st_size)
    rgb = _load(path)
    head = PatchHead.load(head_path)
    reference = score_map(extractor, head, rgb)
    gpu_head = tuple(torch.from_numpy(np.asarray(v, dtype=np.float32)).to(DEVICE)
                     for v in (head.mean, head.scale, head.weights, [head.bias]))
    ours = gpu_scores(gpu_features(extractor, rgb), [gpu_head])[0]
    print(f"selftest on {path.name} {rgb.shape}: max |difference| {np.abs(ours - reference).max():.5f}, "
          f"image score {image_score(ours):.4f} vs {image_score(reference):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=REPOSITORY / "output" / "vitb" / "context_rows")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "output" / "hardneg")
    parser.add_argument("--share", type=float, default=0.01, help="fraction of a clean image's patches to mine")
    parser.add_argument("--most", type=int, default=800, help="cap on mined patches per image")
    parser.add_argument("--selftest", type=Path, help="compare GPU scoring with pocketfake on one photo using this head")
    args = parser.parse_args()
    torch.manual_seed(0)
    extractor = DinoPatchFeatures(BACKBONE)
    if args.selftest:
        selftest(extractor, args.selftest)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "mined").mkdir(exist_ok=True)
    (args.output / "maps").mkdir(exist_ok=True)

    case_dirs = [c for c in sorted(APPLE.glob("case_*")) if list(c.glob("original.*")) and list(c.glob("edited.*"))]
    photo_paths = untouched_photos()
    cases, photos = [c.name for c in case_dirs], [p.name for p in photo_paths]
    fold_of = {name: i % FOLDS for i, name in enumerate(photos)}
    print(f"{len(cases)} pairs, {len(photos)} untouched photos, device {DEVICE}", flush=True)

    rows = Rows()
    blocks = []
    for case in cases:
        for part in ("edited", "original"):
            data = np.load(args.cache / f"{case}_{part}.npz")
            blocks.append((data["features"], data["labels"], case, "rand"))
    for path in photo_paths:
        data = np.load(args.cache / f"untouched_{path.stem}.npz")
        blocks.append((data["features"], data["labels"], path.name, "rand"))
    rows.add(blocks)
    del blocks
    print(f"{len(rows.y)} cached rows", flush=True)

    heads = {"base": fit_all(rows, VARIANTS["base"], cases, photos, args.output / "heads_base.pt")}

    # Mining pass: each clean image is scored by a head that never trained on it.
    started = time.time()
    mined = []
    jobs = [("mined_untouched", path.name, path) for path in photo_paths]
    jobs += [("mined_original", case.name, case) for case in case_dirs]
    for kind, name, path in jobs:
        target = args.output / "mined" / f"{kind}_{Path(name).stem}.npz"
        if not target.is_file():
            if kind == "mined_untouched":
                image, head = _load(path), heads["base"]["fold"][fold_of[name]]
            else:
                image, head = load_pair(path)[1], heads["base"]["case"][name]
            features, score = mine(gpu_features(extractor, image), head, args.share, args.most)
            np.savez(target, features=features, score=score)
            print(f"  mined {name}: {len(features)} rows, image score {score:.4f} ({time.time() - started:.0f}s)", flush=True)
        features = np.load(target)["features"]
        mined.append((features, np.zeros(len(features), dtype=np.float32), name, kind))
    rows.add(mined)
    del mined
    print(f"{len(rows.y)} rows with mined negatives", flush=True)
    for name in ("U", "UO"):
        heads[name] = fit_all(rows, VARIANTS[name], cases, photos, args.output / f"heads_{name}.pt")
    rows.x = None
    torch.cuda.empty_cache()
    for name in ("U", "UO"):
        metadata = {"backbone": BACKBONE, "experiment": f"hard-negative mining, variant {name}"}
        to_patch_head(heads[name]["final"], metadata).save(args.output / f"head_{name}.npz")
        (args.output / f"loo_heads_{name}").mkdir(exist_ok=True)
        for case in cases:
            to_patch_head(heads[name]["case"][case], {**metadata, "held_out": case}).save(
                args.output / f"loo_heads_{name}" / f"{case}.npz")

    # Evaluation pass, as in train_patch_head.py: one feature extraction per image, all variants.
    names = list(VARIANTS)
    started = time.time()
    for case in case_dirs:
        target = args.output / "maps" / f"{case.name}.npz"
        if target.is_file():
            continue
        edited, original, mask = load_pair(case)
        chosen = [heads[name]["case"][case.name] for name in names]
        edited_maps = gpu_scores(gpu_features(extractor, edited), chosen)
        original_maps = gpu_scores(gpu_features(extractor, original), chosen)
        np.savez_compressed(target, mask=mask, native=camera_native(next(iter(sorted(case.glob("original.*"))))),
                            **{f"edited_{n}": m for n, m in zip(names, edited_maps)},
                            **{f"original_{n}": m for n, m in zip(names, original_maps)})
        print(f"  scored {case.name} ({time.time() - started:.0f}s)", flush=True)
    for path in photo_paths:
        target = args.output / "maps" / f"untouched_{path.stem}.npz"
        if target.is_file():
            continue
        chosen = [heads[name]["fold"][fold_of[path.name]] for name in names]
        maps = gpu_scores(gpu_features(extractor, _load(path)), chosen)
        np.savez_compressed(target, native=camera_native(path), **dict(zip(names, maps)))
        print(f"  scored untouched {path.name} ({time.time() - started:.0f}s)", flush=True)
    for path in other_originals():
        target = args.output / "maps" / f"other_{path.parts[-3]}_{path.parts[-2]}.npz"
        if target.is_file():
            continue
        maps = gpu_scores(gpu_features(extractor, _load(path)), [heads[name]["final"] for name in names])
        np.savez_compressed(target, **dict(zip(names, maps)))
        print(f"  scored {path.parts[-3]}/{path.parts[-2]} ({time.time() - started:.0f}s)", flush=True)

    report = {name: summarize(args.output / "maps", name, cases, photo_paths) for name in names}
    (args.output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in names:
        print(name, json.dumps(report[name]["held_out"], indent=1))


def summarize(maps: Path, name: str, cases: list[str], photo_paths: list[Path]) -> dict:
    """The record of train_patch_head.py plus the region counts of render_held_out_cases.py."""
    other = [smooth_patches(np.load(p)[name]) for p in sorted(maps.glob("other_*.npz"))]
    untouched, untouched_score, untouched_group = {}, {}, {}
    for path in photo_paths:
        data = np.load(maps / f"untouched_{path.stem}.npz")
        untouched[path.name] = smooth_patches(data[name])
        untouched_score[path.name] = round(image_score(data[name]), 4)
        untouched_group[path.name] = group("native", bool(data["native"]))
    other_threshold = float(np.quantile(np.concatenate([m.ravel() for m in other]), 0.999))
    threshold = float(np.quantile(np.concatenate([m.ravel() for m in other + list(untouched.values())]), 0.999))
    false_alarms = {key: bool(find_learned_regions(m, other_threshold)) for key, m in untouched.items()}
    per_case = {}
    for case in cases:
        data = np.load(maps / f"{case}.npz")
        mask, probabilities = data["mask"], data[f"edited_{name}"]
        smoothed = smooth_patches(probabilities)
        labels = patch_labels(mask.astype(np.float32), positive=0.5, negative=0.05)[: smoothed.shape[0], : smoothed.shape[1]]
        valid = labels >= 0
        per_case[case] = {
            "group": group("native", bool(data["native"])),
            "patch_auroc": round(auroc(smoothed[valid], labels[valid]), 4),
            "image_score_edited": round(image_score(probabilities), 4),
            "image_score_original": round(image_score(data[f"original_{name}"]), 4),
            **evaluate(smoothed, mask, find_learned_regions(smoothed, threshold),
                       find_learned_regions(_rank(smoothed), CANDIDATE_RANK)),
        }

    def section(group_name: str) -> dict:
        items = [v for v in per_case.values() if v["group"] == group_name]
        clean = np.asarray([untouched_score[k] for k in untouched if untouched_group[k] == group_name])
        alarms = [false_alarms[k] for k in untouched if untouched_group[k] == group_name]
        edited = np.asarray([v["image_score_edited"] for v in items])

        def separation(negative: np.ndarray) -> float:
            return round(auroc(np.r_[edited, negative], np.r_[np.ones(len(edited)), np.zeros(len(negative))]), 4)

        return {
            "cases": len(items),
            "mean_patch_auroc": round(float(np.mean([v["patch_auroc"] for v in items])), 4),
            "median_patch_auroc": round(float(np.median([v["patch_auroc"] for v in items])), 4),
            "top_candidate_on_edit": sum(v["top_candidate_hits"] for v in items),
            "top3_candidates_hit": sum(v["top3_candidates_hit"] for v in items),
            "peak_inside_edit": sum(v["peak_patch_inside_edit"] for v in items),
            "calibrated_regions_off_edit": sum(v["calibrated_regions"] - v["calibrated_hits"] for v in items),
            "image_auroc_edit_vs_own_original": separation(np.asarray([v["image_score_original"] for v in items])),
            "image_auroc_edit_vs_untouched_iphone": separation(clean),
            "untouched_iphone_false_alarms": f"{sum(alarms)}/{len(alarms)}",
            "median_untouched_image_score": round(float(np.median(clean)), 4),
        }

    return {"region_threshold": round(threshold, 4), "non_apple_threshold": round(other_threshold, 4),
            "held_out": {g: section(g) for g in ("native", "real_reshare")}, "per_case": per_case,
            "untouched_image_scores": untouched_score, "untouched_false_alarms": false_alarms}


if __name__ == "__main__":
    main()

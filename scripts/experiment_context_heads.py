"""Experiment: do within-image context features or an iPhone-only head localise iPhone-source edits better?

Two hypotheses from the 33-pair run, where held-out native patch AUROC was 0.98 for Samsung/Pixel-
source pairs but 0.79 for iPhone-source pairs:

  context   Foliage, asphalt and fine repetitive structure score high everywhere in an iPhone photo.
            Adding each patch's difference from its surroundings (a ring of patches around it) and
            from the whole-image mean lets the head ask "unlike the rest of this photo?" instead of
            only "looks like Apple fill?".
  iphone    Samsung-source pairs teach "Apple texture = fill", which misfires on photos that are
            Apple texture throughout. A head trained only on iPhone-source pairs (plus the untouched
            iPhone photos) avoids that shortcut.

Native files only, leave-one-case-out, same sampling as scripts/train_patch_head.py. Features are
standardized once over all rows; held-out rows get zero weight rather than being copied out.

Usage: python scripts/experiment_context_heads.py
       python scripts/experiment_context_heads.py --cases case_C00* --configs mixed_raw mixed_both            --render output/context_cases --output output/context_cases/summary.json
"""

from __future__ import annotations

import argparse
from fnmatch import fnmatch
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genedittrace.learned.analysis import _rank, _to_pixels, find_learned_regions
from genedittrace.learned.detector import smooth_patches
from genedittrace.learned.features import DinoPatchFeatures, context, feature_grid, patch_labels, with_context
from genedittrace.visualization import colorize_heatmap
from render_held_out_cases import CANDIDATE_RANK, SHEET_SIDE, _outline
from train_patch_head import APPLE, REPOSITORY, _load, _seed, auroc, load_pair, sample_rows, untouched_photos

BLOCKS = {"raw": 0, "ring": 1, "global": 2}
CONFIGS = {
    "mixed_raw": ("mixed", ("raw",)),
    "mixed_both": ("mixed", ("raw", "ring", "global")),
    "iphone_raw": ("iphone", ("raw",)),
    "iphone_both": ("iphone", ("raw", "ring", "global")),
}


class Fitter:
    """Class-balanced L2 logistic regression over globally standardized rows, selected by weight."""

    def __init__(self, parts: list[tuple[np.ndarray, np.ndarray]], l2: float):
        total = sum(len(labels) for _, labels in parts)
        sums = sum(features.astype(np.float64).sum(axis=0) for features, _ in parts)
        self.mean = (sums / total).astype(np.float32)
        squares = sum(((features.astype(np.float32) - self.mean) ** 2).sum(axis=0, dtype=np.float64) for features, _ in parts)
        self.scale = (np.sqrt(squares / total) + 1e-6).astype(np.float32)
        x = np.empty((total, len(self.mean)), dtype=np.float32)
        offset = 0
        for features, _ in parts:
            x[offset : offset + len(features)] = (features.astype(np.float32) - self.mean) / self.scale
            offset += len(features)
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(np.concatenate([labels for _, labels in parts]))
        self.l2 = l2

    def fit(self, include: np.ndarray, blocks: tuple[str, ...]) -> dict:
        dims = self.x.shape[1] // len(BLOCKS)
        # Blocks are used as a prefix (raw, or raw + ring + global), so the slice is a view, not a copy.
        assert list(blocks) == list(BLOCKS)[: len(blocks)]
        columns = np.arange(len(blocks) * dims)
        x = self.x[:, : len(columns)]
        mask = torch.from_numpy(include)
        positive = float(self.y[mask].mean())
        weight = torch.where(self.y > 0.5, 0.5 / positive, 0.5 / (1 - positive)) * mask / mask.sum()
        w = torch.zeros(x.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        optimizer = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = (weight * torch.nn.functional.binary_cross_entropy_with_logits(
                x @ w + b, self.y, reduction="none")).sum() + self.l2 * (w * w).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return {"columns": columns, "weights": w.detach().numpy(), "bias": float(b.item())}

    def predict(self, head: dict, features: np.ndarray) -> np.ndarray:
        columns = head["columns"]
        logits = ((features[:, : len(columns)] - self.mean[columns]) / self.scale[columns]) @ head["weights"] + head["bias"]
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


def localisation(smoothed: np.ndarray, labels: np.ndarray) -> dict:
    valid = labels >= 0
    truth = labels == 1
    top = _rank(smoothed) >= 0.98
    return {
        "patch_auroc": round(auroc(smoothed[valid], labels[valid]), 4),
        "top2pct_inside_edit": round(float((top & truth).sum() / max(1, top.sum())), 3),
        "peak_inside_edit": bool(truth[np.unravel_index(np.argmax(smoothed), smoothed.shape)]),
    }


def render(name: str, edited: np.ndarray, mask: np.ndarray, maps: dict[str, np.ndarray], scores: dict[str, dict],
           path: Path) -> None:
    """Edit with the true fill outlined in green, then one heatmap per head with its top-2% candidates."""
    height, width = edited.shape[:2]
    line = max(3, width // 400)
    ring = _outline(mask, line)
    panels = [("edited image, true edit in green", edited.copy())]
    panels[0][1][ring] = (0, 255, 0)
    for config, smoothed in maps.items():
        heat = _to_pixels(smoothed, height, width)
        alpha = (0.15 + 0.6 * heat)[..., None]
        overlay = np.uint8(np.clip(edited * (1 - alpha) + colorize_heatmap(heat) * alpha, 0, 255))
        overlay[ring] = (0, 255, 0)
        image = Image.fromarray(overlay)
        draw = ImageDraw.Draw(image)
        for number, region in enumerate(find_learned_regions(_rank(smoothed), CANDIDATE_RANK), start=1):
            x1, y1, x2, y2 = region["bbox"]
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=(255, 230, 0), width=line)
            draw.text((x1 + line, y1 + line), f"C{number}", fill=(255, 230, 0), font_size=max(14, width // 45),
                      stroke_width=2, stroke_fill=(0, 0, 0))
        result = scores[config]
        panels.append((f"{config}: AUROC {result['patch_auroc']:.3f}, hottest spot on edit: "
                       f"{'YES' if result['peak_inside_edit'] else 'no'}", np.asarray(image)))
    scale = min(1.0, SHEET_SIDE / max(height, width))
    size = (round(width * scale), round(height * scale))
    sheet = Image.new("RGB", (len(panels) * (size[0] + 20) - 20, size[1] + 70), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"{name} (held out) - green: true edit ({mask.mean():.1%} of frame); yellow C#: top-2% "
              f"candidates, ranked", fill=(0, 0, 0), font_size=18)
    for index, (title, panel) in enumerate(panels):
        left = index * (size[0] + 20)
        sheet.paste(Image.fromarray(panel).resize(size, Image.Resampling.LANCZOS), (left, 70))
        draw.text((left + 4, 40), title, fill=(0, 0, 0), font_size=16)
    sheet.save(path, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=REPOSITORY / "output" / "context_rows")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "output" / "context_experiment.json")
    parser.add_argument("--l2", type=float, default=1e-2)
    parser.add_argument("--cases", nargs="+", default=["case_*"], help="globs of the cases to hold out and score")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--render", type=Path, help="folder for side-by-side sheets of each held-out case")
    args = parser.parse_args()
    torch.manual_seed(0)
    args.cache.mkdir(parents=True, exist_ok=True)
    extractor = DinoPatchFeatures()

    cases = [case for case in sorted(APPLE.glob("case_*"))
             if list(case.glob("original.*")) and list(case.glob("edited.*"))]
    source = {case.name: Image.open(next(iter(sorted(case.glob("original.*"))))).getexif().get(271) for case in cases}
    iphone = {name for name, make in source.items() if make == "Apple"}
    print(f"{len(cases)} pairs ({len(iphone)} iPhone-source), extracting rows", flush=True)

    parts, owners = [], []
    for case in cases:
        loaded = {}

        def pair():
            if not loaded:
                loaded["pair"] = load_pair(case)
            return loaded["pair"]

        edit = sample_rows(extractor, args.cache, f"{case.name}_edited", lambda: pair()[0],
                        lambda shape: patch_labels(pair()[2].astype(np.float32), positive=0.5, negative=0.05)[: shape[0], : shape[1]],
                        _seed(case.name, "native"), 800, 1600)
        original = sample_rows(extractor, args.cache, f"{case.name}_original", lambda: pair()[1],
                               None, _seed(case.name, "original"), 0, 800)
        for features, labels in (edit, original):
            parts.append((features, labels))
            owners += [case.name] * len(labels)
    photos = untouched_photos()
    for path in photos:
        features, labels = sample_rows(extractor, args.cache, f"untouched_{path.stem}", lambda: _load(path),
                                       None, _seed(path.name, "native"), 0, 1600)
        parts.append((features, labels))
        owners += ["untouched"] * len(labels)
    owners = np.asarray(owners)
    fitter = Fitter(parts, args.l2)
    del parts
    print(f"{len(owners)} rows x {fitter.x.shape[1]} features", flush=True)

    results: dict[str, dict] = {}
    if args.render:
        args.render.mkdir(parents=True, exist_ok=True)
    for case in (case for case in cases if any(fnmatch(case.name, pattern) for pattern in args.cases)):
        started = time.time()
        # Re-shared originals (no camera EXIF) are left out of the iPhone-only pool: their source is unknown.
        pools = {"mixed": owners != case.name,
                 "iphone": (owners != case.name) & (np.isin(owners, sorted(iphone)) | (owners == "untouched"))}
        applicable = {name: spec for name, spec in CONFIGS.items()
                      if name in args.configs and (spec[0] == "mixed" or case.name in iphone)}
        heads = {name: fitter.fit(pools[pool], blocks) for name, (pool, blocks) in applicable.items()}
        edited, _, mask = load_pair(case)
        grid = feature_grid(extractor, edited)
        ring, image_mean = context(grid)
        rows, columns = grid.shape[:2]
        labels = patch_labels(mask.astype(np.float32), positive=0.5, negative=0.05)[:rows, :columns]
        results[case.name] = {"source": source[case.name] or "re-shared", "edit_fraction": round(float(mask.mean()), 4)}
        for band in range(0, rows, 32):
            features = with_context(grid[band : band + 32], ring[band : band + 32], image_mean,
                                    np.s_[:, :]).astype(np.float32).reshape(-1, fitter.x.shape[1])
            for name, head in heads.items():
                results[case.name].setdefault(f"_{name}", []).append(
                    fitter.predict(head, features).reshape(-1, columns))
        maps = {name: smooth_patches(np.vstack(results[case.name].pop(f"_{name}"))) for name in heads}
        for name, smoothed in maps.items():
            results[case.name][name] = localisation(smoothed, labels)
        if args.render:
            render(case.name, edited, mask, maps, results[case.name], args.render / f"{case.name}.jpg")
        summary = "  ".join(f"{name} {results[case.name][name]['patch_auroc']:.3f}" for name in heads)
        print(f"  {case.name} ({results[case.name]['source']}): {summary}  [{time.time() - started:.0f}s]", flush=True)

    def mean(names: set[str], config: str, metric: str) -> float | None:
        values = [float(results[name][config][metric]) for name in names
                  if name in results and config in results[name]]
        return round(float(np.mean(values)), 4) if values else None

    groups = {"iphone_source": iphone,
              "other_camera_source": {name for name, make in source.items() if make and make != "Apple"},
              "re_shared_source": {name for name, make in source.items() if not make}}
    report = {
        group: {config: {metric: mean(names, config, metric) for metric in
                         ("patch_auroc", "top2pct_inside_edit", "peak_inside_edit")} for config in CONFIGS}
        for group, names in groups.items()
    }
    args.output.write_text(json.dumps({"summary": report, "per_case": results}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

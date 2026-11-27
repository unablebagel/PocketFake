"""Train the learned patch head on real Apple Clean Up pairs and measure transfer to unseen cases.

Data (all under dataset/apple):
  case_*/original.* + edited.*   Clean Up pairs. Fill patches are positives; untouched patches of
                                 the edit and of its original are negatives.
  untouched/*                    Unedited photos, used as extra negatives. They are cross-fitted:
                                 each is scored by a head trained without it, which gives honest
                                 false-alarm and image-level numbers.
  whatsapp/*                     Real WhatsApp copies of untouched photos (only with --reshares), in
                                 any order and with any names: each is matched to its source photo
                                 by content and kept in that photo's fold.

Each patch is described by its DINOv2 features plus their difference from the surrounding ring of
patches and from the whole-image mean (see pocketfake.learned.features.with_context).

Images are used as stored. With --reshares, each large image is also used as a simulated
messaging-app re-share (long side 1280 px, JPEG quality 75-90), and WhatsApp copies are added.
Results are reported for three groups: camera-native files, simulated re-shares, and real
re-shares (WhatsApp copies and stored files that were already re-shared, without camera EXIF).

Evaluation is leave-one-case-out: each case, in both variants, is scored by a head that never
saw it. The shipped head is refit on everything. Its threshold is set so that only 0.1% of
smoothed patches exceed it, pooled over the non-Apple dataset originals (never trained on) and
the cross-fitted untouched photos.

Usage: python scripts/train_patch_head.py
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from PIL import Image, ImageOps
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pocketfake.learned.detector import PatchHead, image_score, score_map, smooth_patches
from pocketfake.learned.features import DEFAULT_BACKBONE, DinoPatchFeatures, context, feature_grid, patch_labels, with_context
from pocketfake.pair import align_original_to_edit, derive_reference_mask

REPOSITORY = Path(__file__).resolve().parents[1]
APPLE = REPOSITORY / "dataset" / "apple"
SHARED_LONG_SIDE = 1280
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(1, len(scores) + 1)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    return float((ranks[labels.astype(bool)].sum() - positives * (positives + 1) / 2) / max(1, positives * negatives))


def _seed(*parts: str) -> int:
    return zlib.crc32("/".join(parts).encode())


def _load(path: Path) -> np.ndarray:
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def load_pair(case: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oriented edit, aligned original, and paired-difference mask."""
    # Only formats Pillow reads: case_B001 also holds HEIC copies, which sort before .JPG.
    edited_path = next(path for path in sorted(case.glob("edited.*")) if path.suffix.lower() in IMAGE_SUFFIXES)
    original = _load(next(path for path in sorted(case.glob("original.*")) if path.suffix.lower() in IMAGE_SUFFIXES))
    for transpose in (True, False):
        image = Image.open(edited_path)
        edited = np.asarray((ImageOps.exif_transpose(image) if transpose else image).convert("RGB"))
        try:
            aligned, _ = align_original_to_edit(original, edited)
        except ValueError:
            # A stray Orientation tag on one file of a pair (for example added by Windows)
            # breaks alignment; retry on the stored pixel order.
            continue
        mask, _, _ = derive_reference_mask(aligned, edited)
        return edited, aligned, mask
    raise ValueError(f"cannot align {case}")


def simulate_share(rgb: np.ndarray, seed: int, alpha: np.ndarray | None = None):
    """Messaging-app style re-share: downscale to 1280 px and re-encode at quality 75-90."""
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rgb)
    scale = SHARED_LONG_SIDE / max(image.size)
    size = (round(image.width * scale), round(image.height * scale))
    buffer = io.BytesIO()
    image.resize(size, Image.Resampling.LANCZOS).save(
        buffer, "JPEG", quality=int(rng.integers(75, 91)), subsampling=2, progressive=bool(rng.random() < 0.7))
    shared = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))
    if alpha is None:
        return shared, None
    resized = Image.fromarray(np.uint8(alpha * 255)).resize(size, Image.Resampling.BILINEAR)
    return shared, np.asarray(resized, dtype=np.float32) / 255.0


def variants(rgb: np.ndarray, seed: int, alpha: np.ndarray | None = None, reshares: bool = False):
    yield "native", rgb, alpha
    if reshares and max(rgb.shape[:2]) > 1.1 * SHARED_LONG_SIDE:
        yield ("shared", *simulate_share(rgb, seed, alpha))


def camera_native(path: Path) -> bool:
    """False for files that were already re-shared before they reached the dataset (no camera
    EXIF and about 1280 px), so they are not counted as native camera output."""
    image = Image.open(path)
    return bool(image.getexif().get(271)) or max(image.size) > 1.1 * SHARED_LONG_SIDE


def group(variant: str, native_source: bool) -> str:
    if variant == "shared":
        return "simulated_reshare"
    if variant == "whatsapp" or not native_source:
        return "real_reshare"
    return "native"


def sample_rows(extractor, cache: Path, key: str, load, labels_for, seed: int, positives: int,
                negatives: int) -> tuple[np.ndarray, np.ndarray]:
    """Context features of randomly chosen fill (1) and untouched (0) patches of one image, cached
    as float16 under ``key``. ``labels_for(grid_shape)`` gives the patch labels; None means all 0."""
    path = cache / f"{key}.npz"
    if path.is_file():
        data = np.load(path)
        return data["features"], data["labels"]
    grid = feature_grid(extractor, load())
    labels = labels_for(grid.shape[:2]) if labels_for else np.zeros(grid.shape[:2], dtype=np.int8)
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(pool, size=min(count, len(pool)), replace=False)
              for pool, count in ((np.flatnonzero(labels == 1), positives), (np.flatnonzero(labels == 0), negatives))
              if len(pool)]
    where = np.unravel_index(np.sort(np.concatenate(chosen)), labels.shape)
    ring, image_mean = context(grid)
    features, values = with_context(grid, ring, image_mean, where), labels[where].astype(np.float32)
    np.savez(path, features=features, labels=values)
    print(f"  cached {key}: {int(values.sum())} fill / {len(values)} rows", flush=True)
    return features, values


def training_rows(extractor, cache: Path, case: Path, reshares: bool) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Sampled rows of the edit (fill and untouched patches) and of its original, per variant."""
    cache.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, dict] = {}

    def produced(variant: str):
        if not loaded:
            edited, original, mask = load_pair(case)
            loaded["edited"] = {name: (image, alpha) for name, image, alpha in
                                variants(edited, _seed(case.name), mask.astype(np.float32), reshares=True)}
            loaded["original"] = {name: image for name, image, _ in variants(original, _seed(case.name), reshares=True)}
        return loaded["edited"].get(variant), loaded["original"].get(variant)

    result = []
    for variant in ("native", "shared") if reshares else ("native",):
        suffix = "" if variant == "native" else f"_{variant}"
        keys = (f"{case.name}_edited{suffix}", f"{case.name}_original{suffix}")
        if not all((cache / f"{key}.npz").is_file() for key in keys) and produced(variant)[0] is None:
            continue
        edit_features, edit_labels = sample_rows(
            extractor, cache, keys[0], lambda: produced(variant)[0][0],
            lambda shape: patch_labels(produced(variant)[0][1], positive=0.5, negative=0.05)[: shape[0], : shape[1]],
            _seed(case.name, variant), 800, 1600)
        original_features, original_labels = sample_rows(
            extractor, cache, keys[1], lambda: produced(variant)[1], None, _seed(case.name, "original" + suffix), 0, 800)
        result.append((variant, np.vstack([edit_features, original_features]),
                       np.concatenate([edit_labels, original_labels])))
    return result


def _images(folder: Path) -> list[Path]:
    return [path for path in sorted(folder.glob("*")) if path.suffix.lower() in IMAGE_SUFFIXES]


def untouched_photos() -> list[Path]:
    return _images(APPLE / "untouched")


def other_originals() -> list[Path]:
    return [path for path in sorted((REPOSITORY / "dataset").glob("*/*/original.*")) if path.parts[-3] != "apple"]


def _thumbnail(path: Path) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("L")
    size = (24, 32) if image.height > image.width else (32, 24)
    values = np.asarray(image.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    return (values - values.mean()) / (values.std() + 1e-6)


def whatsapp_copies(photos: list[Path]) -> dict[str, Path]:
    """Match each file in dataset/apple/whatsapp to the untouched photo it was sent from."""
    references = {path.name: _thumbnail(path) for path in photos}
    copies: dict[str, Path] = {}
    for path in _images(APPLE / "whatsapp"):
        thumbnail = _thumbnail(path)
        matches = sorted(((float((thumbnail * reference).mean()), name) for name, reference in references.items()
                          if reference.shape == thumbnail.shape), reverse=True)
        if not matches or matches[0][0] < 0.98 or (len(matches) > 1 and matches[1][0] > 0.9):
            print(f"  WhatsApp copy {path.name}: no unique untouched source, skipped", flush=True)
        elif matches[0][1] in copies:
            print(f"  WhatsApp copy {path.name}: duplicate copy of {matches[0][1]}, skipped", flush=True)
        elif np.array_equal(_load(path), _load(APPLE / "untouched" / matches[0][1])):
            # WhatsApp passes small, already-compressed files through unchanged.
            print(f"  WhatsApp copy {path.name}: identical to {matches[0][1]}, skipped", flush=True)
        else:
            copies[matches[0][1]] = path
    return copies


def untouched_variants(path: Path, copy: Path | None, reshares: bool):
    for variant, image, _ in variants(_load(path), _seed(path.name), reshares=reshares):
        yield variant, image
    if reshares and copy is not None:
        yield "whatsapp", _load(copy)


def untouched_rows(extractor, cache: Path, path: Path, copy: Path | None,
                   reshares: bool) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Negative rows sampled from an unedited photo, for each variant (cached)."""
    loaded: dict[str, np.ndarray] = {}

    def image(variant: str) -> np.ndarray | None:
        if variant == "whatsapp":
            return _load(copy)
        if not loaded:
            loaded.update({name: rgb for name, rgb, _ in variants(_load(path), _seed(path.name), reshares=True)})
        return loaded.get(variant)

    result = []
    for variant in ("native", "shared", "whatsapp") if reshares else ("native",):
        if variant == "whatsapp" and copy is None:
            continue
        key = f"untouched_{path.stem}" + ("" if variant == "native" else f"_{variant}")
        if not (cache / f"{key}.npz").is_file() and image(variant) is None:
            continue
        features, labels = sample_rows(extractor, cache, key, lambda: image(variant), None,
                                       _seed(path.name, variant), 0, 1600)
        result.append((variant, features, labels))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=REPOSITORY / "output" / "context_rows")
    parser.add_argument("--save", type=Path, default=REPOSITORY / "pocketfake" / "learned" / "weights" / "head.npz")
    parser.add_argument("--loo-heads", type=Path, default=REPOSITORY / "output" / "loo_heads")
    parser.add_argument("--untouched-folds", type=int, default=4)
    parser.add_argument("--l2", type=float, default=1e-2)
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE,
                        help="torch.hub DINOv2 model, e.g. dinov2_vitb14; use a separate --cache, --save and --loo-heads")
    parser.add_argument("--reshares", action="store_true",
                        help="also train and evaluate on simulated re-shares and WhatsApp copies")
    parser.add_argument("--exclude", nargs="+", default=[], metavar="PATTERN",
                        help="case folder names to leave out of training and evaluation, e.g. case_A00? 'case_E*'")
    args = parser.parse_args()
    torch.manual_seed(0)
    from pocketfake.learned.analysis import find_learned_regions

    extractor = DinoPatchFeatures(args.backbone)
    cases = [case for case in sorted(APPLE.glob("case_*"))
             if list(case.glob("original.*")) and list(case.glob("edited.*"))
             and not any(fnmatch.fnmatch(case.name, pattern) for pattern in args.exclude)]
    photos = untouched_photos()
    copies = whatsapp_copies(photos) if args.reshares else {}
    print(f"Sampling rows from {len(cases)} Apple pairs, {len(photos)} untouched photos and "
          f"{len(copies)} WhatsApp copies", flush=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    rows = {case.name: training_rows(extractor, args.cache, case, args.reshares) for case in cases}
    negatives = {path.name: untouched_rows(extractor, args.cache, path, copies.get(path.name), args.reshares)
                 for path in photos}

    def fit(pair_names: list[str], photo_names: list[str]) -> PatchHead:
        parts = [(f, l) for name in pair_names for _, f, l in rows[name]]
        parts += [(f, l) for name in photo_names for _, f, l in negatives[name]]
        return PatchHead.fit(np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), l2=args.l2)

    def scores(head: PatchHead, image: np.ndarray) -> tuple[np.ndarray, float]:
        probabilities = score_map(extractor, head, image)
        return probabilities, image_score(probabilities)

    print("Leave-one-case-out evaluation", flush=True)
    args.loo_heads.mkdir(parents=True, exist_ok=True)
    held_out: dict[str, dict] = {}
    for case in cases:
        head = fit([name for name in rows if name != case.name], list(negatives))
        head.save(args.loo_heads / f"{case.name}.npz", metadata={"held_out": case.name, "backbone": args.backbone})
        edited, original, mask = load_pair(case)
        native_source = camera_native(next(iter(sorted(case.glob("original.*")))))
        originals = {name: image for name, image, _ in variants(original, _seed(case.name), reshares=args.reshares)}
        for variant, image, alpha in variants(edited, _seed(case.name), mask.astype(np.float32), reshares=args.reshares):
            probabilities, edited_score = scores(head, image)
            _, original_score = scores(head, originals[variant])
            labels = patch_labels(alpha, positive=0.5, negative=0.05)[: probabilities.shape[0], : probabilities.shape[1]]
            smoothed = smooth_patches(probabilities)
            valid = labels >= 0
            held_out[f"{case.name}/{variant}"] = {
                "group": group(variant, native_source),
                "patch_auroc": round(auroc(smoothed[valid], labels[valid]), 4),
                "image_score_edited": round(edited_score, 4),
                "image_score_original": round(original_score, 4),
            }
            print(f"  {case.name} {variant}: {held_out[f'{case.name}/{variant}']}", flush=True)

    # Untouched photos are cross-fitted: each is scored by a head trained without it.
    print("Cross-fitted untouched photos", flush=True)
    untouched_maps: dict[str, np.ndarray] = {}
    untouched_scores: dict[str, float] = {}
    untouched_groups: dict[str, str] = {}
    folds = max(1, min(args.untouched_folds, len(photos)))
    for fold in range(folds):
        # A photo and its WhatsApp copy share a key in ``negatives``, so they are held out together.
        members = [path for index, path in enumerate(photos) if index % folds == fold]
        excluded = {path.name for path in members}
        head = fit(list(rows), [name for name in negatives if name not in excluded])
        for path in members:
            native_source = camera_native(path)
            for variant, image in untouched_variants(path, copies.get(path.name), args.reshares):
                probabilities, score = scores(head, image)
                untouched_maps[f"{path.name}/{variant}"] = smooth_patches(probabilities)
                untouched_scores[f"{path.name}/{variant}"] = round(score, 4)
                untouched_groups[f"{path.name}/{variant}"] = group(variant, native_source)
                print(f"  untouched {path.name} {variant}: image score {score:.4f}", flush=True)

    head = fit(list(rows), list(negatives))
    print("Scoring non-Apple originals with the final head", flush=True)
    other_maps: dict[str, np.ndarray] = {}
    other_scores: dict[str, float] = {}
    for path in other_originals():
        for variant, image, _ in variants(_load(path), _seed(path.name), reshares=args.reshares):
            probabilities, score = scores(head, image)
            key = f"{path.parts[-3]}/{path.parts[-2]}/{variant}"
            other_maps[key] = smooth_patches(probabilities)
            other_scores[key] = round(score, 4)

    # Independent false-alarm check: threshold from non-Apple originals only, applied to the
    # cross-fitted untouched iPhone maps. The shipped threshold pools both groups.
    other_threshold = float(np.quantile(np.concatenate([m.ravel() for m in other_maps.values()]), 0.999))
    false_alarms = {key: bool(find_learned_regions(m, other_threshold)) for key, m in untouched_maps.items()}
    pooled = [m.ravel() for m in other_maps.values()] + [m.ravel() for m in untouched_maps.values()]
    threshold = float(np.quantile(np.concatenate(pooled), 0.999))

    def summarize(name: str) -> dict:
        items = {key: value for key, value in held_out.items() if value["group"] == name}
        clean = np.asarray([value for key, value in untouched_scores.items() if untouched_groups[key] == name])
        alarms = [flag for key, flag in false_alarms.items() if untouched_groups[key] == name]
        if not items:
            return {"cases": 0, "untouched_iphone_false_alarms": f"{sum(alarms)}/{len(alarms)}"}
        edited_scores = np.asarray([value["image_score_edited"] for value in items.values()])
        original_scores = np.asarray([value["image_score_original"] for value in items.values()])

        def separation(negative: np.ndarray) -> float | None:
            if not len(negative):
                return None
            labels = np.r_[np.ones(len(edited_scores)), np.zeros(len(negative))]
            return round(auroc(np.r_[edited_scores, negative], labels), 4)

        return {
            "cases": len(items),
            "mean_patch_auroc": round(float(np.mean([value["patch_auroc"] for value in items.values()])), 4),
            "median_patch_auroc": round(float(np.median([value["patch_auroc"] for value in items.values()])), 4),
            "image_auroc_edit_vs_own_original": separation(original_scores),
            "image_auroc_edit_vs_untouched_iphone": separation(clean),
            "untouched_iphone_false_alarms": f"{sum(alarms)}/{len(alarms)}",
        }

    metadata = {
        "train_on": "apple pairs + untouched photos",
        "backbone": args.backbone,
        "features": f"DINOv2 {args.backbone} patch features + differences from the surrounding ring and the image mean",
        "reshares": args.reshares,
        "apple_cases": [case.name for case in cases],
        "untouched_photos": [path.name for path in photos],
        "whatsapp_copies": {name: path.name for name, path in sorted(copies.items())},
        "training_rows": int(sum(len(l) for v in rows.values() for _, _, l in v)
                             + sum(len(l) for v in negatives.values() for _, _, l in v)),
        "region_threshold": round(threshold, 4),
        "held_out": {name: summarize(name) for name in ("native", "simulated_reshare", "real_reshare")},
    }
    args.save.parent.mkdir(parents=True, exist_ok=True)
    head.save(args.save, metadata=metadata)
    report = {**metadata, "non_apple_threshold": round(other_threshold, 4), "per_case": held_out,
              "untouched_image_scores": untouched_scores, "untouched_groups": untouched_groups,
              "untouched_false_alarms": false_alarms,
              "non_apple_original_image_scores": other_scores}
    args.save.with_suffix(".eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metadata["held_out"], indent=2))
    print(f"Saved head to {args.save}; threshold {threshold:.3f}")


if __name__ == "__main__":
    main()

"""Ablation: replace the DINOv2 patch features with handcrafted residual statistics.

Same 14 px patch grid, same ring and image-mean context, same row sampling, same logistic head and
the same leave-one-case-out evaluation as scripts/train_patch_head.py. Only the features differ:
38 statistics of high-pass residuals (band energies, lag autocorrelations, cross-channel and
chroma covariances) at three window sizes, with no neural network.

It reads the pairs and untouched photos listed in a DINOv2 record (--record), so that both feature
sets are scored on the same cases, plus the non-Apple originals for the region threshold. The
independent test set is not read.

Usage: python scripts/experiment_handcrafted_head.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

P = 14
MAPS = ["y", "y2", "d0_2", "d1_2", "d2_2", "d0_4", "d0_abs", "h1", "v1", "h2", "v2", "dg1", "dxx2", "dyy2", "dxy2",
        "rR2", "rG2", "rB2", "rRrG", "rBrG", "rRrB", "cb", "cr", "rcb2", "rcr2", "ccb2", "ccr2", "rcb_d0", "rcr_d0",
        "sat_hi", "sat_lo"]
SCALES = (1, 3, 7)


def blur(a: np.ndarray) -> np.ndarray:
    k = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16
    p = np.pad(a, 2, mode="reflect")
    rows = sum(k[i] * p[:, i : i + a.shape[1]] for i in range(5))
    return sum(k[i] * rows[i : i + a.shape[0]] for i in range(5))


def pooled_maps(rgb: np.ndarray) -> np.ndarray:
    """Per-14px-cell means of pixel-level residual products: (rows, columns, len(MAPS)) float32."""
    rows, cols = rgb.shape[0] // P, rgb.shape[1] // P
    rgb = rgb[: rows * P, : cols * P].astype(np.float32)
    out = np.empty((rows, cols, len(MAPS)), dtype=np.float32)

    def put(name: str, m: np.ndarray) -> None:
        out[..., MAPS.index(name)] = m.reshape(rows, P, cols, P).mean(axis=(1, 3))

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    put("y", y); put("y2", y * y); put("sat_hi", (y > 250).astype(np.float32)); put("sat_lo", (y < 5).astype(np.float32))
    b1 = blur(y); b2 = blur(b1); b4 = blur(blur(b2))
    d0 = y - b1
    put("d1_2", (b1 - b2) ** 2); put("d2_2", (b2 - b4) ** 2)
    del b4
    d0sq = d0 * d0
    put("d0_2", d0sq); put("d0_4", d0sq * d0sq); put("d0_abs", np.abs(d0))
    del d0sq
    put("h1", d0 * np.roll(d0, 1, axis=1)); put("v1", d0 * np.roll(d0, 1, axis=0))
    put("h2", d0 * np.roll(d0, 2, axis=1)); put("v2", d0 * np.roll(d0, 2, axis=0))
    put("dg1", d0 * np.roll(np.roll(d0, 1, axis=0), 1, axis=1))
    put("dxx2", (np.roll(y, 1, axis=1) - 2 * y + np.roll(y, -1, axis=1)) ** 2)
    put("dyy2", (np.roll(y, 1, axis=0) - 2 * y + np.roll(y, -1, axis=0)) ** 2)
    yx = y - np.roll(y, 1, axis=1)
    put("dxy2", (yx - np.roll(yx, 1, axis=0)) ** 2)
    del yx
    br, bb = blur(r), blur(b)
    rr, rg_, rb = r - br, g - blur(g), b - bb
    put("rR2", rr * rr); put("rG2", rg_ * rg_); put("rB2", rb * rb)
    put("rRrG", rr * rg_); put("rBrG", rb * rg_); put("rRrB", rr * rb)
    put("cb", b - y); put("cr", r - y)
    rcb, rcr = rb - d0, rr - d0  # blur is linear, so these are the chroma residuals
    put("rcb2", rcb * rcb); put("rcr2", rcr * rcr); put("rcb_d0", rcb * d0); put("rcr_d0", rcr * d0)
    put("ccb2", ((bb - b1) - (blur(bb) - b2)) ** 2); put("ccr2", ((br - b1) - (blur(br) - b2)) ** 2)
    return out


def derive(pooled: np.ndarray) -> np.ndarray:
    """Handcrafted feature grid: 38 statistics at three window sizes (14, 42 and 98 px)."""
    from pocketfake.learned.features import _box_sums

    ones = np.ones(pooled.shape[:2] + (1,))
    grids = []
    for scale in SCALES:
        radius = (scale - 1) // 2
        m = (_box_sums(pooled.astype(np.float64), radius) / _box_sums(ones, radius)) if radius else pooled.astype(np.float64)
        v = {name: m[..., i] for i, name in enumerate(MAPS)}
        L = lambda x: np.log(np.maximum(x, 0) + 1e-3)  # noqa: E731
        e = 1e-3
        d0 = v["d0_2"]
        feats = [
            L(v["y2"] - v["y"] ** 2), L(d0), L(v["d1_2"]), L(v["d2_2"]), L(d0) - L(v["d1_2"]), L(v["d1_2"]) - L(v["d2_2"]),
            L(v["d0_4"] / (d0**2 + 1e-6)), v["d0_abs"] / np.sqrt(d0 + 1e-6),
            v["h1"] / (d0 + e), v["v1"] / (d0 + e), v["h2"] / (d0 + e), v["v2"] / (d0 + e), v["dg1"] / (d0 + e),
            L(v["dxx2"]), L(v["dyy2"]), L(v["dxy2"]), L(v["dxx2"]) - L(v["dyy2"]),
            L(v["dxy2"]) - 0.5 * (L(v["dxx2"]) + L(v["dyy2"])),
            L(v["rR2"]) - L(v["rG2"]), L(v["rB2"]) - L(v["rG2"]),
            v["rRrG"] / np.sqrt(v["rR2"] * v["rG2"] + e), v["rBrG"] / np.sqrt(v["rB2"] * v["rG2"] + e),
            v["rRrB"] / np.sqrt(v["rR2"] * v["rB2"] + e),
            L(v["rcb2"]), L(v["rcr2"]), L(v["rcb2"]) - L(d0), L(v["rcr2"]) - L(d0), L(v["ccb2"]), L(v["ccr2"]),
            L(v["rcb2"]) - L(v["ccb2"]), L(v["rcr2"]) - L(v["ccr2"]),
            v["rcb_d0"] / np.sqrt(v["rcb2"] * d0 + e), v["rcr_d0"] / np.sqrt(v["rcr2"] * d0 + e),
            v["y"] / 255, v["cb"] / 255, v["cr"] / 255, v["sat_hi"], v["sat_lo"],
        ]
        grids.append(np.stack(feats, axis=-1))
    return np.concatenate(grids, axis=-1).astype(np.float32)


def extract(job: tuple[str, str, str]) -> str:
    """Worker: cache pooled maps (and the patch labels of an edit) for one case or one photo."""
    import train_patch_head as T
    from pocketfake.learned.features import patch_labels

    kind, path, cache = job
    path, CACHE = Path(path), Path(cache)
    t = time.time()
    if kind == "case":
        targets = [CACHE / f"{path.name}_edited.npy", CACHE / f"{path.name}_original.npy", CACHE / f"{path.name}_labels.npy"]
        if all(p.is_file() for p in targets):
            return f"{path.name} cached"
        edited, original, mask = T.load_pair(path)
        pe = pooled_maps(edited)
        np.save(targets[0], pe)
        np.save(targets[1], pooled_maps(original))
        labels = patch_labels(mask.astype(np.float32), positive=0.5, negative=0.05)[: pe.shape[0], : pe.shape[1]]
        np.save(targets[2], labels)
        np.save(CACHE / f"{path.name}_mask.npy", np.packbits(mask))
        np.save(CACHE / f"{path.name}_maskshape.npy", np.array(mask.shape))
    else:
        target = CACHE / f"{kind}.npy"
        if target.is_file():
            return f"{kind} cached"
        np.save(target, pooled_maps(T._load(path)))
    return f"{kind} {path.name} {time.time() - t:.0f}s"


def main() -> None:
    import train_patch_head as T
    from PIL import Image
    from pocketfake.learned.analysis import _rank, find_learned_regions
    from pocketfake.learned.detector import PatchHead, image_score, smooth_patches
    from pocketfake.learned.features import context, with_context
    from render_held_out_cases import CANDIDATE_RANK, evaluate

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", type=Path, default=REPO / "output" / "fixmask" / "vitb",
                        help="folder of the DINOv2 run to compare with (head.eval.json, held_out_cases/summary.json)")
    parser.add_argument("--cache", type=Path, default=REPO / "output" / "handcrafted" / "cache")
    parser.add_argument("--save", type=Path, default=REPO / "output" / "handcrafted" / "result.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE = args.cache
    CACHE.mkdir(parents=True, exist_ok=True)
    args.save.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads((args.record / "head.eval.json").read_text())
    dino_summary = json.loads((args.record / "held_out_cases" / "summary.json").read_text())
    cases = [T.APPLE / name for name in record["apple_cases"]]
    photos = [T.APPLE / "untouched" / name for name in record["untouched_photos"]]
    others = T.other_originals()
    jobs = [("case", str(c)) for c in cases] + [(f"untouched_{p.stem}", str(p)) for p in photos] \
        + [(f"other_{p.parts[-3]}_{p.parts[-2]}", str(p)) for p in others]
    jobs = [(kind, path, str(CACHE)) for kind, path in jobs]
    with Pool(args.workers) as pool:
        for message in pool.imap_unordered(extract, jobs):
            print(" ", message, flush=True)

    def grid_of(key: str):
        g = derive(np.load(CACHE / f"{key}.npy"))
        ring, mean = context(g)
        return g, ring, mean

    def sample(key: str, labels: np.ndarray | None, seed: int, positives: int, negatives: int):
        g, ring, mean = grid_of(key)
        labels = np.zeros(g.shape[:2], dtype=np.int8) if labels is None else labels
        rng = np.random.default_rng(seed)
        chosen = [rng.choice(pool_, size=min(count, len(pool_)), replace=False)
                  for pool_, count in ((np.flatnonzero(labels == 1), positives), (np.flatnonzero(labels == 0), negatives))
                  if len(pool_)]
        where = np.unravel_index(np.sort(np.concatenate(chosen)), labels.shape)
        return with_context(g, ring, mean, where), labels[where].astype(np.float32)

    def full_map(head: PatchHead, key: str) -> np.ndarray:
        g, ring, mean = grid_of(key)
        f = with_context(g, ring, mean, np.s_[:, :]).astype(np.float32)
        return head.predict(f.reshape(-1, f.shape[-1])).reshape(g.shape[:2])

    print("Sampling rows", flush=True)
    rows, negatives = {}, {}
    for case in cases:
        labels = np.load(CACHE / f"{case.name}_labels.npy")
        fe, le = sample(f"{case.name}_edited", labels, T._seed(case.name, "native"), 800, 1600)
        fo, lo = sample(f"{case.name}_original", None, T._seed(case.name, "original"), 0, 800)
        rows[case.name] = (np.vstack([fe, fo]), np.concatenate([le, lo]))
    for path in photos:
        negatives[path.name] = sample(f"untouched_{path.stem}", None, T._seed(path.name, "native"), 0, 1600)

    def fit(pair_names, photo_names) -> PatchHead:
        parts = [rows[n] for n in pair_names] + [negatives[n] for n in photo_names]
        return PatchHead.fit(np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), l2=1e-2)

    print("Leave-one-case-out", flush=True)
    per_case, maps = {}, {}
    for case in cases:
        head = fit([n for n in rows if n != case.name], list(negatives))
        smoothed = smooth_patches(full_map(head, f"{case.name}_edited"))
        labels = np.load(CACHE / f"{case.name}_labels.npy")
        shape = tuple(np.load(CACHE / f"{case.name}_maskshape.npy"))
        mask = np.unpackbits(np.load(CACHE / f"{case.name}_mask.npy"))[: shape[0] * shape[1]].reshape(shape).astype(bool)
        valid = labels >= 0
        original = next(iter(sorted(case.glob("original.*"))))
        model = str(Image.open(original).getexif().get(272))
        result = evaluate(smoothed, mask, [], find_learned_regions(_rank(smoothed), CANDIDATE_RANK))
        per_case[case.name] = {
            "native": T.camera_native(original), "model": model,
            "patch_auroc": round(T.auroc(smoothed[valid], labels[valid]), 4),
            "image_score": round(float(np.mean(np.sort(smoothed.ravel())[-max(4, int(0.0025 * smoothed.size)):])), 4),
            "top_candidate_hits": result["top_candidate_hits"], "peak_patch_inside_edit": result["peak_patch_inside_edit"],
            "top2pct_inside": result["top2pct_patches_inside_edit"],
            "dino_auroc": record["per_case"][f"{case.name}/native"]["patch_auroc"],
            "dino_top": dino_summary.get(case.name, {}).get("top_candidate_hits"),
            "dino_peak": dino_summary.get(case.name, {}).get("peak_patch_inside_edit"),
        }
        maps[case.name] = smoothed
        print(" ", case.name, per_case[case.name], flush=True)

    print("Cross-fitted untouched photos", flush=True)
    untouched_maps = {}
    for fold in range(4):
        members = [p for i, p in enumerate(photos) if i % 4 == fold]
        head = fit(list(rows), [n for n in negatives if n not in {p.name for p in members}])
        for p in members:
            untouched_maps[p.name] = smooth_patches(full_map(head, f"untouched_{p.stem}"))
    head = fit(list(rows), list(negatives))
    other_maps = [smooth_patches(full_map(head, f"other_{p.parts[-3]}_{p.parts[-2]}")) for p in others]
    threshold = float(np.quantile(np.concatenate([m.ravel() for m in other_maps]), 0.999))
    native_photos = [p for p in photos if T.camera_native(p)]
    alarms = sum(bool(find_learned_regions(untouched_maps[p.name], threshold)) for p in native_photos)

    def top_mean(m):
        return float(np.mean(np.sort(m.ravel())[-max(4, int(0.0025 * m.size)):]))

    clean = np.array([top_mean(untouched_maps[p.name]) for p in native_photos])
    native = {k: v for k, v in per_case.items() if v["native"]}
    edits = np.array([v["image_score"] for v in native.values()])
    image_auroc = T.auroc(np.r_[edits, clean], np.r_[np.ones(len(edits)), np.zeros(len(clean))])

    def table(name, items):
        if not items:
            return
        a = np.array([v["patch_auroc"] for v in items.values()]); d = np.array([v["dino_auroc"] for v in items.values()])
        print(f"{name} ({len(items)}): handcrafted mean/median AUROC {a.mean():.3f}/{np.median(a):.3f}  "
              f"top candidate {sum(v['top_candidate_hits'] for v in items.values())}  "
              f"peak {sum(v['peak_patch_inside_edit'] for v in items.values())}  ||  DINOv2 ViT-B {d.mean():.3f}/{np.median(d):.3f}  "
              f"top {sum(bool(v['dino_top']) for v in items.values())}  peak {sum(bool(v['dino_peak']) for v in items.values())}")

    table("iPhone-source native", {k: v for k, v in native.items() if "iPhone" in v["model"]})
    table("other-source native", {k: v for k, v in native.items() if "iPhone" not in v["model"]})
    table("already re-shared", {k: v for k, v in per_case.items() if not v["native"]})
    print(f"untouched native iPhone photos with a false region: {alarms}/{len(native_photos)} (threshold {threshold:.3f}); "
          f"image score edit vs untouched AUROC {image_auroc:.3f}")
    names = [f"s{s}_f{i}" for s in SCALES for i in range(38)]
    w = head.weights.reshape(3, -1)
    order = np.argsort(-np.abs(w).ravel())[:15]
    print("largest weights (block 0 raw / 1 minus ring / 2 minus image mean):",
          [(int(i // w.shape[1]), names[i % w.shape[1]], round(float(w.ravel()[i]), 3)) for i in order])
    args.save.write_text(json.dumps({"per_case": per_case, "untouched_false_alarms": f"{alarms}/{len(native_photos)}",
                                             "threshold": threshold, "image_auroc_edit_vs_untouched": image_auroc}, indent=1))


if __name__ == "__main__":
    main()

"""Render held-out learned maps for Apple pairs, with the true edit outlined.

Each case is scored by its leave-one-case-out head from scripts/train_patch_head.py, so the
picture shows what the detector finds on a photo it never trained on. The left panel is the
edit with the paired-difference mask outlined in green. The right panel is the learned heatmap,
with calibrated regions (white L#) and top-2% ranked candidates (yellow C#).

Usage: python scripts/render_held_out_cases.py [--cases "case_C*"]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genedittrace.learned.analysis import _rank, _to_pixels, find_learned_regions
from genedittrace.learned.detector import PatchHead, score_map, smooth_patches
from genedittrace.learned.features import DEFAULT_BACKBONE, PATCH, DinoPatchFeatures
from genedittrace.visualization import colorize_heatmap
from train_patch_head import APPLE, REPOSITORY, load_pair

CANDIDATE_RANK = 0.98
SHEET_SIDE = 900


def _outline(mask: np.ndarray, width: int) -> np.ndarray:
    grown = np.asarray(Image.fromarray(np.uint8(mask) * 255).filter(ImageFilter.MaxFilter(2 * width + 1))) > 0
    return grown & ~mask


def _hits(regions: list[dict], mask: np.ndarray) -> int:
    return sum(bool(mask[y1:y2, x1:x2].any()) for x1, y1, x2, y2 in (region["bbox"] for region in regions))


def evaluate(smoothed: np.ndarray, mask: np.ndarray, calibrated: list[dict], candidates: list[dict]) -> dict:
    rows, columns = smoothed.shape
    truth = mask[: rows * PATCH, : columns * PATCH].reshape(rows, PATCH, columns, PATCH).mean(axis=(1, 3)) >= 0.5
    top = _rank(smoothed) >= CANDIDATE_RANK
    return {
        "edit_fraction": round(float(mask.mean()), 4),
        "top2pct_patches_inside_edit": round(float((top & truth).sum() / max(1, top.sum())), 3),
        "edit_patches_in_top2pct": round(float((top & truth).sum() / max(1, truth.sum())), 3),
        "peak_patch_inside_edit": bool(truth[np.unravel_index(np.argmax(smoothed), smoothed.shape)]),
        "calibrated_regions": len(calibrated),
        "calibrated_hits": _hits(calibrated, mask),
        "candidate_regions": len(candidates),
        "candidate_hits": _hits(candidates, mask),
        "top_candidate_hits": bool(candidates) and _hits(candidates[:1], mask) == 1,
        "top3_candidates_hit": _hits(candidates[:3], mask) > 0,
    }


def render(name: str, edited: np.ndarray, mask: np.ndarray, smoothed: np.ndarray, calibrated: list[dict],
           candidates: list[dict], result: dict, path: Path) -> None:
    height, width = edited.shape[:2]
    heat = _to_pixels(smoothed, height, width)
    alpha = (0.15 + 0.6 * heat)[..., None]
    overlay = np.uint8(np.clip(edited * (1 - alpha) + colorize_heatmap(heat) * alpha, 0, 255))
    line = max(3, width // 400)
    ring = _outline(mask, line)
    left = edited.copy()
    left[ring] = (0, 255, 0)
    overlay[ring] = (0, 255, 0)
    right = Image.fromarray(overlay)
    draw = ImageDraw.Draw(right)
    for prefix, regions, color in (("C", candidates, (255, 230, 0)), ("L", calibrated, (255, 255, 255))):
        for number, region in enumerate(regions, start=1):
            x1, y1, x2, y2 = region["bbox"]
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=line)
            draw.text((x1 + line, y1 + line), f"{prefix}{number}", fill=color, font_size=max(14, width // 45),
                      stroke_width=2, stroke_fill=(0, 0, 0))
    scale = min(1.0, SHEET_SIDE / max(height, width))
    size = (round(width * scale), round(height * scale))
    sheet = Image.new("RGB", (size[0] * 2 + 20, size[1] + 60), (255, 255, 255))
    sheet.paste(Image.fromarray(left).resize(size, Image.Resampling.LANCZOS), (0, 60))
    sheet.paste(right.resize(size, Image.Resampling.LANCZOS), (size[0] + 20, 60))
    ImageDraw.Draw(sheet).text(
        (8, 6),
        f"{name} (held out) - green: true edit ({result['edit_fraction']:.1%} of frame); "
        f"yellow C#: top-2% candidates; white L#: calibrated regions\n"
        f"left: edited image    right: learned heatmap    "
        f"top candidate on edit: {'YES' if result['top_candidate_hits'] else 'no'}    "
        f"calibrated regions on edit: {result['calibrated_hits']}/{result['calibrated_regions']}",
        fill=(0, 0, 0), font_size=18)
    sheet.save(path, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default="case_*", help="glob of case folders under dataset/apple")
    parser.add_argument("--loo-heads", type=Path, default=REPOSITORY / "output" / "loo_heads")
    parser.add_argument("--eval", type=Path, default=REPOSITORY / "genedittrace" / "learned" / "weights" / "head.eval.json",
                        help="evaluation record whose region_threshold marks calibrated regions")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "output" / "held_out_cases")
    args = parser.parse_args()

    threshold = json.loads(args.eval.read_text(encoding="utf-8"))["region_threshold"]
    args.output.mkdir(parents=True, exist_ok=True)
    extractors: dict[str, DinoPatchFeatures] = {}
    summary = {}
    for case in sorted(APPLE.glob(args.cases)):
        head_path = args.loo_heads / f"{case.name}.npz"
        if not head_path.is_file():
            print(f"{case.name}: no held-out head at {head_path}; run scripts/train_patch_head.py first")
            continue
        edited, _, mask = load_pair(case)
        head = PatchHead.load(head_path)
        backbone = head.metadata.get("backbone", DEFAULT_BACKBONE)
        if backbone not in extractors:
            extractors[backbone] = DinoPatchFeatures(backbone)
        smoothed = smooth_patches(score_map(extractors[backbone], head, edited))
        calibrated = find_learned_regions(smoothed, threshold)
        candidates = find_learned_regions(_rank(smoothed), CANDIDATE_RANK)
        summary[case.name] = evaluate(smoothed, mask, calibrated, candidates)
        render(case.name, edited, mask, smoothed, calibrated, candidates, summary[case.name],
               args.output / f"{case.name}.jpg")
        print(f"{case.name}: {summary[case.name]}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    top3 = sum(result["top3_candidates_hit"] for result in summary.values())
    print(f"Edit among the top 3 candidates in {top3}/{len(summary)} cases")
    print(f"Wrote {len(summary)} sheets to {args.output}")


if __name__ == "__main__":
    main()

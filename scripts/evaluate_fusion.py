"""Measure the primary pixel output (learned + visual fusion) on held-out Apple Clean Up cases.

Uses the leave-one-case-out heads that scripts/train_patch_head.py saves, so every case is scored
by a head that never saw it. Reports patch AUROC for the learned map, the handcrafted visual
map, and their rank-average fusion, for native and simulated re-shared variants.

Usage: python scripts/evaluate_fusion.py [--loo-heads output/loo_heads]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from genedittrace.learned.analysis import _pool_to_patches, _rank
from genedittrace.learned.detector import PatchHead, score_map, smooth_patches
from genedittrace.learned.features import DinoPatchFeatures, patch_labels
from genedittrace.patches import Patch, rasterize_patch_scores
from genedittrace.pipeline import analyze_image
from train_patch_head import APPLE, REPOSITORY, _seed, auroc, load_pair, variants


def visual_map(rgb: np.ndarray) -> np.ndarray:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "image.png"
        Image.fromarray(rgb).save(path)
        report = analyze_image(path, Path(directory) / "out")
    patches = [Patch(item["index"], item["bbox"][0], item["bbox"][1], item["bbox"][2] - item["bbox"][0],
                     item["bbox"][3] - item["bbox"][1]) for item in report["patches"]]
    return rasterize_patch_scores(patches, np.asarray([item["score"] for item in report["patches"]]), rgb.shape[:2])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--loo-heads", type=Path, default=REPOSITORY / "output" / "loo_heads")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "output" / "fusion_eval.json")
    args = parser.parse_args()
    extractor = DinoPatchFeatures()
    results: dict[str, dict[str, float]] = {}
    for head_path in sorted(args.loo_heads.glob("case_*.npz")):
        case = APPLE / head_path.stem
        head = PatchHead.load(head_path)
        edited, _, mask = load_pair(case)
        for variant, image, alpha in variants(edited, _seed(case.name), mask.astype(np.float32)):
            learned = smooth_patches(score_map(extractor, head, image))
            rows, columns = learned.shape
            visual = _pool_to_patches(visual_map(image), rows, columns)
            fused = 0.5 * _rank(learned) + 0.5 * _rank(visual)
            labels = patch_labels(alpha, positive=0.5, negative=0.05)[:rows, :columns]
            valid = labels >= 0
            results[f"{case.name}/{variant}"] = {
                name: round(auroc(values[valid], labels[valid]), 4)
                for name, values in (("learned", learned), ("visual", visual), ("fused", fused))
            }
            print(f"{case.name} {variant}: {results[f'{case.name}/{variant}']}", flush=True)
    summary = {}
    for variant in ("native", "shared"):
        items = [value for key, value in results.items() if key.endswith("/" + variant)]
        if items:
            summary[variant] = {
                name: {"mean": round(float(np.mean([item[name] for item in items])), 4),
                       "worst": round(float(np.min([item[name] for item in items])), 4)}
                for name in ("learned", "visual", "fused")
            }
    args.output.write_text(json.dumps({"summary": summary, "per_case": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

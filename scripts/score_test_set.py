"""Score the independent iPhone test set once with the shipped learned head.

The pairs in dataset/apple/test/test_* are never read by training, the context experiments or the
held-out renders (those only read dataset/apple/case_* and untouched/). They are scored once, with
the shipped head and its shipped threshold, and the result is kept as the independent estimate of
localisation on new iPhone photos. Do not train or tune on them: the script refuses to overwrite an
existing record unless --force is given.

Metrics are the same as the held-out record: patch AUROC, top-2% patches inside the edit and the
hottest patch inside the edit (experiment_context_heads.localisation), and top candidate / calibrated
regions on the edit (render_held_out_cases.evaluate). Sheets show each edit with the true fill
outlined in green beside the learned heatmap.

Usage: python scripts/score_test_set.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genedittrace.learned.analysis import DEFAULT_HEAD, _rank, find_learned_regions
from genedittrace.learned.detector import PatchHead, image_score, score_map, smooth_patches
from genedittrace.learned.features import DEFAULT_BACKBONE, DinoPatchFeatures, patch_labels
from experiment_context_heads import localisation
from render_held_out_cases import CANDIDATE_RANK, evaluate, render
from train_patch_head import APPLE, REPOSITORY, auroc, load_pair


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", type=Path, default=APPLE / "test")
    parser.add_argument("--pattern", default="test_*", help="glob of pair folders under --test")
    parser.add_argument("--head", type=Path, default=DEFAULT_HEAD)
    parser.add_argument("--output", type=Path, default=REPOSITORY / "output" / "test_set")
    parser.add_argument("--force", action="store_true", help="overwrite an existing record")
    args = parser.parse_args()

    record = args.output / "summary.json"
    if record.is_file() and not args.force:
        sys.exit(f"{record} exists: the test set has already been scored. Use --force only if the test set "
                 "itself changed, never to try another model on it.")
    args.output.mkdir(parents=True, exist_ok=True)
    head = PatchHead.load(args.head)
    threshold = float(head.metadata["region_threshold"])
    extractor = DinoPatchFeatures(head.metadata.get("backbone", DEFAULT_BACKBONE))

    per_case: dict[str, dict] = {}
    for case in sorted(args.test.glob(args.pattern)):
        if not (list(case.glob("original.*")) and list(case.glob("edited.*"))):
            continue
        edited, original, mask = load_pair(case)
        probabilities = score_map(extractor, head, edited)
        smoothed = smooth_patches(probabilities)
        rows, columns = smoothed.shape
        labels = patch_labels(mask.astype(np.float32), positive=0.5, negative=0.05)[:rows, :columns]
        calibrated = find_learned_regions(smoothed, threshold)
        candidates = find_learned_regions(_rank(smoothed), CANDIDATE_RANK)
        regions = evaluate(smoothed, mask, calibrated, candidates)
        per_case[case.name] = {
            **localisation(smoothed, labels),
            **{key: regions[key] for key in ("edit_fraction", "top_candidate_hits", "top3_candidates_hit",
                                             "calibrated_regions", "calibrated_hits")},
            "image_score_edited": round(image_score(probabilities), 4),
            "image_score_original": round(image_score(score_map(extractor, head, original)), 4),
        }
        render(case.name, edited, mask, smoothed, calibrated, candidates, regions, args.output / f"{case.name}.jpg")
        print(f"  {case.name}: {per_case[case.name]}", flush=True)

    values = list(per_case.values())
    edited_scores = [value["image_score_edited"] for value in values]
    original_scores = [value["image_score_original"] for value in values]
    summary = {
        "head": str(args.head.relative_to(REPOSITORY) if args.head.is_relative_to(REPOSITORY) else args.head),
        "region_threshold": round(threshold, 4),
        "cases": len(values),
        "mean_patch_auroc": round(float(np.mean([value["patch_auroc"] for value in values])), 4),
        "median_patch_auroc": round(float(np.median([value["patch_auroc"] for value in values])), 4),
        "mean_top2pct_inside_edit": round(float(np.mean([value["top2pct_inside_edit"] for value in values])), 3),
        "peak_inside_edit": f"{sum(value['peak_inside_edit'] for value in values)}/{len(values)}",
        "top_candidate_on_edit": f"{sum(value['top_candidate_hits'] for value in values)}/{len(values)}",
        "top3_candidates_hit": f"{sum(value['top3_candidates_hit'] for value in values)}/{len(values)}",
        "edits_with_calibrated_region_on_edit": f"{sum(value['calibrated_hits'] > 0 for value in values)}/{len(values)}",
        "calibrated_regions_off_edit": sum(value["calibrated_regions"] - value["calibrated_hits"] for value in values),
        "image_score_edited_at_least_0.90": f"{sum(score >= 0.9 for score in edited_scores)}/{len(values)}",
        "image_auroc_edit_vs_own_original": round(auroc(np.r_[edited_scores, original_scores],
                                                        np.r_[np.ones(len(values)), np.zeros(len(values))]), 4),
    }
    record.write_text(json.dumps({"summary": summary, "per_case": per_case}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {record} and {len(values)} sheets")


if __name__ == "__main__":
    main()

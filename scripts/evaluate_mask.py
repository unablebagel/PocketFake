"""Evaluate a GenEditTrace JSON report against a binary ground-truth mask."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genedittrace.patches import Patch, rasterize_patch_scores


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def evaluate(report_path: Path, mask_path: Path, quantile: float = 0.92) -> dict[str, float]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    height = report["image"]["resolution"]["height"]
    width = report["image"]["resolution"]["width"]
    patches = []
    scores = []
    for item in report["patches"]:
        x1, y1, x2, y2 = item["bbox"]
        patches.append(Patch(item["index"], x1, y1, x2 - x1, y2 - y1))
        scores.append(item["score"])
    score_map = rasterize_patch_scores(patches, np.asarray(scores), (height, width))
    with Image.open(mask_path) as source:
        mask = np.asarray(source.convert("L").resize((width, height), Image.Resampling.NEAREST)) > 0
    threshold = max(0.50, float(np.quantile(score_map, quantile)))
    predicted = score_map >= threshold
    true_positive = int(np.sum(predicted & mask))
    false_positive = int(np.sum(predicted & ~mask))
    false_negative = int(np.sum(~predicted & mask))
    positive_count = int(np.sum(mask))
    negative_count = int(mask.size - positive_count)
    ranks = _average_ranks(score_map.ravel())
    auc = (
        (float(np.sum(ranks[mask.ravel()])) - positive_count * (positive_count + 1) / 2)
        / max(1, positive_count * negative_count)
    )
    return {
        "threshold": threshold,
        "mean_score_inside_mask": float(np.mean(score_map[mask])),
        "mean_score_outside_mask": float(np.mean(score_map[~mask])),
        "iou": true_positive / max(1, true_positive + false_positive + false_negative),
        "precision": true_positive / max(1, true_positive + false_positive),
        "recall": true_positive / max(1, true_positive + false_negative),
        "pixel_auroc": auc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a report against a binary edit mask")
    parser.add_argument("report", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument("--quantile", type=float, default=0.92)
    args = parser.parse_args()
    metrics = evaluate(args.report, args.mask, args.quantile)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

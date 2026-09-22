"""Command-line interface for GenEditTrace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pair import compare_pair
from .pipeline import analyze_image


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="genedittrace", description="Explainable localized image-edit forensics")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="analyze a JPEG or PNG image")
    analyze.add_argument("image", type=Path)
    analyze.add_argument("--output", "-o", type=Path, default=Path("output"))
    analyze.add_argument('--profile', choices=('balanced', 'legacy', 'contextual'), default='balanced',
                         help='balanced uses supported compression history; contextual enables experimental residual fusion; legacy reproduces v0.1')
    analyze.add_argument(
        "--patch-size", type=int, default=None,
        help="patch width in pixels; default scales automatically with image resolution",
    )
    analyze.add_argument(
        "--stride", type=int, default=None,
        help="patch step in pixels; default is half the effective patch size",
    )
    compare = subparsers.add_parser(
        "compare", help="align an edited/original pair and derive a reference mask"
    )
    compare.add_argument("edited", type=Path)
    compare.add_argument("original", type=Path)
    compare.add_argument("--output", "-o", type=Path, default=Path("output") / "pair")
    compare.add_argument(
        "--report", type=Path, default=None,
        help="optional analyze report.json to evaluate against the paired mask",
    )
    return parser


def _print_report(report: dict) -> None:
    image = report["image"]
    resolution = image.get('analysis_resolution', image["resolution"])
    print(f"Image: {image['filename']}")
    print(f"Resolution: {resolution['width']} x {resolution['height']}")
    jpeg = image.get("jpeg")
    quality = jpeg.get("quality_estimate") if jpeg else None
    print(f"JPEG quality estimate: {quality if quality is not None else 'not applicable'}")
    for evidence in report.get('provenance_evidence', []):
        print(f"Metadata evidence: {evidence['description']}")
    print("\nSuspicious regions:")
    regions = report["suspicious_regions"]
    if not regions:
        print("No region exceeded the relative anomaly threshold.")
    for number, region in enumerate(regions, start=1):
        print(f"\nRegion {number}")
        print(f"Bounding box: {region['bbox']}")
        print(f"Score: {region['score']:.3f}")
        print("Evidence:")
        for evidence in region["evidence"]:
            print(f"- {evidence['description']} (signal strength {evidence['strength']:.3f})")
    print("\nOutputs:")
    for name, path in report["outputs"].items():
        print(f"{name}: {path}")
    print("\nInterpretation: anomalies are leads for examiner review, not proof of generative editing.")


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        if args.command == "analyze":
            if args.image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                raise ValueError("Input must be a JPEG or PNG image")
            report = analyze_image(args.image, args.output, args.patch_size, args.stride, args.profile)
            _print_report(report)
        elif args.command == "compare":
            result = compare_pair(args.edited, args.original, args.output, args.report)
            alignment = result["alignment"]
            mask = result["reference_mask"]
            print(f"Alignment crop: {alignment['crop_from_original']}")
            print(f"Background median difference: {mask['background_difference_median']:.3f}")
            print(f"Reference mask bounding box: {mask['mask_bbox']}")
            print(f"Reference mask image fraction: {mask['mask_fraction']:.3%}")
            if result["evaluation"]:
                metrics = result["evaluation"]
                print("\nLocalization evaluation:")
                print(f"Pixel AUROC: {metrics['pixel_auroc_histogram_approximation']:.4f}")
                print(f"IoU: {metrics['iou']:.4f}")
                print(f"Precision: {metrics['precision']:.4f}")
                print(f"Recall: {metrics['recall']:.4f}")
            print("\nOutputs:")
            for name, path in result["outputs"].items():
                print(f"{name}: {path}")
            print("\nThe paired mask is a derived reference, not an editor-exported selection mask.")
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()

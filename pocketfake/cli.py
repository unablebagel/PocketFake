"""Command-line interface for PocketFake."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pair import compare_pair
from .pipeline import analyze_image
from .provenance import scan_provenance


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pocketfake", description="Explainable localized image-edit forensics")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="analyze a JPEG or PNG image")
    analyze.add_argument("image", type=Path)
    analyze.add_argument("--output", "-o", type=Path, default=Path("output"))
    analyze.add_argument('--residual-profile', choices=('balanced', 'legacy', 'contextual'), default='balanced',
                         help='balanced uses supported compression history; contextual enables experimental residual fusion; legacy reproduces v0.1')
    analyze.add_argument(
        "--patch-size", type=int, default=None,
        help="patch width in pixels; default scales automatically with image resolution",
    )
    analyze.add_argument(
        "--stride", type=int, default=None,
        help="patch step in pixels; default is half the effective patch size",
    )
    analyze.add_argument(
        "--profile", choices=("visual", "statistical"), default="visual",
        help="visual prioritizes seams and pattern continuity; statistical preserves the legacy residual fusion",
    )
    analyze.add_argument(
        "--learned", action="store_true",
        help="add the learned DINOv2 patch detector as primary pixel evidence (needs the learned extra)",
    )
    analyze.add_argument(
        "--learned-head", type=Path, default=None,
        help="trained head .npz; defaults to pocketfake/learned/weights/head.npz",
    )
    provenance = subparsers.add_parser(
        "provenance",
        help="report declared generative-edit provenance (XMP, IPTC, C2PA) for any image container",
    )
    provenance.add_argument("image", type=Path)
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


def _print_provenance(provenance: dict) -> None:
    print(f"Provenance verdict: {provenance['verdict']}")
    for finding in provenance["findings"]:
        print(f"- {finding}")
    if provenance["verdict"] == "no_provenance_markers":
        print("- no generative-edit declaration found; absence does not show the image is unedited")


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
    learned = report.get("learned")
    if learned:
        print("\nPrimary pixel evidence: learned detector")
        print(f"Image score: {learned['image_score']:.3f}")
        print(f"Calibrated regions (probability >= {learned['region_threshold']:.3f}):")
        if not learned["calibrated_regions"]:
            print("None exceeded the calibrated threshold.")
        for number, region in enumerate(learned["calibrated_regions"], start=1):
            print(f"L{number}: bbox {region['bbox']} peak {region['score']:.3f} over {region['patch_count']} patches")
        print("Ranked candidates (top 2% of this image; where to look, not whether edited):")
        for number, region in enumerate(learned["ranked_candidates"], start=1):
            print(f"C{number}: bbox {region['bbox']} over {region['patch_count']} patches")
    print("\nHandcrafted suspicious regions:" if learned else "\nSuspicious regions:")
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
    print("\nMetadata fallback (corroboration only; strippable and forgeable):")
    _print_provenance(report["provenance"])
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
            report = analyze_image(
                args.image, args.output, args.patch_size, args.stride, args.profile,
                learned=args.learned, learned_head=args.learned_head,
                residual_profile=args.residual_profile,
            )
            _print_report(report)
        elif args.command == "provenance":
            if not args.image.is_file():
                raise FileNotFoundError(f"Image not found: {args.image}")
            provenance = scan_provenance(args.image)
            _print_provenance(provenance)
            print(f"\n{provenance['limitations']}")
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

# Cross-editor development audit

The active repository and dataset are in `C:\Users\hojjw\SIT\DF-Team-K9ines`.
Frozen audit runs were transferred from the initial staging workspace; final
verification and evaluation run in this repository. The three older
`dataset/case_001`, `case_002`, and `case_003` examples were excluded as requested.

## Findings

The previous scoring rule largely assumes that synthesis removes noise and fine
detail. That was useful for the Samsung tray but did not identify the Krea object
replacement or these Apple removals. The local Krea example replaces two objects
on a desk with sunglasses. The Apple examples remove objects from grass, gravel,
and paving. All three supplied Apple pairs are relatively small JPEG exports
with an estimated quality of 87. This audit cannot distinguish a limitation of
the editor traces from traces lost during export or resizing.

## Implemented changes

- DCT coefficient lattice analysis now checks for JPEG history inside PNG files.
  It estimates a candidate prior quantization table from the analyzed image alone.
  Strong support for a common lattice permits local departures to drive fusion.
- The default `balanced` profile uses this signal for PNG files when its global
  lattice error is below 0.12 and at least 1,024 active coefficients support it.
  It keeps the previous JPEG scoring branch, avoiding the observed regressions.
- Float-precision Gaussian residuals avoid the 8-bit blur's quantization steps.
  The existing scoring branch remains available for reproduction; the experimental
  `contextual` profile uses the new residual in scoring, with Haar noise estimates
  and comparisons to patches with similar brightness and coarse structure.
- Embedded generation-workflow metadata is reported separately from localization.
  It never supplies a mask or an editor-specific score adjustment.
- Orientation-corrected analysis dimensions are recorded separately from encoded
  dimensions and used by the CLI.
- Dataset runners save separate baseline/refined reports and paired comparisons.

## Result on the supplied Krea case

| Metric | Previous baseline | Refined default |
|---|---:|---:|
| Pixel AUROC | 0.2582 | 0.9995 |
| IoU | 0.0000 | 0.8073 |
| Precision | 0.0000 | 0.8110 |
| Recall | 0.0000 | 0.9944 |

The revised detector produces one box, `[352, 224, 544, 368]`, around the sunglasses.
The original image was used only to derive the evaluation reference. The detector
estimated the retained JPEG quality as 87 using the edited PNG alone.

## Apple findings and limitations

The default still misses the three Apple edits at its decision threshold. In the
experimental contextual profile, the cathedral case's AUROC increased from 0.4201
to 0.6069 and recall from zero to 0.1390, but precision was only 0.0159. The other
two cases regressed. This evidence does not support making contextual fusion the
default or claiming reliable Apple Intelligence localization.

The PNG improvement does not imply that JPEG re-exports, rescaled inputs, or all
Krea edits will retain the same coefficient trace. Genuine recompression,
resampling, compositing, and strong edges can also cause statistical anomalies.

The supplied Samsung original-only control is included in the audit. The legacy
detector already produced eight candidate regions on it. A candidate region is
not an image-level verdict, and the current tool is not calibrated to a target
false-positive rate.

## Evaluation interpretation

These are development results on images inspected during refinement, not a
held-out test. Masks are derived from aligned RGB differences with closing and
hole filling. The current reference builder retains the largest component, so
it can omit other edits in multi-object cases. Resulting metrics are provisional
and should not be presented as exact ground-truth localization accuracy.

The unchanged decision rule is a pixel score at or above the larger of 0.50 and
the 90th percentile of patch scores. AUROC is approximated with 4,096 histogram
bins. The same reference mask and decision rule are used for both profiles.

For reproducible results, consult `output/refinement/comparison.json` and per-case
images under `output/refinement/references`. The contextual experiment is saved
separately in `output/refinement/comparison_contextual.json`.

## Commands

Run from this workspace using a Python environment with the declared dependencies:

```powershell
python -m pocketfake analyze C:\Users\hojjw\SIT\DF-Team-K9ines\dataset\local\case_A001\edited.png --output output\krea
python scripts\dataset_audit.py C:\Users\hojjw\SIT\DF-Team-K9ines\dataset --residual-profile balanced --output output\refinement\balanced
python scripts\evaluate_dataset.py C:\Users\hojjw\SIT\DF-Team-K9ines\dataset
python -m unittest discover -s tests -v
```

Tests cover sub-byte residual precision, a localized break in JPEG history after
conversion to PNG, exact JPEG score preservation between legacy and balanced,
orientation, overlapping coverage, pair alignment, and synthetic localization.

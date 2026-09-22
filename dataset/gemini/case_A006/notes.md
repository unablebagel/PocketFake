# Case A006 Notes

## Edit Details
- **Description:** Localized object erasure via Magic Eraser.
- **Tool:** Google Photos Magic Eraser.
- **Image Fraction Edited:** 0.039%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [804, 1400, 888, 1560]
- **Pixel AUROC:** 0.9986
- **IoU:** 0.0230
- **Precision:** 0.0230
- **Recall:** 1.0000

## Forensic Observations
- **True Positive:** Region 1 `[720, 1296, 1080, 1944]` (score 0.751) enveloped the ground-truth edit region (`[804, 1400, 888, 1560]`), achieving a perfect 1.0000 recall on modified pixels.
- **False Positives:** Regions 2 through 8 triggered on high-detail/noise boundary transitions towards the lower portion of the frame (Y: 2700–3744), significantly lowering precision and IoU.
- **Diagnostic Takeaway:** Extremely high Pixel AUROC (0.9986) confirms strong patch discrimination at the edited site despite the microscopic edit area (0.039%).

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict]
- **ZeroGPT:** [Score/Verdict]
- **Illuminarty:** [Score/Verdict]
- **TruthScan:** [Score/Verdict]
- **Scanly:** [Score/Verdict]
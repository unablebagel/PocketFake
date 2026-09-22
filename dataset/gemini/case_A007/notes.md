# Case A007 Notes

## Edit Details
- **Description:** Localized object erasure via Magic Eraser.
- **Tool:** Google Photos Magic Eraser.
- **Image Fraction Edited:** 0.954%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [1032, 1388, 1264, 2168]
- **Pixel AUROC:** 0.8852
- **IoU:** 0.2506
- **Precision:** 0.3614
- **Recall:** 0.4498

## Forensic Observations
- **True Positive:** Region 1 `[1008, 1224, 1296, 1872]` (score 0.635) and Region 2 `[1080, 1944, 1188, 2088]` (score 0.610) accurately overlapped the ground-truth modification zone (`[1032, 1388, 1264, 2168]`).
- **False Positives:** Minor false alarm regions detected near top border edges (Regions 3 & 4) and scattered background tiles (Regions 5–8) driven by texture simplification statistics.
- **Diagnostic Takeaway:** Solid localization performance with IoU reaching 0.2506 and AUROC 0.8852, demonstrating effective multi-region coverage over the vertical edit patch.

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict]
- **ZeroGPT:** [Score/Verdict]
- **Illuminarty:** [Score/Verdict]
- **TruthScan:** [Score/Verdict]
- **Scanly:** [Score/Verdict]
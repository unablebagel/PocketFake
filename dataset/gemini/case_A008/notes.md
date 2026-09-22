# Case A008 Notes

## Edit Details
- **Description:** Localized object erasure via Magic Eraser.
- **Tool:** Google Photos Magic Eraser.
- **Image Fraction Edited:** 0.235%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [1032, 1884, 1184, 2116]
- **Pixel AUROC:** 0.8401
- **IoU:** 0.1178
- **Precision:** 0.2556
- **Recall:** 0.1794

## Forensic Observations
- **True Positive:** Region 1 `[1044, 1944, 1152, 2052]` (score 0.713) directly intersected the ground-truth edit region (`[1032, 1884, 1184, 2116]`), successfully capturing core inpainting artifacts.
- **False Positives:** Multiple background false alarms triggered across non-edited regions (e.g., Regions 2, 3, 4, 8) due to localized texture variance and compression boundaries, pulling Precision down to 0.2556.
- **Diagnostic Takeaway:** Achieved solid spatial discrimination with an AUROC of 0.8401 on a very subtle edit (0.235% image fraction).

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict]
- **ZeroGPT:** [Score/Verdict]
- **Illuminarty:** [Score/Verdict]
- **TruthScan:** [Score/Verdict]
- **Scanly:** [Score/Verdict]
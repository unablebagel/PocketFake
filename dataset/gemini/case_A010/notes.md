# Case A010 Notes

## Edit Details
- **Description:** Localized object erasure via Magic Eraser.
- **Tool:** Google Photos Magic Eraser.
- **Image Fraction Edited:** 1.294%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [1640, 2060, 2252, 2580]
- **Pixel AUROC:** 0.7133
- **IoU:** 0.0000
- **Precision:** 0.0000
- **Recall:** 0.0000

## Forensic Observations
- **Missed Detection (Zero Overlap):** The actual edit occurred at `[1640, 2060, 2252, 2580]`, but no proposed bounding boxes intersected this region, resulting in 0.0000 Precision, Recall, and IoU.
- **False Positives:** Candidate regions triggered primarily on unedited mid-frame and upper tiles (e.g., Region 1 `[1224, 1872, 1332, 2124]`, Region 2 `[612, 972, 792, 1116]`).
- **Forensic Diagnosis:** Mirrors the known blind spot identified in `dataset/samsung/case_A004`. The generative inpainting blended smoothly into the surrounding texture without leaving strong 8x8 boundary or high-frequency residual anomalies, slipping past the detector threshold.

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict]
- **ZeroGPT:** [Score/Verdict]
- **Illuminarty:** [Score/Verdict]
- **TruthScan:** [Score/Verdict]
- **Scanly:** [Score/Verdict]
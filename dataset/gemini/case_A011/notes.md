# Case A011 Notes

## Edit Details
- **Description:** Localized object erasure via Magic Eraser.
- **Tool:** Google Photos Magic Eraser.
- **Image Fraction Edited:** 0.370%

## GenEditTrace Metrics
- **Resolution:** 4000 x 2252
- **Reference Mask Bounding Box:** [1968, 1252, 2252, 1472]
- **Pixel AUROC:** 0.9035
- **IoU:** 0.0725
- **Precision:** 0.0773
- **Recall:** 0.5414

## Forensic Observations
- **True Positive:** Localization captured the target edit zone (`[1968, 1252, 2252, 1472]`) with over 54% pixel recall (Recall: 0.5414) and a strong Pixel AUROC of 0.9035.
- **False Positives:** Precision remained low (0.0773) due to extraneous proposal boxes triggered on flat/smooth background surfaces, reducing overall IoU to 0.0725.
- **Diagnostic Takeaway:** Consistent with earlier cases: high detection sensitivity over the localized generative inpainting boundary, accompanied by false alarms on low-frequency background patches.

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict]
- **ZeroGPT:** [Score/Verdict]
- **Illuminarty:** [Score/Verdict]
- **TruthScan:** [Score/Verdict]
- **Scanly:** [Score/Verdict]
# Case A003 Notes

## Edit Details
- **Description:** <<-- [EDIT HERE: What object/person was erased and where in the photo?]
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** 1.791%

## GenEditTrace Metrics
- **Resolution:** 4000 x 2252
- **Reference Mask Bounding Box:** [1820, 1180, 2396, 1564]
- **Pixel AUROC:** 0.8687
- **IoU:** 0.0380
- **Precision:** 0.0475
- **Recall:** 0.1590

## Forensic Observations
- **True Positives (Boxed):** Localization hit the ground-truth edit region at [1820, 1180, 2396, 1564] with 15.90% pixel recall and an overall Pixel AUROC of 0.8687. <<-- [EDIT HERE: Which candidate region/box matched?]
- **Heatmap Hit (Unboxed / Borderline):** <<-- [EDIT HERE: Did the erased boundaries light up clearly on heatmap.png?]
- **False Positives:** Precision remained low (0.0475) due to extraneous proposal boxes triggered on unedited background surfaces. <<-- [EDIT HERE: What background elements (e.g. sky, pavement, foliage) caused false alarms?]
- **Diagnostic Takeaway:** AUROC (0.8687) indicates solid underlying artifact discrimination across the image, but thresholding produced excessive false alarms on flat background textures.

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict] <<-- [EDIT HERE]
- **ZeroGPT:** [Score/Verdict] <<-- [EDIT HERE]
- **Illuminarty:** [Score/Verdict] <<-- [EDIT HERE]
- **TruthScan:** [Score/Verdict] <<-- [EDIT HERE]
- **Scanly:** [Score/Verdict] <<-- [EDIT HERE]
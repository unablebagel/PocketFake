# Case A004 Notes

## Edit Details
- **Description:** <<-- [EDIT HERE: What object/person was erased and where in the photo?]
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** 8.755%

## GenEditTrace Metrics
- **Resolution:** 721 x 1280
- **Reference Mask Bounding Box:** [0, 602, 553, 824]
- **Pixel AUROC:** 0.3503
- **IoU:** 0.0000
- **Precision:** 0.0000
- **Recall:** 0.0000

## Forensic Observations
- **True Positives (Boxed):** Zero hits (0.0000 Precision, Recall, and IoU). No proposed bounding boxes intersected the reference mask at [0, 602, 553, 824].
- **Heatmap Hit (Unboxed / Borderline):** Inverted detection signal (Pixel AUROC 0.3503, Mean inside mask 0.1638 vs outside 0.2434). The inpainting patch registered as *less* anomalous than natural background noise. <<-- [EDIT HERE: Did heatmap.png show a dark/cold hole over the edit?]
- **False Positives:** 36,782 pixels were falsely flagged elsewhere in the image while the actual edit was completely missed. <<-- [EDIT HERE: What areas were flagged instead?]
- **Diagnostic Takeaway:** False negative / smooth-inpaint failure mode. Magic Eraser's generative fill blended so cleanly into local structure that it removed natural sensor noise, causing the detector to rank it lower than unedited texture.

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict] <<-- [EDIT HERE]
- **ZeroGPT:** [Score/Verdict] <<-- [EDIT HERE]
- **Illuminarty:** [Score/Verdict] <<-- [EDIT HERE]
- **TruthScan:** [Score/Verdict] <<-- [EDIT HERE]
- **Scanly:** [Score/Verdict] <<-- [EDIT HERE]
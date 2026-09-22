# Case A005 Notes

## Edit Details
- **Description:** <<-- [EDIT HERE: What object/person was erased and where in the photo?]
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** 8.323%

## GenEditTrace Metrics
- **Resolution:** 853 x 1280
- **Reference Mask Bounding Box:** [0, 610, 234, 1176]
- **Pixel AUROC:** 0.3318
- **IoU:** 0.0000
- **Precision:** 0.0000
- **Recall:** 0.0000

## Forensic Observations
- **True Positives (Boxed):** Zero hits (0.0000 Precision, Recall, and IoU). The edit zone along the left edge [0, 610, 234, 1176] was completely bypassed by the detector.
- **Heatmap Hit (Unboxed / Borderline):** Inverted detection signal (Pixel AUROC 0.3318, Mean inside mask 0.1439 vs outside 0.2247). Similar to case A004, the edited area exhibited lower anomaly scores than natural surrounding detail. <<-- [EDIT HERE: Describe visual appearance on heatmap.png]
- **False Positives:** 84,381 pixels were flagged outside the edit area across background textures. <<-- [EDIT HERE: What structures triggered the false positives?]
- **Diagnostic Takeaway:** Second clean false negative on mobile-resolution inputs (853 x 1280). Indicates a systematic blind spot where aggressive inpainting smoothing suppresses noise below normal background levels rather than leaving identifiable high-frequency residuals.

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict] <<-- [EDIT HERE]
- **ZeroGPT:** [Score/Verdict] <<-- [EDIT HERE]
- **Illuminarty:** [Score/Verdict] <<-- [EDIT HERE]
- **TruthScan:** [Score/Verdict] <<-- [EDIT HERE]
- **Scanly:** [Score/Verdict] <<-- [EDIT HERE]
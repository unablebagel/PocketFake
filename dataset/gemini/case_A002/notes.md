# Case A002 Notes

## Edit Details
- **Description:** Erased 6 people across three distinct clusters: 3 individual on the far left, 2 individual in the center ground and 1 on the far-right rocks
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** 1.633%

## GenEditTrace Metrics
- **Resolution:** 4000 x 2252
- **Reference Mask Fraction:** 1.633%
- **Pixel AUROC:** 0.8799
- **IoU:** 0.0400
- **Precision:** 0.0452
- **Recall:** 0.2569
- **Findings:** Region 6 correctly overlapped the edit region, but several false positive boxes were triggered on smooth/sky background areas.


## Visual & Overlay Observations

- **True Positives (Boxed):** Region 5 and Region 6 directly overlap the primary edited clusters, capturing the local inpainting residuals and texture boundary changes.
- **Heatmap Hit (Unboxed / Borderline):** The heatmap exhibits noticeable signal activation over the center edit zones, indicating that the low-level noise and frequency extractors detected anomalies, even where surrounding local peak scores hovered near or just below the candidate proposal threshold.
- **Missing Overlay Marking / Missed Edit:** The single individual erased on the far-right rock formation was completely omitted from the final bounding boxes. On the heatmap, this region shows weak to negligible contrast against the surrounding rock texture, demonstrating that the inpainting engine blended the high-frequency surface detail well enough to evade patch thresholding.
- **False Positives:** The remaining candidate bounding boxes (Regions 1–4, 7+) are clustered across uniform sky areas, triggered by flat noise profiles and regular JPEG 8x8 block boundaries rather than generative manipulation.
- **Forensic Takeaway:** GenEditTrace effectively identifies multi-person inpainting clusters when texture disruption is pronounced (Regions 5 and 6). However, isolated edits against naturally rough textures (the far-right rock) can slip under the detection threshold, while smooth background regions (sky) continue to suffer from high false-alarm rates.

## External Benchmark Results
- **Hive:** 0% AI-Generated image/ 0% Deepfake - Missed edit (Treated entire image as unaltererd).
- **DeepAI:** 3% AI Likelihood (High Confidence, "REAL") - Missed edit (failed to detect localized generative)
- **ZeroGPT:** 3% AI Likelihood, (Low Confidence, "REAL") - Missed edit (global classifier overloed pixel manipulation).
- **Illuminarty:** 0.5% AI Probability Missed Edit ( No localized anomaly  flagged).
- **TruthScan:** 3% AI Probability, (High Confidence, "Real") - Missed Edit (Clean false negative)
- **Scanly:** 90% Authenticity Score (Likely Authentic) - Missed edit (Passed EXIF, noise, and ELA checks; only flagged an OS-level file modification time stamp).
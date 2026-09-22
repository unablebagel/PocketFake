# Case A002 Notes

## Edit Details
- **Description:** Erased 6 people across three distinct clusters: 3 individuals on the far left, 2 individuals in the center ground and 1 individual on the far-right rocks
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** 1.633%

## GenEditTrace Metrics
- **Resolution:** 4000 x 2252
- **Reference Mask Bounding Box:** [1660, 1280, 2236, 1764]
- **Reference Mask Fraction:** 1.633%
- **Pixel AUROC:** 0.8799
- **IoU:** 0.0400
- **Precision:** 0.0452
- **Recall:** 0.2569

## Visual & Overlay Observations

- **True Positive (Boxed):** Region 5 and Region 6 directly overlap the primary edited clusters, capturing local inpainting residuals and texture boundary changes.
- **False Negative (Unboxed / Missed Edit):** The individual erased on the far-right rock formation was completely omitted from the proposed bounding boxes. On `heatmap.png`, this region displays negligible anomaly contrast against the surrounding rock texture, demonstrating that inpainting blended into the high-frequency surface well enough to evade detection and lowering overall recall.
- **False Positive (False Alarm):** The remaining proposed bounding boxes (Regions 1–4, 7,8) are clustered across uniform sky areas, triggered by flat noise profiles and regular JPEG 8×8 block boundaries rather than generative manipulation.
- **True Negative (Correctly Ignored):** Large portions of the unaltered ocean water and lower foreground rocks remained unflagged, showing that normal camera noise and natural textures did not trigger false alarms outside of the sky.
- **Heatmap Activation (Borderline):** The heatmap displays noticeable signal activation over the center edit zones, confirming low-level feature extraction detected anomalies even where scores fell just below the box proposal threshold.
- **Forensic Takeaway:** GenEditTrace effectively flags multi-person inpainting clusters when texture disruption is pronounced (Regions 5 and 6). However, isolated edits against rough natural surfaces can slip under the detection threshold (False Negative), while flat backgrounds like clear sky remain prone to false alarms (False Positive).

## External Benchmark Results
- **Hive:** 0% AI-Generated / 0% Deepfake — **Missed edit** (Global pooling diluted the 1.63% edit across untouched pixels).
- **DeepAI:** 3% AI Likelihood (High Confidence, "REAL") — **Missed edit** (Whole-frame classifier failed to flag localized inpainting).
- **ZeroGPT:** [3% AI Likelihood] (Low Confidence, "REAL") — **Missed edit** (Whole-frame model failed to detect localized generative replacement).
- **Illuminarty:** [0.5% AI Probability]— **Missed edit** (Inpainting footprint did not register as fully synthetic generation).
- **TruthScan:** 3% AI Probability (High Confidence, "REAL") — **Missed edit** (High-confidence false negative on localized object removal).
- **Scanly:** [90% Authenticity Score ("Likely Authentic")] — **Missed edit** (Passed EXIF, noise uniformity, and ELA checks; only triggered a minor OS file modification timestamp warning).
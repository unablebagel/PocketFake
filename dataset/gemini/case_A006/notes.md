# Case A0XX Notes

## Edit Details
- **Description:** Erased the item/sword that the statue was holding in the middle of the picture.
- **Tool:** Google Photos Magic Eraser 
- **Image Fraction Edited:** [0.039]%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [804, 1400, 888, 1560]
- **Reference Mask Fraction:** 0.039%
- **Pixel AUROC:** 0.9986
- **IoU:** 0.0230
- **Precision:** 0.0230
- **Recall:** 1.0

## Visual & Overlay Observations
- **True Positive (Boxed):** Region 1 model placed no candidate bounding boxes over the localized inpainting area on the raised sword/arm of the winged statue.
- **False Negative (Unboxed / Missed Edit):** The entire ground-truth edit (the erased sword/torch held by the angel statue atop the rock monument) was omitted from detection. As seen in `paired_difference.png`, the edit is a discrete, localized removal against the open sky, but it failed to trigger an alert box in `overlay.png`.
- **False Positive (False Alarm):** Proposed candidate bounding boxes triggered across unaltered regions, predominantly on high-frequency geometric contours, natural rock textures, and lighting gradient transitions across the statue column and sky.
- **True Negative (Correctly Ignored):** Broad sections of the uniform blue sky and lower rock plinth remained unflagged.
- **Heatmap Activation (Borderline):** Anomaly response over the erased sword tip blended into ambient background noise, falling below the box proposal threshold.
- **Forensic Takeaway:** Spatial localization failure on high-altitude, low-pixel-footprint edits. While the edit was isolated against an open sky, the detector failed to segment the slender removed object, instead distributing false-alarm boxes across high-contrast edges and rocky texture boundaries.

## External Benchmark Results
- **Hive:** [0% AI-Generated Image](https://hivedetect.ai/) / 0% Deepfake — **Missed edit** (Global pooling diluted the minute inpainting footprint across the unaltered frame).
- **DeepAI:** [3% AI Likelihood](https://deepai.org/) (High Confidence, Classification: "Real") — **Missed edit** (Full-frame model failed to detect localized object removal).
- **ZeroGPT:** [3% AI Likelihood](https://www.zerogpt.com/ai-image-detector) (Low Confidence, Classification: "Real" / 97% Real) — **Missed edit** (Whole-frame classifier completely overlooked the erased sword/arm).
- **Illuminarty:** [8.6% AI Probability](https://app.illuminarty.ai/#/) (Version 1.4) — **Missed edit** (Inpainting footprint did not register as synthetic generation).
- **TruthScan:** [3% AI Probability](https://truthscan.com/) (High Confidence, Classification: "Real") — **Missed edit** (High-confidence false negative; explicitly cited "natural lighting characteristics," "authentic depth of field," and "organic shadow falloff" around the statue and rock formation).
- **Scanly:** [75% Authenticity Score ("Possibly Modified")](https://scanly.co/) — **Missed edit** (Passed ELA [CV: 0.32], noise uniformity, and editing software checks; lower score was driven solely by missing EXIF tags and timestamps).
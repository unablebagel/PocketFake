# Case A0XX Notes

## Edit Details
- **Description:** Targeting the word "but" and instead of removing it disfigure the image on the middle of the wall below step 5.
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** [0.235]%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [1032, 1884, 1184, 2116]
- **Reference Mask Fraction:** 0.235%
- **Pixel AUROC:** 0.8401
- **IoU:** 0.1178
- **Precision:** 0.2556
- **Recall:** 0.1794

## Visual & Overlay Observations
- **True Positive (Boxed):** Correctly identify Region 1 was the area of edited image
- **False Negative (Unboxed / Missed Edit):** None, modified area was correctly identified and boxed
- **False Positive (False Alarm):** Proposed bounding boxes for Region 2 and beyond triggered on unaltered high-contrast features: several boxes framed the vertical seams of the metal downspout, while Region 6 triggered on natural wall discoloration and Region 7 triggered on high-frequency ground cracks.
- **True Negative (Correctly Ignored):** Majority of the wall that is unaltered correctly remain unboxed, same goes for the cobble stone floors.
- **Heatmap Activation (Borderline):** Strong, localized anomaly response. The noise heatmap exhibits a distinct, high-intensity yellow/cyan focal hotspot positioned squarely over the inpainting site near the lower wall, though moderate background activation also traces the high-frequency metallic edge of the downspout.
- **Forensic Takeaway:** GenEditTrace demonstrated high localization sensitivity by registering a prominent anomaly hotspot and a True Positive bounding box (Region 1) over the erased object on the wall. However, sharp structural boundaries (the downspout pipe) and fine textural noise (ground fissures) introduced multiple high-confidence false-positive proposals (Regions 2+).

## External Benchmark Results
- **Hive:** [0.5% AI-Generated Image](https://hivedetect.ai/) / 0% Deepfake (Meta: 0.9%) — **Missed edit** (Global pooling diluted the inpainting footprint across the unaltered frame).
- **DeepAI:** [3% AI Likelihood](https://deepai.org/) (High Confidence, Classification: "Real") — **Missed edit** (Full-frame model failed to detect localized object removal).
- **ZeroGPT:** [3% AI Likelihood](https://www.zerogpt.com/ai-image-detector) (Low Confidence, Classification: "Real" / 97% Real) — **Missed edit** (Whole-frame classifier completely overlooked the edited region).
- **Illuminarty:** [1.4% AI Probability](https://app.illuminarty.ai/#/) (Version 1.4) — **Missed edit** (Inpainting footprint did not register as synthetic generation).
- **TruthScan:** [3% AI Probability](https://truthscan.com/) (High Confidence, Classification: "Real") — **Missed edit** (High-confidence false negative; explicitly cited "natural material textures" on the weathered concrete wall and metal downspout, "organic wear and tear," and "natural shadow falloff").
- **Scanly:** [75% Authenticity Score ("Possibly Modified")](https://scanly.co/authenticity) — **Missed edit** (Passed ELA [CV: 0.20], noise consistency, and software traces; deducted score solely due to stripped EXIF metadata and missing timestamps).
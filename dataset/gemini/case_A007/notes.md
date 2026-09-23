# Case A0XX Notes

## Edit Details
- **Description:** Erased a landmark of a Tower in the middle of the image behind the area of grass.
- **Tool:** Google Photos Magic Eraser 
- **Image Fraction Edited:** [0.954]%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [1032, 1388, 1264, 2168]
- **Reference Mask Fraction:** 0.954%
- **Pixel AUROC:** 0.8852
- **IoU:** 0.2506
- **Precision:** 0.3614
- **Recall:** 0.4498

## Visual & Overlay Observations
- **True Positive (Boxed):** Region 1 is correctly identified
- **False Negative (Unboxed / Missed Edit):** None because actual edit was enclosed in Region 1.
- **False Positive (False Alarm):** Region 2+ are placed on unaltered skies and distant building wall.
- **True Negative (Correctly Ignored):** Correct. Large big grass patch in front of the pictures are correctly remained unboxed.
- **Heatmap Activation (Borderline):** Diffuse and noisy activation. Rather than producing a clean, high-intensity hotspot centered solely on the erased structure/tower, the heatmap shows scattered low-to-medium anomaly noise dispersed across the sky and background edges, resulting in a weak signal-to-noise ratio over the actual edit boundary.
- **Forensic Takeaway:** GenEditTrace successfully framed the primary edit zone within Region 1, demonstrating baseline localization sensitivity against open sky. However, low anomaly contrast on the heatmap allowed flat background gradients (sky and distant building contours) to generate multiple high-confidence false-positive proposals (Region 2+), while textured natural foregrounds like grass were reliably ignored.

## External Benchmark Results
- **Hive:** [0% AI-Generated Image](https://hivedetect.ai/) / 0% Deepfake — **Missed edit** (Global pooling diluted the inpainting footprint across the unaltered vegetation and cloudy sky).
- **DeepAI:** [3% AI Likelihood](https://deepai.org/) (High Confidence, Classification: "Real") — **Missed edit** (Full-frame model failed to detect localized generative replacement).
- **ZeroGPT:** [3% AI Likelihood](https://www.zerogpt.com/ai-image-detector) (Low Confidence, Classification: "Real" / 97% Real) — **Missed edit** (Whole-frame classifier completely overlooked the object removal).
- **Illuminarty:** [1.7% AI Probability](https://app.illuminarty.ai/#/) (Version 1.4) — **Missed edit** (Inpainting footprint did not register as synthetic generation).
- **TruthScan:** [3% AI Probability](https://truthscan.com/) (High Confidence, Classification: "Real") — **Missed edit** (High-confidence false negative; explicitly cited "natural texture of vegetation," "genuine cloud formations," and "organic shadow falloff").
- **Scanly:** [75% Authenticity Score ("Possibly Modified")](https://scanly.co/) — **Missed edit** (Passed ELA [CV: 0.42], noise uniformity, and editing software checks; score reduction was solely due to stripped EXIF metadata and missing timestamps).
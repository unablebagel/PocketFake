# Case A0XX Notes

## Edit Details
- **Description:** Erased 2 individuals standing left of the horse tamers that are both in black suits.
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** [8.323]%

## GenEditTrace Metrics
- **Resolution:** 853 x 1280
- **Reference Mask Bounding Box:** [0, 610, 234, 1176]
- **Reference Mask Fraction:** 8.323%
- **Pixel AUROC:** 0.3318
- **IoU:** 0.0
- **Precision:** 0.0
- **Recall:** 0.0

## Visual & Overlay Observations
- **True Positive (Boxed):** [Identify if any candidate bounding box on overlay.png overlapped the erased horse/carriage area, e.g., Region X].
- **False Negative (Unboxed / Missed Edit):** The inpainting region where the carriage/horse elements were removed was largely omitted from detection. On `heatmap.png`, the cobbled street shows minimal anomaly response, indicating the synthetic cobblestone fill blended effectively with the surrounding high-frequency ground texture.
- **False Positive (False Alarm):** Candidate bounding boxes triggered on unaltered high-contrast and structured background zones, including the historical building facades, window frames, and uniform sky patches.
- **True Negative (Correctly Ignored):** Large sections of the natural cobblestone street and lower foreground remained unflagged.
- **Heatmap Activation (Borderline):** Low-level anomaly response over the erased area remained near baseline, reflecting high texture coherence between the inpainting fill and the surrounding street surface.
- **Forensic Takeaway:** Inpainting placed on repetitive, high-frequency textures (cobblestones) blends cleanly enough to evade patch thresholding, while geometric edges on surrounding buildings trigger the majority of false-positive alarms.

## External Benchmark Results
- **Hive:** [4.2% AI-Generated Image](https://hivedetect.ai/) / 0% Deepfake (gemini3: 7.7%) — **Missed edit** (Global classifier diluted the localized edit across the frame, treating the image as authentic).
- **DeepAI:** [3% AI Likelihood](https://deepai.org/) (High Confidence, Classification: "Real") — **Missed edit** (Whole-frame model failed to detect localized generative replacement).
- **ZeroGPT:** [3% AI Likelihood](https://www.zerogpt.com/ai-image-detector) (Low Confidence, Classification: "Real" / 97% Real) — **Missed edit** (Full-frame detector completely missed the object removal).
- **Illuminarty:** [3.6% AI Probability](https://app.illuminarty.ai/#/) (Version 1.4) — **Missed edit** (Inpainting footprint did not register as synthetic generation).
- **TruthScan:** [3% AI Probability](https://truthscan.com/) (High Confidence, Classification: "Real") — **Missed edit** (High-confidence false negative on localized inpainting).
- **Scanly:** [75% Authenticity Score ("Possibly Modified")](https://scanly.co/) — **Missed edit** (Passed ELA [CV: 0.47], noise uniformity, and software checks; deducted points solely for stripped EXIF metadata and missing timestamps).
# Case A0XX Notes

## Edit Details
- **Description:** Erased 3 Cars and it's shadow that is in the middle of the road
- **Tool:** Google Photos Magic Eraser 
- **Image Fraction Edited:** [8.755]%

## GenEditTrace Metrics
- **Resolution:** 721 x 1280
- **Reference Mask Bounding Box:** [0, 602, 553, 824]
- **Reference Mask Fraction:** 8.755%
- **Pixel AUROC:** 0.3503
- **IoU:** 0.0
- **Precision:** 0.0
- **Recall:** 0.0

## Visual & Overlay Observations
- **True Positive (Boxed):** None. The model failed to detect or place any bounding boxes over the erased walking subjects.
- **False Negative (Unboxed / Missed Edit):** The entire walking subject inpainting zone within coordinates [0, 602, 553, 824] was missed (Recall: 0.0000, IoU: 0.0000). On `heatmap.png`, the erased pavement/sidewalk area exhibits near-zero anomaly signal, confirming that the synthetic fill blended seamlessly with surrounding textures.
- **False Positive (False Alarm):** Proposed bounding boxes triggered exclusively on unaltered high-contrast lighting regions, notably around intense sunlight, lens glare, and sky gradients.
- **True Negative (Correctly Ignored):** Mid-ground urban architecture and unedited sidewalk pavement outside the high-contrast lighting zones remained unflagged.
- **Heatmap Activation (Borderline):** The heatmap produced virtually no activation over the inpainting zone, ranking the synthetic fill as more statistically "normal" than natural lighting features (resulting in an inverted AUROC of 0.3503).
- **Forensic Takeaway:** Complete detection failure driven by smooth low-resolution textures (721 x 1280) and harsh lighting contrast. High-luminance areas (sun/glare) trigger false alarms, while seamless generative fill over pavement slips entirely beneath the detection threshold.

## External Benchmark Results
- **Hive:** [33.4% AI-Generated Image](https://hivedetect.ai/) / 0% Deepfake (Flux: 38.7%) — **Missed edit** (Sub-threshold score; whole-frame classifier diluted localized inpainting across the frame).
- **DeepAI:** [3% AI Likelihood](https://deepai.org/) (High Confidence, Classification: "Real") — **Missed edit** (Full-frame model failed to flag localized object removal).
- **ZeroGPT:** [3% AI Likelihood](https://www.zerogpt.com/ai-image-detector) (Low Confidence, Classification: "Real" / 97% Real) — **Missed edit** (Whole-frame model failed to detect localized generative replacement).
- **Illuminarty:** [1.5% AI Probability](https://app.illuminarty.ai/#/) (Version 1.4) — **Missed edit** (Inpainting footprint did not register as fully synthetic generation).
- **TruthScan:** [3% AI Probability](https://truthscan.com/) (High Confidence, Classification: "Real") — **Missed edit** (High-confidence false negative; explicitly cited "natural material textures" and "genuine photographic imperfections" on the sidewalk).
- **Scanly:** [75% Authenticity Score ("Possibly Modified")](https://scanly.co/authenticity) — **Missed edit** (Passed ELA [CV: 0.41], noise uniformity, and software traces; deducted score solely due to stripped EXIF metadata and missing timestamps).
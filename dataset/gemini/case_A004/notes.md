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
- **True Positive (Boxed):** None. The model placed no candidate bounding boxes over the localized inpainting area on the street/background walkway.
- **False Negative (Unboxed / Missed Edit):** The entire ground-truth edit zone (removed background pedestrian/street elements down the cobblestone alley) was completely missed. On `heatmap.png`, the erased street area shows near-baseline signal response, indicating the inpainting blended into the high-frequency cobblestone surface without triggering the detection threshold.
- **False Positive (False Alarm):** Proposed bounding boxes triggered heavily on unaltered, high-contrast natural features: a massive candidate box spans the sky and roofline gradient (generating the dominant yellow/orange anomaly cluster), while smaller boxes triggered on the left building window frame, the hanging flag edge, the driver's dark coat, and the horse's harness straps.
- **True Negative (Correctly Ignored):** Large sections of the untouched cobblestone foreground, the horse's lower body and legs, and the main facade surfaces remained unflagged.
- **Heatmap Activation (Borderline):** Anomaly activation concentrated almost entirely on high-frequency geometric edges (windows, harness) and flat illumination gradients (sky), leaving the actual inpainting area statistically indistinguishable from genuine camera noise.
- **Forensic Takeaway:** Complete spatial localization failure. Patch-based feature extraction was dominated by natural scene contrast (sky-to-roofline transition, black clothing against horse coat), causing the detector to generate multiple false alarms across authentic elements while entirely overlooking the localized generative fill on the street.

## External Benchmark Results
- **Hive:** [4.2% AI-Generated Image](https://hivedetect.ai/) / 0% Deepfake (gemini3: 7.7%) — **Missed edit** (Global pooling diluted the localized edit across the authentic frame).
- **DeepAI:** [3% AI Likelihood](https://deepai.org/) (High Confidence, Classification: "Real") — **Missed edit** (Whole-frame model failed to detect localized generative replacement).
- **ZeroGPT:** [3% AI Likelihood](https://www.zerogpt.com/ai-image-detector) (Low Confidence, Classification: "Real" / 97% Real) — **Missed edit** (Whole-frame classifier completely overlooked the erased background elements).
- **Illuminarty:** [3.6% AI Probability](https://app.illuminarty.ai/#/) (Version 1.4) — **Missed edit** (Inpainting footprint did not register as synthetic generation).
- **TruthScan:** [3% AI Probability](https://truthscan.com/) (High Confidence, Classification: "Real") — **Missed edit** (High-confidence false negative; explicitly cited "natural material textures" and "genuine photographic imperfections" on the horse coat and cobblestones).
- **Scanly:** [75% Authenticity Score ("Possibly Modified")](https://scanly.co/) — **Missed edit** (Passed ELA [CV: 0.47], noise uniformity, and software traces; deducted score solely due to stripped EXIF metadata and missing timestamps).
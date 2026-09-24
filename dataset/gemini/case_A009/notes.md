# Case A0XX Notes

## Edit Details
- **Description:** Erased words on the rocks, Left Rock "SUHTLE",Middle Rock "SOO", Right Rock 3rd from the top"PUHKA", Last rock from the top "TUNNE"
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** [3.411]%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [1332, 1364, 1932, 2184]
- **Reference Mask Fraction:** 3.411%
- **Pixel AUROC:** 0.9925
- **IoU:** 0.4205
- **Precision:** 0.4210
- **Recall:** 0.9968

## Visual & Overlay Observations
- **True Positive (Boxed):** Region 1, 2, 3 were correctly boxed and identifeied.
- **False Negative (Unboxed / Missed Edit):** None, All 3 that were modfied were correctly identified and boxed
- **False Positive (False Alarm):** edge of rocks were identified as modified which is clearly unaltered but still boxed, left rock and furtherst rock on the right were identified incorrectly, The name card at the bottom of the image has been wrongly identified and boxed as it is unaltered
- **True Negative (Correctly Ignored):** All of the background walls were correctly unboxed, majority of the statue has been correctly ignored as well
- **Heatmap Activation (Borderline):** Strong, localized anomaly response. The heatmap displayed prominent, high-intensity bright cyan/yellow activation clusters concentrated directly over the edited regions.
- **Forensic Takeaway:** GenEditTrace exhibited high sensitivity on localized object modifications across textured surfaces, reliably boxing all three altered zones (Regions 1–3) with vivid heatmap hotspots. However, sharp geometric transitions and contrasting foreground elements (the label card, natural rock contours) triggered several false-alarm proposals across authentic regions.

## External Benchmark Results
- **Hive:** [0.1% AI-Generated Image](https://hivedetect.ai/) / 0% Deepfake — **Missed edit** (Global pooling diluted the inpainting footprint across the authentic rocks, pedestal, and wall).
- **DeepAI:** [4% AI Likelihood](https://deepai.org/) (High Confidence, Classification: "Real") — **Missed edit** (Whole-frame model failed to detect localized object removal).
- **ZeroGPT:** [4% AI Likelihood](https://www.zerogpt.com/ai-image-detector) (Low Confidence, Classification: "Real" / 96% Real) — **Missed edit** (Full-frame detector completely missed localized generative replacement).
- **Illuminarty:** [5.2% AI Probability](https://app.illuminarty.ai/#/) (Version 1.4) — **Missed edit** (Inpainting footprint did not register as synthetic generation).
- **TruthScan:** [4% AI Probability](https://truthscan.com/) (High Confidence, Classification: "Real") — **Missed edit** (High-confidence false negative; explicitly cited "realistic texture of the stones," "organic shadow falloff on the stones and the surface," and "natural photographic qualities").
- **Scanly:** [75% Authenticity Score ("Possibly Modified")](https://scanly.co/) — **Missed edit** (Passed ELA [CV: 0.56], noise consistency, and editing software checks; score reduction was solely due to stripped EXIF metadata and missing timestamps).
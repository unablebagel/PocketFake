# Case A0XX Notes

## Edit Details
- **Description:** Erased 2 individuals Far left, 2 Dark car on the road right beside the two individual on their Right, A Bike on the far right near the stairs. 
- **Tool:** Google Photos Magic Eraser
- **Image Fraction Edited:** [1.791]%

## GenEditTrace Metrics
- **Resolution:** 4000 x 2252
- **Reference Mask Bounding Box:** [1820, 1180, 2396, 1564]
- **Reference Mask Fraction:** 1.791%
- **Pixel AUROC:** 0.8687
- **IoU:** 0.0380
- **Precision:** 0.0475
- **Recall:** 0.1590

## Visual & Overlay Observations
- **True Positive (Boxed):** [List region box numbers that correctly overlapped the edit, e.g., Region X directly overlaps...]
- **False Negative (Unboxed / Missed Edit):** [List any erased objects or parts of edits that received no bounding box, and describe their appearance on heatmap.png]
- **False Positive (False Alarm):** [List region box numbers triggered on unedited areas, and state the surface/cause (sky, wall, smooth gradient, JPEG compression blocks)]
- **True Negative (Correctly Ignored):** [Describe prominent untouched background regions that remained completely unflagged (water, foreground rocks, buildings)]
- **Heatmap Activation (Borderline):** [Note whether missed/unboxed edits showed any activation/color contrast on heatmap.png]
- **Forensic Takeaway:** [1-2 sentences summarizing model strengths on this texture vs. failure modes/blind spots]

## External Benchmark Results
- **Hive:** [37.7% AI-Generated Image](https://hivedetect.ai/) / 0% Deepfake (Gemini 3: 29.5%) — **Missed edit** (Sub-threshold score; global classifier diluted the localized inpainting across the untouched frame, failing to flag or localize the edit).
- **DeepAI:** [3% AI Likelihood](https://deepai.org/) (High Confidence, Classification: "Real") — **Missed edit** (Full-frame model failed to detect localized generative replacement).
- **ZeroGPT:** [3% AI Likelihood](https://www.zerogpt.com/ai-image-detector) (Low Confidence, Classification: "Real" / 97% Real) — **Missed edit** (Whole-frame classifier completely overlooked the erased people on the cobblestone square).
- **Illuminarty:** [6.1% AI Probability](https://app.illuminarty.ai/#/) (Version 1.4) — **Missed edit** (Inpainting footprint did not register as fully synthetic generation).
- **TruthScan:** [3% AI Probability](https://truthscan.com/) (High Confidence, Classification: "Real") — **Missed edit** (High-confidence false negative; explicitly cited "natural material textures" and "genuine photographic imperfections" on the cobblestones).
- **Scanly:** [75% Authenticity Score ("Possibly Modified")](https://scanly.co/authenticity) — **Missed edit** (Passed ELA [CV: 0.28], noise uniformity, and software traces; lower score was triggered solely by missing EXIF/timestamps rather than detecting pixel manipulation).
# Case A0XX Notes

## Edit Details
- **Description:** [Briefly state what was erased/inpainted, where, and how many items/clusters]
- **Tool:** [e.g., Google Photos Magic Eraser / Samsung Object Eraser / Adobe Firefly]
- **Image Fraction Edited:** [X.XXX]%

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
- **Hive:** [Score]% AI-Generated / [Score]% Deepfake — **Missed edit** (Global pooling diluted localized inpainting).
- **DeepAI:** [Score]% AI Likelihood (Confidence: [High/Low], Classification: [REAL/AI]) — **Missed edit** (Whole-frame classifier failed to flag localized inpainting).
- **ZeroGPT:** [Score]% AI Likelihood (Confidence: [High/Low], Classification: [REAL/AI]) — **Missed edit** (Whole-frame model failed to detect localized generative replacement).
- **Illuminarty:** [Score]% AI Probability — **Missed edit** (Inpainting footprint did not register as fully synthetic generation).
- **TruthScan:** [Score]% AI Probability (Confidence: [High/Low], Classification: [REAL/AI]) — **Missed edit** (False negative on localized object removal).
- **Scanly:** [Score]% Authenticity Score ("[Likely Authentic / etc.]") — **Missed edit** (Passed EXIF, noise uniformity, and ELA checks; only flagged [specific finding or minor timestamp warning]).
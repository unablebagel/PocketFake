# Case A002 Notes

## Edit Details
- **Description:** I Erased total of 6 people. 3 people from the left, 2 people in the middle, and 1 person on the rocks on the right
- **Tool:** Google Photos Magic Eraser

## GenEditTrace Metrics
- **Resolution:** 4000 x 2252
- **Reference Mask Fraction:** 1.633%
- **Pixel AUROC:** 0.8799
- **IoU:** 0.0400
- **Precision:** 0.0452
- **Recall:** 0.2569
- **Findings:** Region 6 correctly overlapped the edit region, but several false positive boxes were triggered on smooth/sky background areas.

### Visual & Overlay Observations
- **True Positives (Boxed):** 2 bounding boxes directly overlap the erased target area on the rock.
- **Heatmap Hit (Unboxed / Borderline):** The right-center rock area displays noticeable activation on the heatmap, indicating artifact detection, but failed to cross the threshold for a proposed bounding box.
- **False Positives:** Remaining proposed bounding boxes are concentrated in the sky region due to uniform noise suppression and standard JPEG 8x8 block boundary artifacts.
- **Forensic Takeaway:** The patch detector successfully captures the generative inpainting footprint on the rock texture, but high false-alarm rates in smooth sky areas indicate a need for adaptive thresholding or a sky-mask filter.

## External Benchmark Results
- **Hive:** 0%/Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict]
- **ZeroGPT:** [Score/Verdict]
- **Illuminarty:** [Score/Verdict]
- **TruthScan:** [Score/Verdict]
- **Scanly:** [Score/Verdict]
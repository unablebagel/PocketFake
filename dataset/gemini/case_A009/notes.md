# Case A009 Notes

## Edit Details
- **Description:** Large localized object erasure via Magic Eraser.
- **Tool:** Google Photos Magic Eraser.
- **Image Fraction Edited:** 3.411%

## GenEditTrace Metrics
- **Resolution:** 2252 x 4000
- **Reference Mask Bounding Box:** [1332, 1364, 1932, 2184]
- **Pixel AUROC:** 0.9925
- **IoU:** 0.4205
- **Precision:** 0.4210
- **Recall:** 0.9968

## Forensic Observations
- **True Positive:** Region 1 `[1296, 1224, 1980, 2232]` yielded an exceptional score of 0.925 and directly enveloped the target reference mask (`[1332, 1364, 1932, 2184]`), capturing nearly all edited pixels (Recall: 0.9968).
- **Secondary Detections:** Regions 2 & 3 also flagged high confidence (>0.90) along the perimeter of the primary edit zone.
- **Diagnostic Takeaway:** Strongest detection result across the set: high IoU (0.4205), high Precision (0.4210), and Pixel AUROC of 0.9925 due to clear inpainting boundary artifacts and noise suppression.

## External Benchmark Results
- **Hive:** 0% / Not AI-generated (Missed edit)
- **DeepAI:** [Score/Verdict]
- **ZeroGPT:** [Score/Verdict]
- **Illuminarty:** [Score/Verdict]
- **TruthScan:** [Score/Verdict]
- **Scanly:** [Score/Verdict]
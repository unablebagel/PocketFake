# Apple Case A002 Notes

- Edit: removed the small carrot fragment near the lower-right side of the animal.
- Analysis: `python -m genedittrace analyze dataset\apple\case_A002\edited.jpg --output output\visual_final\apple\case_A002\analysis --profile visual`
- Reference: automatically derived paired-difference mask at `[722, 942, 846, 1028]`, covering 0.65% of the image.
- Legacy result: AUROC 0.3050, IoU 0, precision 0, recall 0.
- Visual-first result: AUROC 0.5837, IoU 0.0106, precision 0.0108, recall 0.3244.
- Review: the edit is smaller than many legitimate fur, rock, and gravel transitions. The visual heatmap overlaps part of the edit but produces many stronger natural candidates.
- Forensic takeaway: localized lighting analysis improves recall, but the result is not precise enough for an automatic verdict on a sub-1% edit.

# Apple Case A001 Notes

- Edit: removed the left foreground cow and reconstructed grass.
- Analysis: `python -m genedittrace analyze dataset\apple\case_A001\edited.jpg --output output\visual_final\apple\case_A001\analysis --profile visual`
- Reference: automatically derived paired-difference mask at `[278, 340, 474, 538]`, covering 2.00% of the image.
- Legacy result: AUROC 0.4949, IoU 0, precision 0, recall 0.
- Visual-first result: AUROC 0.6831, IoU 0.0393, precision 0.0420, recall 0.3837.
- Review: the lighting-seam signal raises the edited grass above background more consistently, but cow edges, shadows, the shed roof, and distant terrain remain strong false positives.
- Forensic takeaway: visual boundary analysis recovers part of the edit, but this scene still requires examiner review and should not be treated as automatically localized.

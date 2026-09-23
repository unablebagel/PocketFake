# Apple Case A003 Notes

- Edit: removed the standing person on the right side of the central walkway and reconstructed the path and border.
- Analysis: `python -m genedittrace analyze dataset\apple\case_A003\edited.jpg --output output\visual_final\apple\case_A003\analysis --profile visual`
- Reference: automatically derived paired-difference mask at `[488, 866, 570, 1062]`, covering 0.98% of the image.
- Legacy result: AUROC 0.4201, IoU 0, precision 0, recall 0.
- Visual-first result: AUROC 0.5813, IoU 0.0072, precision 0.0076, recall 0.1162.
- Review: architecture, windows, rooflines, people, and path edges dominate the lighting-seam heatmap. Shadow and reflection diagnostics are also highly scene-dependent.
- Forensic takeaway: the visual profile ranks the edit better than the legacy profile, but structured architecture creates severe false positives and the selected regions only partially overlap the true edit.

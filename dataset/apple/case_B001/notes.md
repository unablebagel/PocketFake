# Apple Case B001 Notes

- Edit: removed the transparent container above the main plate and reconstructed the plate, tabletop, and background food.
- Analysis: `python -m genedittrace analyze dataset\apple\case_B001\edited.JPG --output output\visual_final\apple\case_B001\analysis --profile visual`
- Reference: automatically derived paired-difference mask at `[810, 0, 1799, 689]`, covering 4.43% of the image.
- Legacy result: AUROC 0.7236, IoU 0.0330, precision 0.4310, recall 0.0346.
- Visual-first result: AUROC 0.8044, IoU 0.1692, precision 0.2063, recall 0.4848.
- Review: pattern-continuity, lighting-seam, and softness cues agree across much of the reconstructed plate and tabletop. The lower review threshold increases recall while also increasing false positives.
- Forensic takeaway: this is the strongest visual-analysis case. It demonstrates that multi-cue boundary analysis can localize a substantial Apple Clean Up region without using metadata, although it remains a candidate map rather than proof.
- Provenance: `python -m genedittrace provenance dataset\apple\case_B001\edited.JPG` returns `declared_apple_clean_up` from XMP/IPTC Credit `Apple Photos Generative Edit: Clean Up` and DigitalSourceType `compositeWithTrainedAlgorithmicMedia`. It also reports stale EXIF dimensions (`transposed`) from the Photos render. The original returns `no_provenance_markers`. These markers are absent from A001–A003 because those copies were re-encoded at 1280 px.

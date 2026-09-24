# DF-Team-K9ines

![Police K9 dog](hero.jpeg)

Photos are organized under `dataset/<source>/<case>/`, with source folders `apple`, `gemini`, `local`, and `samsung`.

Samsung cases are in `dataset/samsung/` (`case_A001` through `case_A009`):

- `case_A003`: unedited control (`original.jpg` only).

`dataset/gemini/case_A001` contains the Gemini magic eraser edit (`edited.jpg`) and its `original.jpg`.

Paired cases contain `original.jpg` and `edited.jpg`.

Remove any bottom watermark before analysis.

## Instructions

Run in PowerShell from the repository root:

```powershell
python -m pip install -r requirements.txt

python -m genedittrace analyze dataset\samsung\case_A001\edited.jpg `
  --output output\samsung\case_A001\analysis

python -m genedittrace compare `
  dataset\samsung\case_A001\edited.jpg `
  dataset\samsung\case_A001\original.jpg `
  --report output\samsung\case_A001\analysis\report.json `
  --output output\samsung\case_A001\comparison
```

Replace the source, case, and filename as needed. For `case_A003`, analyze `original.jpg` and skip comparison.

## Things to do

- [ ] @1wannad13: populate `dataset/local/` with original/edited image pairs.
- [ ] @cwj-axels: add more original/edited image pairs to `dataset/gemini/`.
- [ ] @reirae: populate `dataset/apple/` with original/edited image pairs.

Use sequential case folders within each source (e.g. `case_A001`, `case_A002`) with `original.jpg` and `edited.jpg`. Run the analysis and comparison commands above for each pair.

All members should record any inaccuracies, testing difficulties, or tool weaknesses in a `notes.md` file inside the relevant case folder. Include the edit made, command/settings used, expected vs. actual results, and relevant output paths or screenshots (e.g. missed edits, false positives, or missing overlay markings).

- [ ] Investigate missed detection in `dataset/samsung/case_A004`: only a word was edited, making the modification difficult to spot, and the overlay shows no markings.
- [ ] Evaluate detection of small text edits using Samsung `case_A004`, checking patch size, stride, and detection thresholds against the original image while monitoring false positives on unedited controls.

### Compare with existing tools

All members should test their edited images with each tool below and compare the results with GenEditTrace:

- [Hive](https://hivemoderation.com/ai-generated-content-detection)
- [DeepAI](https://deepai.org/ai-image-detector)
- [ZeroGPT](https://www.zerogpt.com/ai-image-detector)
- [Illuminarty](https://app.illuminarty.ai/)
- [TruthScan](https://truthscan.com/ai-image-detector)
- [Scanly](https://scanly.co/authenticity)

Record the tool, test date, verdict/score, and any inaccuracies or testing difficulties in each case's `notes.md`, with screenshots where useful. If a tool cannot be tested, note the reason.

## Cross-editor refinement

The default `balanced` profile checks PNG files for locally broken JPEG DCT
coefficient consistency, including JPEG history retained after conversion to PNG.
It preserves the previous JPEG scoring branch. Use `--profile legacy` to reproduce
the old detector or `--profile contextual` for experimental content-matched noise
analysis. Scores remain anomaly strengths, not probabilities of AI editing.

```powershell
python -m genedittrace analyze dataset/local/case_A001/edited.png --output output/krea
python scripts/dataset_audit.py dataset --profile legacy --output output/refinement/baseline
python scripts/dataset_audit.py dataset --profile balanced --output output/refinement/balanced
python scripts/evaluate_dataset.py dataset
python -m unittest discover -s tests -v
```

See [REFINEMENT.md](REFINEMENT.md) for findings and limitations. The supplied Krea
example improves substantially, but the three Apple edits remain unreliable.
Comparison masks are automatically derived from original/edited pairs and need
manual review. They are not exact ground-truth masks or a held-out benchmark.

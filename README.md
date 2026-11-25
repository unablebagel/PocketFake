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

python -m pocketfake analyze dataset\samsung\case_A001\edited.jpg `
  --output output\samsung\case_A001\analysis `
  --profile visual

python -m pocketfake compare `
  dataset\samsung\case_A001\edited.jpg `
  dataset\samsung\case_A001\original.jpg `
  --report output\samsung\case_A001\analysis\report.json `
  --output output\samsung\case_A001\comparison
```

For the learned detector, which is trained on real Apple Clean Up pairs, install the optional `learned` extra and add `--learned`:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .[learned]
python -m pocketfake analyze dataset\apple\case_A003\edited.jpg --output output\apple\case_A003\analysis --learned
```

This writes `learned_overlay.png`, the primary pixel evidence, and `fused_overlay.png`, which combines it with the visual profile. Retrain with `python scripts\train_patch_head.py` after adding Apple pairs or photos in `dataset\apple\untouched`.

Metadata is a fallback only. `provenance` reads Apple Clean Up credits, IPTC digital source types, and C2PA manifests from any container, including HEIC, but these can be stripped or forged:

```powershell
python -m pocketfake provenance dataset\apple\case_B001\edited.JPG
```

`analyze` also records this under `provenance` in `report.json`, after the pixel evidence. See [docs/apple-clean-up-detection.md](docs/apple-clean-up-detection.md) for results and the evidence ladder.

Replace the source, case, and filename as needed. For `case_A003`, analyze `original.jpg` and skip comparison.

The default `visual` profile prioritizes pixel-level fill-boundary evidence. It produces separate heatmaps for duplicated texture, pattern continuity, lighting seams, localized softness, shadow residuals, and reflection residuals. These are examiner leads rather than proof of editing. Use `--profile statistical` to preserve the legacy noise, texture, frequency, and JPEG fusion as the primary heatmap.

## Dashboard

A local web page that runs the learned detector on one photo: pick a JPEG or PNG, click **Analyze**, and see the heatmaps, image score, candidate regions and metadata verdict. It calls the same `analyze_image` function as the command line. Install the `app` extra beside `learned`, then start it:

```powershell
.venv\Scripts\python -m pip install -e .[learned,app]
.venv\Scripts\python -m streamlit run pocketfake\app.py
```

Each analysis saves the upload's exact bytes and writes its outputs to a new temporary folder. Run it locally only: case photos are evidence, so do not deploy the app to a public server.

See the [user guide](docs/user-guide.md) for setup, how to read the results, the command line and troubleshooting.

## Things to do

- [ ] @1wannad13: populate `dataset/local/` with original/edited image pairs.
- [ ] @cwj-axels: add more original/edited image pairs to `dataset/gemini/`.
- [ ] @reirae: populate `dataset/apple/` with original/edited image pairs.

Use sequential case folders within each source (e.g. `case_A001`, `case_A002`) with `original.jpg` and `edited.jpg`. Run the analysis and comparison commands above for each pair.

All members should record any inaccuracies, testing difficulties, or tool weaknesses in a `notes.md` file inside the relevant case folder. Include the edit made, command/settings used, expected vs. actual results, and relevant output paths or screenshots (e.g. missed edits, false positives, or missing overlay markings).

- [ ] Investigate missed detection in `dataset/samsung/case_A004`: only a word was edited, making the modification difficult to spot, and the overlay shows no markings.
- [ ] Evaluate detection of small text edits using Samsung `case_A004`, checking patch size, stride, and detection thresholds against the original image while monitoring false positives on unedited controls.

### Compare with existing tools

All members should test their edited images with each tool below and compare the results with PocketFake:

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
It preserves the previous JPEG scoring branch. Use `--residual-profile legacy` to reproduce
the old detector or `--residual-profile contextual` for experimental content-matched noise
analysis. Scores remain anomaly strengths, not probabilities of AI editing.

```powershell
python -m pocketfake analyze dataset/local/case_A001/edited.png --output output/krea
python scripts/dataset_audit.py dataset --residual-profile legacy --output output/refinement/baseline
python scripts/dataset_audit.py dataset --residual-profile balanced --output output/refinement/balanced
python scripts/evaluate_dataset.py dataset
python -m unittest discover -s tests -v
```

See [REFINEMENT.md](REFINEMENT.md) for findings and limitations. The supplied Krea
example improves substantially, but the three Apple edits remain unreliable.
Comparison masks are automatically derived from original/edited pairs and need
manual review. They are not exact ground-truth masks or a held-out benchmark.

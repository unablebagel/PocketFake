# PocketFake user guide

PocketFake looks for local generative edits in photos, such as an object removed with Apple Photos Clean Up or Samsung Galaxy AI. It shows where in the photo an edit is likely to be, and reads any edit declaration stored in the file's metadata.

**Everything PocketFake reports is a lead for an examiner, not proof that a photo was edited.** A hot spot means "look here". It does not mean "this was edited", and finding nothing does not mean the photo is unedited.

There are two ways to use it:

- **The dashboard:** a local web page. Pick a photo, click Analyze and read the results. Start here.
- **The command line:** the same analysis, plus the `provenance` and `compare` commands. Use it for scripting, for comparing a pair, or when you need every output file.

Both call the same `analyze_image` function, so they give the same numbers for the same photo.

## 1. Setup

You need Windows, Python 3.10 or newer, about 4 GB of free disk space and internet access for the first run. Run every command in PowerShell or Command Prompt from the repository folder (`DF-Team-K9ines`).

1. Get the code, or update it if you already have it:

   ```powershell
   git clone https://github.com/unablebagel/DF-Team-K9ines.git
   cd DF-Team-K9ines
   ```

   If you already have the repository, run `git checkout main` and then `git pull` instead.

2. Create a virtual environment and install PocketFake with the learned detector and the dashboard:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python -m pip install -e .[learned,app]
   ```

   The `py` launcher works too: use `py -3.11 -m venv .venv` if `python` is not found.

3. Check the install. This should print `ok`:

   ```powershell
   .venv\Scripts\python -c "import torch, streamlit, pocketfake; print('ok')"
   ```

4. Run one analysis on the command line. The first run downloads the DINOv2 model (about 330 MB, saved under `%USERPROFILE%\.cache\torch`). On a desktop GPU, later runs take about 1 minute for a 12 MP photo and about 1.5–2 minutes for a 24 MP photo:

   ```powershell
   .venv\Scripts\python -m pocketfake analyze dataset\apple\case_B001\edited.JPG --output output\check --learned
   ```

   It should report `Image score: 0.991` and `Provenance verdict: declared_apple_clean_up`.

Typing `.venv\Scripts\python` always uses the project's environment, so you don't need to activate it first. Don't mix it with a conda environment.

## 2. Using the dashboard

Start it:

```powershell
.venv\Scripts\python -m streamlit run pocketfake\app.py
```

A browser tab opens at <http://localhost:8501>. If it doesn't, open that address yourself. The first time, Streamlit may ask for an email in the terminal; press Enter to skip it.

1. Under **Photo**, click **Browse files** and choose one JPEG or PNG. Upper-case extensions such as `.JPG` work.
2. Click **Analyze**. A spinner shows while the analysis runs: on a desktop GPU, about 1 minute for a 12 MP photo and about 1.5–2 minutes for a 24 MP photo. The model stays loaded, so later photos skip its few seconds of loading.
3. Read the results (see section 3).
4. To look closely at the photo or a heatmap, click **Zoom photo** or **Zoom ... heatmap** under it. A larger viewer opens: scroll to zoom in and out (up to 800%), drag to move around, and double-click or press **Fit** to see the whole image again. Close it with ✕ or `Esc`.
5. To analyze another photo, remove the current file with ✕, choose the next one and click **Analyze** again. Results from the previous photo are cleared when you change the photo.

To stop the dashboard, press `Ctrl+C` in the terminal it was started from.

What the dashboard does with your photo:

- It saves the photo's exact bytes, under its original name, to a new temporary folder (`%TEMP%\pocketfake_...`) for each analysis, and writes the heatmaps and `report.json` beside it. It never re-saves the photo, because re-encoding would destroy the JPEG traces and metadata the analysis reads.
- Each run needs about 100–200 MB of free space while it works. When the analysis finishes (or fails), the dashboard keeps the photo, the three heatmaps and `report.json` in memory and deletes the folder, so nothing is left in Temp. Use **Download report.json** if you need to keep the report.
- It runs only on your computer. **Do not click Streamlit's "Deploy" button.** Case photos are evidence and must not go to a public server.

## 3. Reading the results

Above the results, the **Heatmap** buttons (Learned, Fused, Handcrafted) choose which heatmap is shown, with a one-line explanation of the selected one underneath. Below that, the photo, the selected heatmap and a summary card sit side by side, so you can take in the result at a glance. The two tables are side by side under that row.

| Part | What it means |
|---|---|
| **Warning line** | A reminder that results are leads for an examiner, not proof. |
| **Uploaded photo** | Your photo as uploaded. **Zoom photo** opens it in the zoom viewer. |
| **Learned** heatmap | `learned_overlay.png`, the main heatmap from the learned detector. Red is more suspicious. Boxes are numbered by rank, most suspicious first: box 1 is yellow with a thicker line, the rest are white. They are labelled `L1`, `L2`... for calibrated regions, or `C1`, `C2`... for ranked candidates. When a photo has calibrated regions, a **Boxes** switch above the photos chooses which set is drawn (L or C); with none, the C boxes are shown. |
| **Fused** heatmap | `fused_overlay.png`, the learned map averaged with the handcrafted visual map. Sometimes better on very small edits. |
| **Handcrafted** heatmap | `overlay.png`, the older handcrafted signals (seams, softness, texture). Weaker evidence: use it as extra leads only. |
| **Metadata verdict** | In the summary card, under the image score: what the file's metadata declares about editing (see section 4). |
| **Image score** | At the top of the summary card. 0 to 1. How strongly the most suspicious small area of the photo looks like a generative fill. See below. |
| **Where to look, in order** | Below the heatmap: a close-up of every box in the chosen set (L or C) on the plain photo, in rank order, each with its position in words (for example "bottom centre") and its size as a share of the photo. Start with box 1. |
| **Calibrated regions** | Areas whose probability passed the detector's calibrated threshold (shown under the heading), ranked by peak score. Each row gives the rank, the box label, where it is, its size, the peak score and its pixel coordinates. Often empty. |
| **Ranked candidates** | The top 2% of this photo's patches, grouped into areas and ranked, with the same position, size and pixel columns. **These appear on every photo, edited or not.** They tell you where to look, not whether the photo was edited. |
| **Download report.json** | At the bottom of the summary card. The full report, with the same data as the command line's `report.json`. |

A bounding box is `[left, top, right, bottom]` in pixels, measured from the top-left corner of the photo.

### Interpreting the image score

- The score is the mean of the top 0.25% of smoothed patch probabilities, so one compact edit is enough to raise it.
- On native (not re-shared) photos, the project's held-out testing found that a score of at least **0.90** caught 17 of 28 edits and flagged 2 of 41 untouched iPhone photos. Treat 0.90 and above as a strong lead, not a verdict.
- The score does not work for very small edits (under about 2% of the frame). Rely on the heatmap and candidates there.

Example results from the dataset:

| Photo | Image score | Calibrated regions | Verdict |
|---|---|---|---|
| `apple\case_B001\edited.JPG` (Clean Up edit) | 0.991 | 7 | `declared_apple_clean_up` |
| `samsung\case_A001\edited.jpg` (Galaxy AI edit) | 0.920 | 8 | `declared_generative_edit` |
| `samsung\case_A001\original.jpg` (its unedited original) | 0.371 | 0 | `no_provenance_markers` |
| `apple\untouched\IMG_0092.JPG` (unedited iPhone photo) | 0.230 | 0 | `no_provenance_markers` |

### Known weak spots

From `docs/apple-clean-up-detection.md` and the `limitations` field in `report.json`:

- About 1 in 4 untouched native iPhone photos still raises a calibrated region, so a region alone is not enough.
- Localisation is weaker on iPhone-source photos, and on edits inside busy foliage, fine repeated structure (tiles, escalators, lanterns), asphalt or plain sky.
- Tiny edits, such as changing one word of text (`samsung\case_A004`), may show no marking at all.
- It has not been validated on photos that were re-shared or re-compressed (messaging apps, social media, screenshots).

## 4. Metadata verdicts

PocketFake reads XMP, IPTC and C2PA declarations in the file. These are self-reported. Re-encoding, screenshots and most messaging and social platforms remove them, and anyone can edit or forge them. Use them only to back up the pixel evidence.

| Verdict | Shown on the dashboard as | Meaning |
|---|---|---|
| `declared_apple_clean_up` | The file declares an Apple Clean Up edit | The Credit field says "Apple Photos ... Clean Up". |
| `declared_generative_edit` | The file declares a generative AI edit | The file declares algorithmic media in its digital source type, or carries a C2PA manifest (for example Samsung Galaxy AI). |
| `undeclared_post_capture_render` | The file was rendered after capture, with no edit declaration | The camera EXIF survives, but the file was re-rendered by an editor (an edit, crop or rotation). Any declaration may have been stripped, so examine the pixels. |
| `no_provenance_markers` | No edit declaration found (this does not mean the photo is unedited) | Nothing declared. **This is not evidence that the photo is unedited.** |

The findings under the verdict list the exact fields found, for example `Credit declares Apple Photos Clean Up: 'Apple Photos Generative Edit: Clean Up'`.

## 5. Command line reference

Run these from the repository folder. Each one writes to the folder given with `--output`.

**Analyze one photo** (the dashboard runs this with `--learned`):

```powershell
.venv\Scripts\python -m pocketfake analyze dataset\samsung\case_A001\edited.jpg --output output\samsung\case_A001\analysis --learned
```

This prints the same results as the dashboard, plus the handcrafted regions with their evidence. It writes `learned_overlay.png`, `fused_overlay.png`, `overlay.png`, the individual signal heatmaps and `report.json`. Useful options:

- `--profile statistical` uses the older noise, texture, frequency and JPEG fusion as the handcrafted heatmap. The default is `visual`.
- `--patch-size` and `--stride` change the handcrafted patch grid. By default they scale with the image.
- Leave out `--learned` to run only the handcrafted analysis, which doesn't need PyTorch.

**Read only the metadata** (works on any container, including HEIC):

```powershell
.venv\Scripts\python -m pocketfake provenance dataset\apple\case_B001\edited.JPG
```

**Compare an edited photo with its original.** This is the strongest evidence when the original is available:

```powershell
.venv\Scripts\python -m pocketfake compare dataset\samsung\case_A001\edited.jpg dataset\samsung\case_A001\original.jpg --report output\samsung\case_A001\analysis\report.json --output output\samsung\case_A001\comparison
```

This aligns the pair and derives a reference mask of what changed (`paired_reference_mask.png`, `paired_mask_overlay.png`). With `--report`, it also scores an earlier analysis against that mask (pixel AUROC, IoU, precision, recall). The mask is derived from the pixel difference, not exported by the editor.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'streamlit'` (or `torch`) | The install didn't finish. Run `.venv\Scripts\python -m pip install -e .[learned,app]` again. |
| `getaddrinfo failed` or connection errors during install | No internet or a blocked network. Fix the connection (VPN, school Wi-Fi) and rerun the install. |
| `No module named pocketfake`, or `python -m pocketfake` fails after updating | The package was renamed from `genedittrace`. Reinstall with `.venv\Scripts\python -m pip install -e .[learned,app]`. |
| `xFormers is not available` warnings | Harmless. xFormers is an optional GPU speed-up, and PocketFake runs on CPU. |
| `ArrayMemoryError: Unable to allocate ...` | Not enough free RAM for this photo (for example `apple\untouched\IMG_0030.JPG`). Close other programs and try again. If it still fails, report it to the project owner: don't change the detector code. |
| `No space left on device` | The drive is full. Free some space: each analysis needs 100–200 MB while it runs. Folders left by older versions of the dashboard can be cleared with `Remove-Item "$env:TEMP\pocketfake_*" -Recurse -Force`. |
| Dashboard shows "Analysis failed: ..." | The message gives the reason. The same photo on the command line usually prints more detail. |
| The page doesn't open | Open <http://localhost:8501> yourself. If that port is busy, Streamlit prints a different address in the terminal. |

## 7. Handling evidence

- Analyze the original file. Don't open and re-save it in an image editor or with Pillow first, and don't use a screenshot or a copy sent through a messaging app.
- Run the dashboard locally only, and never deploy it.
- Don't commit `output\`, case results or `.venv` to git.
- Record what you tested in the case's `notes.md`: the edit made, the command or settings, expected and actual results, and output paths or screenshots.

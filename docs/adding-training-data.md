# Adding training data

This guide is for future development. It explains how to add photos to the dataset and retrain the learned detector (the "Learned" heatmap). For the full results so far, see [apple-clean-up-detection.md](apple-clean-up-detection.md).

## How training works

The learned detector is a small classifier on top of a frozen DINOv2 model. `scripts/train_patch_head.py` teaches it from two kinds of photo in `dataset\apple\`:

| Folder | What goes in it | What it teaches |
|---|---|---|
| `case_*\` | An unedited photo (`original.JPG`) and the same photo after Clean Up (`edited.JPG`) | The script lines the pair up and finds the changed area itself. Patches inside it are "edited", the rest are "not edited". |
| `untouched\` | Single photos that were never edited | Extra "not edited" examples, so the detector learns what normal photos look like. |

The `original.*` photos in `dataset\samsung\`, `dataset\gemini\` and `dataset\local\` are not trained on. They are only used to set the detector's threshold.

`dataset\apple\test\` is a separate test set. Training never reads it.

## 1. Take the photos

1. Take a photo on the iPhone. Before editing, duplicate it in Photos so you keep an unedited copy.
2. Use Clean Up on the duplicate to remove something.
3. Transfer both files to the computer as originals, with AirDrop or a USB cable. Don't send them through WhatsApp, Telegram, email or social media, and don't screenshot them. Those re-compress the photo and strip its metadata, and the detector is trained on original-quality files only.

Training reads only JPEG and PNG. If the phone saves HEIC, either set **Settings > Camera > Formats > Most Compatible** before taking the photos, or keep the HEIC files beside the JPEGs (they are ignored).

What helps the detector most (from the results so far):

- **Edits on difficult backgrounds**: foliage, asphalt, grating, tiles, repeated objects and plain sky, as well as objects removed from simple backgrounds.
- **Variety**: other iPhone models and other photographers. Many pairs of the same kind shift the detector towards that kind.
- **Untouched photos** from the same phones, so false alarms can be measured.

## 2. Add them to the dataset

Make a new case folder for each pair under `dataset\apple\`. Use a new letter for each batch (the next free one is `G`), numbered from `001`:

```
dataset\apple\case_G001\original.JPG
dataset\apple\case_G001\edited.JPG
dataset\apple\case_G001\notes.md
```

- The two files must be named `original` and `edited`, with any of `.jpg`, `.jpeg` or `.png` in any case.
- Don't crop, rotate or re-save either file. The pair must line up exactly, apart from the edit.
- In `notes.md`, record the phone model, the date, and what was removed and where.

Put untouched photos straight into `dataset\apple\untouched\`, keeping the phone's filename (for example `IMG_1234.JPG`).

To check that a pair lines up, run:

```powershell
.venv\Scripts\python -m pocketfake compare dataset\apple\case_G001\edited.JPG dataset\apple\case_G001\original.JPG --output output\check\case_G001
```

Open `output\check\case_G001\paired_mask_overlay.png`. The marked area should cover the edit and little else. If the whole photo is marked, or the command fails, the pair doesn't match.

### Adding to the test set instead

Test pairs measure the detector on photos it has never seen. `dataset\apple\test\` has already been used to compare two detectors, so it shouldn't decide the next one. Put new test pairs in a new folder, for example `dataset\apple\test2\case_*\`, laid out the same way.

Keep photos taken on the same day on the same side, either all in training or all in test. Don't train on test pairs, and don't keep trying different models on them, or the test result stops meaning anything.

## 3. Retrain

Save the new detector to `output\` first, so the shipped one isn't overwritten until you've compared them:

```powershell
.venv\Scripts\python scripts\train_patch_head.py --backbone dinov2_vitb14 --exclude case_A001 case_A002 case_A003 case_C002 case_C004 'case_E*' --save output\retrain\head.npz --loo-heads output\retrain\loo_heads
```

- `--exclude` leaves out the same cases as the shipped detector: re-shared pairs (A001–A003, C002, C004) and the E pairs, which are kept as an extra check. Add patterns to leave out more.
- The script scores every case with a detector that never saw it, then trains the final detector on everything. This takes a long time, especially on CPU.
- Patch features are cached in `output\context_rows\` by case name. If you replace the photos in an existing case folder, delete that case's `.npz` files there first, or the old photos are used.

When it finishes, it prints a summary and writes `output\retrain\head.eval.json`.

## 4. Compare, then ship

Compare the `held_out` numbers in `output\retrain\head.eval.json` with the shipped `pocketfake\learned\weights\head.eval.json`:

- `mean_patch_auroc` and `median_patch_auroc`: how well it finds the edit. Higher is better.
- `untouched_iphone_false_alarms`: untouched photos where it reported a region. Lower is better.

More data can improve one and worsen the other. Ship only if the trade is worth it. If you have a new test set, score it once at the end, after every other choice is made:

```powershell
.venv\Scripts\python scripts\score_test_set.py --test dataset\apple\test2 --head output\retrain\head.npz --output output\test2_retrain
```

Score the shipped detector on it too (leave out `--head`, and use another `--output`) so you have both numbers.

To ship the new detector, copy both files over the shipped ones:

```powershell
Copy-Item output\retrain\head.npz, output\retrain\head.eval.json pocketfake\learned\weights\
```

Then update "Current shipped head" in [apple-clean-up-detection.md](apple-clean-up-detection.md) with the new cases, the command and the before/after numbers.

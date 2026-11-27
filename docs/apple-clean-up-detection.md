# Detecting Apple Photos Clean Up

Status as of 2026-11-27 (40 native Clean Up training pairs, 26 of them from iPhone photos; 44 untouched iPhone photos; no re-shared copies; a separate 10-pair test set that is never trained on). **Shipped head: DINOv2 ViT-B/14 with context features, trained on corrected multi-region masks and native files only (summary item 17).** Its figures are in "Current shipped head"; summary items 2–9 and the older result sections were measured before the mask correction, mostly with the previous ViT-S/14 head, and are kept as history. Summary items 13–16 were added on 2026-11-10: 21 further iPhone pairs (`case_E001`–`E021`) exist but are not in the shipped head. Pixel evidence is primary. Metadata is a fallback that only corroborates, because it can be stripped or forged.

Scope: original-quality files. WhatsApp copies and re-compressed files are out of scope for now. The training script can still include them with `--reshares`.

The goal is localisation: highlight the areas an examiner should inspect in a suspect photo. It is not a binary "edited or not" classifier. The main measures are therefore whether the highlights land on the edit (patch AUROC, top-candidate hits) and how much false highlighting appears elsewhere in the same image. Whole-image scores and false alarms on untouched photos are secondary.

## Summary

1. **Handcrafted pixel statistics do not generalise.** Six classic blind signals were tested: noise, fine detail, band-limit, chroma, resampling periodicity, and same-table JPEG recompression. Each one flips direction on at least one Apple pair.
2. **A learned patch detector trained on real Clean Up pairs localises edits in unseen cases.** The detector uses frozen DINOv2 ViT-S/14 patch features, plus each patch's difference from the patches around it and from the image as a whole ("context"), with a logistic head. In leave-one-case-out testing, every case is scored by a head that never saw it:
   - **native files:** mean patch AUROC **0.91** (median 0.98, 28 cases). By source: **0.99** for the 14 Samsung/Pixel-source pairs and **0.82** for the 14 iPhone-source pairs;
   - **pairs that were already re-shared before reaching the dataset** (A001–A003, C002, C004): mean 0.84.

   The handcrafted visual profile scored 0.64 on the 19-pair set.
3. **More real pairs was what made the difference early on.** With 4 pairs, the held-out mean was 0.76. LaMa proxy training reached 0.90 on held-out proxies but only 0.33–0.68 on real Apple fills, and adding the proxies to the real pairs made results worse.
4. **Context features were the next gain: compare each patch with its own photo.** Foliage, asphalt and fine structure look like fill everywhere in an iPhone photo. Adding each patch's difference from its surrounding ring (radius 16 patches, inner 3 excluded) and from the image mean lets the head ask whether a patch is unlike the rest of its photo.
   - **iPhone-source:** 0.79 → 0.82 mean patch AUROC; the hottest spot lands on the edit in 8 of 14 cases instead of 5. Clear gains on B001, C003, C005, C009, D003 and D005.
   - **Samsung/Pixel-source:** 0.98 → 0.99.
   - **Untouched native iPhone photos with a false calibrated region:** 23 of 41 → 10 of 41. This run also dropped the simulated re-share training rows, so part of this change may come from that.
   - **Rejected:** a separate head trained only on iPhone-source pairs was worse (0.76 without context). The Samsung-source pairs help rather than teach a harmful shortcut.
   - **Still failing:** C008 (foliage filling the frame), D001 (escalator), D002 (tiles), all near chance, and C006 (asphalt), where the fill's edge shows but ranks below false spots.

   Adding iPhone pairs did not by itself improve the iPhone-source mean: the original 6 cases stayed at 0.87, and the new cases were harder.
5. **Whole-image decision: usable on native files at a strict threshold.** A held-out image score of at least 0.90 catches 17 of 28 edits and flags 2 of 41 untouched native iPhone photos (5%).
6. **Calibrated regions on untouched native iPhone photos: improved but not solved.** At the independent threshold, calibrated on non-Apple originals only, 10 of 41 untouched native iPhone photos raise a region (was 23 of 41 without context). The shipped threshold is 0.80, calibrated on the untouched iPhone maps as well. Treat regions and the image score as leads, not verdicts.
7. **Metadata fallback.** When Apple's declaration survives, it names the product: `Credit = "Apple Photos Generative Edit: Clean Up"` plus DigitalSourceType. Use it only as corroboration.
8. **Independent iPhone test set: the held-out estimate holds up.** Scored once with the shipped head on 10 new iPhone 18 Pro pairs with small edits (0.17–2.1% of the frame): the top candidate lands on the edit in 6 of 10 (held-out estimate: 8 of 14), mean patch AUROC 0.945. Misses: a fill inside repeated lanterns (A003) and a fill against plain sky (A010). The whole-image score does not work at this edit size. See "Independent iPhone test set".
9. **TruFor benchmark: the learned head wins on new iPhone photos.** On the independent test set, TruFor (CVPR 2023, run frozen at native resolution) scores mean patch AUROC 0.70 against the learned head's 0.945, and its top candidate lands on the edit in 3 of 10 (ours: 6); its hottest spot is on the edit in none. On the training cases it scored a higher iPhone-source AUROC (0.90 vs 0.82) and localised our texture failures (D001 0.97, D002 0.83, C006 0.90, C008 0.77), but its hottest spot landed on the edit in only 3 of 14 (ours: 8), and it raises a region on all 41 untouched native iPhone photos at its own 0.5 level. It is a benchmark only and is not part of the tool. See "TruFor benchmark".
10. **Mask correction: every edited region now counts.** `derive_reference_mask` used to keep only the largest changed region, so in 16 of 43 pairs (8 of the 10 test pairs) further Clean Up edits were dropped: scored as false highlights in evaluation and possibly sampled as untouched patches in training. It now keeps the largest region plus every other region covering at least 0.02% of the frame with a mean difference of at least 25 levels (weaker 12–17-level regions follow shadows and Apple's re-blending). This also fixes `pocketfake compare`. Both backbones were retrained on the corrected labels.
11. **ViT-B/14 replaces ViT-S/14 as the shipped backbone.** With corrected masks, leave-one-case-out on iPhone-source pairs: mean patch AUROC 0.889 vs 0.823, top candidate on the edit 9 vs 8 of 14, untouched native iPhone photos with a false calibrated region 8 vs 13 of 41. On the test set the two tie on the top candidate (7 of 10), and ViT-B is better on AUROC (0.960 vs 0.941) and on the hard textures (A003 lanterns 0.90, A006 0.92, A010 sky 0.93); ViT-S raises fewer calibrated regions off the edits (8 vs 12). The test set has now been looked at under several configurations, so the next new test pairs should confirm the choice.
12. **The detector transfers to Samsung Galaxy AI edits.** Although trained only on Apple Clean Up, the shipped head puts its top candidate on the edit in 7 of 8 Samsung Galaxy AI edits (Galaxy Z Flip6, `dataset/samsung`), and its image score separates those edits from their originals (AUROC 0.98). The one miss (A004) is a change to print on a flat cup surface.
13. **Handcrafted features cannot replace DINOv2 (ablation, 2026-11-10).** With the patch grid, context, row sampling, logistic head and leave-one-case-out protocol held fixed, swapping the DINOv2 features for 38 handcrafted residual statistics at three window sizes lowers iPhone-source mean patch AUROC from 0.889 to 0.779 and doubles the untouched iPhone photos with a false region (16 vs 8 of 41). It fails on the same textures (D001, D002, C008), so it is not a useful second opinion either. See "Handcrafted-feature ablation".
14. **Twenty more iPhone pairs: better localisation, more false alarms, not shipped (2026-11-10).** Retraining ViT-B with `case_E001`–`E021` (53 pairs; E020 is held out) raises leave-one-case-out mean patch AUROC on the 14 older iPhone-source pairs from 0.889 to 0.918 and scores the E pairs at 0.947 (the shipped head, which never saw them: 0.910). But untouched native iPhone photos with a false calibrated region rise from 8 to 11 of 41, and the image score separates edits from untouched photos less well. On the independent test set the two heads tie on the top candidate (7 of 10) and the retrained head is worse on the three hard pairs. The shipped head stays. See "More pairs, hard negatives and a non-linear head".
15. **Hard-negative mining trades localisation for false alarms.** Adding each untouched photo's highest-scoring patches as negatives lowers the false alarms from 11 to 7 of 41, but mean patch AUROC falls from 0.952 to 0.935 and the hard cases fall most.
16. **A non-linear head does not help.** One hidden layer of 64 to 1024 units separates iPhone fills from the hardest clean iPhone patches no better than the linear head (AUROC about 0.60 on held-out rows, where 0.50 is chance). The remaining errors come from the features and the mix of training data, not from the head.
17. **Native-only training data, shipped (2026-11-27).** The head was retrained without any re-shared copies (pairs A001–A003, C002 and C004, and 8 re-shared untouched photos) and with 12 more native iPhone 15 Pro Max pairs (F set): 40 pairs, 44 untouched photos. It was shipped so that every training photo is an original camera export, consistent with re-shared copies being out of scope. It is not a clear accuracy gain. On a new 10-pair test set it localises better (mean patch AUROC 0.861 → 0.911), but almost all of that comes from the 8 iPhone 15 Pro Max pairs, the same phone as the F training pairs. On 20 iPhone 18 Pro pairs that neither head trained on, it is slightly worse (0.911 → 0.898; top candidate on the edit 12 → 10 of 20), and false alarms on untouched photos rise from 8/41 to 10/44. See "Current shipped head" and "Independent test set (2026-11-27)".

## Current shipped head

`pocketfake/learned/weights/head.npz`: DINOv2 ViT-B/14 context head (9216 features per patch), trained on 40 native pairs and 44 native untouched photos with corrected multi-region masks, about 196,000 patch rows. Region threshold 0.751. Built with

```
python scripts/train_patch_head.py --backbone dinov2_vitb14 --exclude case_A001 case_A002 case_A003 case_C002 case_C004 'case_E*'
```

Full record in `head.eval.json`; run outputs in `output/retrain_f/` (not in git).

- **Training pairs (40):** B001–B016, C001, C003, C005–C009, D001–D005, and F001, F004–F006, F010, F011, F013, F014, F017–F020. The 12 F pairs are from an iPhone 15 Pro Max (F014, F019 and F020 have no camera EXIF, but their size and quantisation match native exports).
- **Left out:** the re-shared pairs A001–A003, C002 and C004 (1280 px, no camera EXIF); A004 (no original); the E pairs (kept as an independent check); and the 10 test pairs in `dataset/apple/test/`.
- **Untouched photos (44):** the 8 re-shared copies (IMG_2245, 7367, 7485, 7560, 7561, 9197, 9318, 9331) were deleted, and IMG_0840, 0854 and 0857 were added.
- `scripts/train_patch_head.py` now takes `--exclude` (folder-name patterns) and reads only JPEG/PNG files, so the HEIC copies that used to sit in `case_B001` no longer crash it.

| | Previous head (33 pairs, shipped until 2026-11-27) | Shipped head (40 native pairs) |
|---|---|---|
| **Leave-one-case-out, 28 native pairs in both:** mean / median patch AUROC | 0.940 / 0.987 | 0.934 / 0.994 |
| **Leave-one-case-out, all native pairs:** mean / median patch AUROC | 0.940 / 0.987 (28) | 0.937 / 0.992 (40) |
| **Untouched native iPhone photos with a false calibrated region** | 8 / 41 | 10 / 44 |
| **Image score: edit vs untouched iPhone** | 0.936 | 0.941 |
| **New test set (10 pairs):** mean patch AUROC / top candidate on the edit | 0.861 / 8 of 10 | 0.911 / 7 of 10 |
| **20 E pairs (iPhone 18 Pro):** mean patch AUROC / top candidate on the edit | 0.911 / 12 of 20 | 0.898 / 10 of 20 |

- Among the 28 shared pairs, the new head does better on C007, C008 and C009, and worse on B014, C006, D001 and D003.
- The table below records the previous head against ViT-S and TruFor, on the 33-pair data and the retired test set.

| Corrected masks | Previous ViT-B/14 (33 pairs) | ViT-S/14, same labels | TruFor (benchmark) |
|---|---|---|---|
| **Leave-one-case-out, iPhone-source (14):** mean patch AUROC | **0.889** | 0.823 | 0.894 |
| top candidate on the edit / hottest patch inside the edit | **9** / **8** of 14 | 8 / 8 of 14 | 8 / 3 of 14 |
| **Leave-one-case-out, Samsung/Pixel-source (14):** mean patch AUROC | 0.991 | 0.989 | 0.994 |
| **Native, all sources (28):** mean / median patch AUROC | 0.940 / 0.987 | 0.906 / – | – |
| **Untouched native iPhone photos (41) with a false calibrated region** | **8** | 13 | 41 (at its 0.5 level) |
| **Image score: edit vs untouched iPhone** | **0.936** | – | 0.70 |
| **Independent test set (10 iPhone 18 Pro pairs):** mean patch AUROC | **0.960** | 0.941 | 0.699 |
| top candidate on an edit / hottest patch inside an edit | 7 / 6 of 10 | 7 / 7 of 10 | 3 / 0 of 10 |
| calibrated regions off every edit | 12 | 8 | – |
| **Samsung Galaxy AI edits (8):** mean patch AUROC / top candidate / hottest patch | 0.86 / **7** / **7** of 8 | 0.90 / 7 / 6 of 8 | 0.97 / 5 / 3 of 8 |

- The untouched-photo and training-case figures are leave-one-case-out or cross-fitted; the test-set and Samsung figures come from the head trained on all pairs. Records: `output/fixmask/`, `output/samsung_vitb/`, `output/trufor/compare*.json` (not in git).
- ViT-B needs the 330 MB DINOv2 ViT-B/14 download on first use and is about twice as slow as ViT-S; a single photo still takes seconds on the GPU.

## Evidence ladder

| Order | Evidence | Role | Tool |
|---|---|---|---|
| 1 | Paired original (device, iCloud, sender's library) | Exact localisation when obtainable | `pocketfake compare edited original` |
| 2 | Learned detector map | **Primary blind pixel evidence**: calibrated regions and ranked candidates | `pocketfake analyze <img> --learned` (`learned_overlay.png`) |
| 3 | Learned + visual fused map | Secondary: better worst case on small edits and on B001 | same run (`fused_overlay.png`) |
| 4 | Handcrafted visual profile | Examiner leads (lighting seams, continuity, softness) | `pocketfake analyze <img>` |
| 5 | Metadata fallback: XMP/IPTC/C2PA declarations, render structure | Corroboration only; strippable and forgeable | `pocketfake provenance <file>`, or `provenance` in `report.json` |

## Learned detector

- **Features:** a frozen DINOv2 backbone at native resolution with no resizing: ViT-B/14 for the shipped head (768 dimensions per block), ViT-S/14 for earlier heads (384). The image is cut into 518 px tiles, and tokens from blocks 3, 6, 9 and 12 are concatenated (3072 dimensions per 14 px patch for ViT-B, 1536 for ViT-S). Each patch then gets two context blocks: its features minus the mean of a ring of patches around it (radius 16, inner radius 3 excluded), and its features minus the image mean. That makes 9216 dimensions for ViT-B, 4608 for ViT-S (`pocketfake/learned/features.py`, `with_context`). Each head records its backbone in `metadata["backbone"]`, and the tool and scripts build the matching extractor; heads without it are ViT-S.
- **Training data** (`scripts/train_patch_head.py`):
  - every `dataset/apple/case_*` pair: up to 800 fill patches and 1600 untouched patches from the edit, plus 800 patches from the original;
  - every `dataset/apple/untouched/*` photo: 1600 negative patches;
  - with `--reshares` only: simulated re-shares of every image, and every real WhatsApp copy in `dataset/apple/whatsapp/` (1600 negative patches each). Copies can keep WhatsApp's own filenames. The script matches each copy to its source photo by content and keeps it in that photo's cross-fitting fold. Copies identical to their source are skipped, because WhatsApp passes small, already-compressed files through unchanged.

  Images are used as stored. The head is a class-balanced L2 logistic regression. The shipped weights are `pocketfake/learned/weights/head.npz` (100 KB), with the full evaluation record in `head.eval.json`. `score_map` recognises a context head by its weight count, so older 1536-dimension heads still load.
- **Outputs:** 3×3-smoothed patch probabilities, then:
  - *calibrated regions*: probability above a level that only 0.1% of smoothed patches exceed, pooled over the 21 non-Apple originals (never trained on) and the cross-fitted untouched photos;
  - *ranked candidates*: the top 2% of the image's own map, which always exist, so they say where to look, not whether the image was edited;
  - *image score*: the mean of the top 0.25% of smoothed patches.
- **Setup:**
  ```
  python -m venv .venv
  .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .venv\Scripts\python -m pip install -e .[learned]
  .venv\Scripts\python -m pocketfake analyze dataset\apple\case_A003\edited.jpg -o output\A003 --learned
  ```
  The first run downloads DINOv2 ViT-B/14 through `torch.hub`, about 330 MB (ViT-S/14: 90 MB). A CUDA or ROCm GPU is used when PyTorch sees one. On CPU, a 12 MP image takes about 15 s; a context head holds the whole feature grid in memory, about 0.8 GB for a 24 MP photo.

  On the Windows desktop with the AMD RX 7800 XT, use Python 3.12 and AMD's ROCm wheels instead of the CPU wheel (driver 26.2.2 or later; see AMD's "Install PyTorch via PIP" page for Windows): install `rocm_sdk_core`, `rocm_sdk_devel`, `rocm_sdk_libraries_custom` and `rocm` 7.2.1, then `torch 2.9.1+rocm7.2.1` and `torchvision 0.24.1+rocm7.2.1`, all from `https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`. `torch.cuda.is_available()` is then True.
- **Retraining:** rerun `scripts/train_patch_head.py` whenever pairs or untouched photos are added. Per-image rows are cached in `output/context_rows`, so only new images are extracted. With the cache warm, the 33-pair run took about 90 min on a laptop CPU, mostly for scoring held-out cases and untouched photos. On the RX 7800 XT, the full run from a cold cache took about 80 min (feature extraction 29 min) and reproduced `head.eval.json` to within 0.0001 AUROC per case. The GPU only runs DINOv2; context features and head fitting still run on the CPU. Measured on the RX 7800 XT with a warm cache: a full retrain with evaluation takes about 47 min for ViT-S and 1 h 36 min for ViT-B (`--backbone dinov2_vitb14`, with its own `--cache`, `--save` and `--loo-heads`); held-out sheets add 12 and 20 min, and scoring the test set 7 and 13 min. Then:
  - `scripts/render_held_out_cases.py [--cases "case_C*"]` renders each case's held-out heatmap beside the true edit, to `output/held_out_cases/` with a `summary.json`;
  - `scripts/evaluate_fusion.py` compares the learned, visual and fused maps on the held-out heads;
  - `scripts/experiment_context_heads.py` reruns the with/without-context and iPhone-only comparison, with `--render` for three-panel sheets.

### Held-out results

Patch AUROC: 0.5 is chance, 1.0 is perfect. Each case is scored by a head trained without it; untouched photos are cross-fitted in 4 folds.

Groups:
- **native:** camera files;
- **already re-shared:** files that were re-shared before reaching the dataset (1280 px, no camera EXIF): A001–A003, C002 and C004, and 8 untouched photos.

| | Native, with context | Native, previous head (no context) | Already re-shared, with context |
|---|---|---|---|
| Pairs | 28 (14 iPhone-source) | 28 | 5 |
| Learned map, mean / median | **0.91** / 0.98 | 0.88 / 0.95 | 0.84 / 0.91 |
| Learned map, iPhone-source / other-source mean | **0.82** / 0.99 | 0.79 / 0.98 | – |
| Image score: edit vs own original | 0.87 | 0.92 | 0.68 |
| Image score: edit vs untouched iPhone | 0.91 | 0.87 | 0.58 |
| Untouched iPhone photos with a calibrated region (independent threshold) | **10 / 41** | 23 / 41 | 1 / 8 |

The previous head was also trained on simulated re-shares, so the two native columns differ in both respects. The native-only experiment (`output/context_experiment.json`) isolates context: iPhone-source 0.789 → 0.825, other-source 0.979 → 0.986, with training otherwise identical.

On the 19-pair set, the fused map scored 0.86 native and 0.82 re-shared, and the visual profile 0.64 and 0.62. The fused map has not been re-evaluated since.

**Shipped context head, 14 native iPhone-source cases** (`output/held_out_cases/summary.json`): the top candidate lands on the edit in 8 (B001, C001, C003, C005, C007, C009, D004, D005). It misses in B004 (the climber's arm ranks first; the fill is C2), C006 (a pavement patch and the wheel rank above the fill's edge), D003 (the 0.2% fill is found only as a lower candidate), and C008, D001 and D002.

**Visual check of the 14 native iPhone-source cases, previous head** (`scripts/render_held_out_cases.py`):
- **clear hit (4):** B004, C005, C007, D004;
- **useful but partial (5):** B001, C003, C009 and D005 have the fill among the top candidates but with strong false highlights nearby; D003 finds a 0.2% fill, but only as its 6th candidate;
- **miss (5):** C001, C006, C008, D001, D002.

The script's "top-3 candidates hit" count overstates hits, because it counts any box overlap. D002 is an example: its top box overlaps the fill, but the heat is on the tile strip next to it.

The weak cases are:
- native iPhone-source pairs on busy texture or fine structure: C008 (0.50), D002 (0.43), D001 (0.43) and C006 (0.64);
- the already-shared A001–A003.

On the 19-pair set, the fused map beat the learned map on the smallest re-shared edits, which is why it is kept as a secondary output.

### Caveats

- **iPhone-source localisation is still weaker.** 14 of 28 native pairs start from iPhone photos, and those average 0.82 against 0.99 for Samsung/Pixel-source pairs. Casework will mostly involve iPhone photos.
- **Only two iPhone models.** The untouched photos come from one iPhone 17 and one iPhone 18 Pro.
- **The shipped head is not validated on re-shared or re-compressed copies.** It was trained on original-quality files only; retrain with `--reshares` to measure it.
- **The reference masks are derived from paired differences**, so they include Apple's feathered blend halo. Since 2026-09-25 they keep every separate edited region (see summary item 10); results measured before that used only the largest region.

## Independent test set (2026-11-27)

`dataset/apple/test/`: 10 pairs that no head has trained on: E020 and E022 (iPhone 18 Pro), and F002, F003, F007, F008, F009, F012, F015 and F016 (iPhone 15 Pro Max). How they were picked:
- No head or experiment had trained on them or been chosen using them.
- Photos taken on the same day stay on the same side: F008 and F009, and F015 and F016, are both in the test set; F004–F006 are all in training.
- Intact camera metadata, and a spread of edit sizes (0.5–14% of the frame) and scenes.
- No detector score was looked at while choosing.

Each head scored the set once (`scripts/score_test_set.py`, records in `output/retrain_f/test_shipped/` and `output/retrain_f/test_new/`). The 20 other E pairs, which neither head trained on, were scored as a second check (`output/e_pairs/shipped_on_E/`, `output/retrain_f/new_on_E/`).

| | Previous head, test set | New head, test set | Previous head, 20 E pairs | New head, 20 E pairs |
|---|---|---|---|---|
| Mean / median patch AUROC | 0.861 / 0.949 | **0.911 / 0.967** | **0.911 / 0.951** | 0.898 / 0.945 |
| Top 2% of patches inside the edit | 0.39 | **0.57** | **0.30** | 0.28 |
| Top candidate on the edit | **8 / 10** | 7 / 10 | **12 / 20** | 10 / 20 |
| Edit among the top 3 candidates | 9 / 10 | 9 / 10 | **14 / 20** | 12 / 20 |
| Edits with a calibrated region on the edit | **8 / 10** | 7 / 10 | **13 / 20** | 12 / 20 |
| Calibrated regions off the edit | **36** | 47 | 64 | **62** |
| Image score: edit vs own original | **0.85** | 0.83 | 0.80 | **0.82** |

- **The test-set gain is from the F pairs.** F002 (0.72 → 0.98) and F007 (0.74 → 0.96) improve most. Both E pairs get worse (E020 0.75 → 0.70, E022 0.93 → 0.91). On the 20 E pairs the new head has a higher AUROC on only 7. Adding pairs from one phone moves the head toward that phone, as the 53-pair E retrain did.
- **F012 is missed by both heads:** the edit covers 0.5% of the frame.
- **The new head's image scores are higher across the board**, on originals too: 8 of 10 edits reach 0.90 (previous head: 2), but it separates edits from their originals no better.

## Retired iPhone test set (until 2026-11-27)

Retired because the previous head was chosen with it, and it had been scored under ViT-S, ViT-B, TruFor and the 53-pair head. Now in `dataset/apple/test_old/`; the record is `output/test_set/summary.json`.

`dataset/apple/test_old/test_A001`–`test_A010`: 10 Clean Up pairs from an iPhone 18 Pro (iOS 27), captured 2026-09-24. Every edit carries Apple's Clean Up declaration and every original has none. Training, the context experiments and the held-out renders read only `dataset/apple/case_*` and `untouched/`, so these pairs are never trained or tuned on.

`scripts/score_test_set.py` scored them once with the shipped head and its shipped threshold (0.8003). The record is `output/test_set/summary.json`, with one sheet per pair. The script refuses to overwrite an existing record; rerun it with `--force` only if the test set itself changes, never to try another model on it. A future model should be compared on this set once, after all its choices are fixed on the training cases.

The edits are small: 0.17–2.1% of the frame (training edits mostly 1–10%).

| | Test set (10 iPhone 18 Pro pairs) | Held-out estimate (14 iPhone-source training cases) |
|---|---|---|
| Mean / median patch AUROC | 0.945 / 0.971 | 0.825 / 0.940 |
| Top candidate on the edit | **6 / 10** | 8 / 14 |
| Edit among the top 3 candidates | 7 / 10 | – |
| Hottest patch inside the edit | 4 / 10 | 8 / 14 |
| Edits with a calibrated region on the edit | 6 / 10 | – |
| Calibrated regions off the edit | 11, in 5 photos | – |
| Image score ≥ 0.90 | 2 / 10 | 17 / 28 (native, all sources) |
| Image score: edit vs own original | 0.80 | 0.87 (native, all sources) |

- **The top-candidate rate (60%) matches the held-out estimate (57%)**, which suggests the held-out numbers are not badly overfitted by the design choices made on those cases.
- **AUROC is inflated by the small edits**: almost every patch is an easy negative. Top-2% precision is capped by edit size (a 0.25% edit can fill at most 12.5% of the top 2%); against that cap the head reaches 52% on average, and 95–96% on A007 and A008.
- **Misses:** A003 (fill inside a wall of repeated lanterns, the same failure class as D001 and D002), A010 (a hanging object removed against plain sky: the map is almost flat), and A006 (partial).
- **False highlights remain:** A001 and A008 each raise 4 calibrated regions off the edit, and 4 of 10 edits raise no calibrated region. Ranked candidates are more useful than calibrated regions here.
- **The whole-image score does not work at this edit size.**
- One phone model, and 10 cases: one case moves a rate by 10 points.

## TruFor benchmark

TruFor (Guillaro et al., "TruFor: Leveraging all-round clues for trustworthy image forgery detection and localization", CVPR 2023, GRIP-UNINA) was run as an external baseline on the same 33 training cases and the 49 untouched photos (`scripts/compare_trufor.py`, results in `output/trufor/compare.json`, iPhone-source sheets in `output/trufor/sheets/`). It was never trained on this data, so every case is held out for it.

**TruFor is a benchmark only.** It is not part of the tool, and none of its outputs or features are used to train the learned head.

How it was run:
- released weights, frozen, from the local TruFor install (not in this repository; the weights file is copied out of the `trufor` Docker image into the gitignored `models/trufor/`);
- **native resolution, whole image in one pass**, as in TruFor's reference inference. Tiling is not a substitute: TruFor has image-global operations (attention, global pooling in its fusion modules, confidence pooling), and tiles changed its answer (B001 AUROC 0.90, 0.67 and 0.91 with 1024, 1536 and 2048 px tiles). To fit 24 MP in 16 GB, four exact rewrites are applied at run time: Noiseprint++ in tiles with a halo, query-chunked attention, row-banded Mix-FFN and decoder. They match the original model to 1.5e-6 and the Docker output to 4e-4;
- JPEG decoded with the Pillow in TruFor's reference Docker image. TruFor is decoder-sensitive: Pillow 12 moved one test JPEG's score from 0.09 to 0.17;
- the map pooled to the 14 px patch grid and 3×3-smoothed, and scored with the same metrics as the learned head.

| | iPhone-source (14) | | Samsung/Pixel-source (14) | | Already re-shared (5) | |
|---|---|---|---|---|---|---|
| | TruFor | Learned head | TruFor | Learned head | TruFor | Learned head |
| Mean patch AUROC | 0.896 | 0.825 | 0.992 | 0.986 | 0.820 | 0.835 |
| Top-2% patches inside the edit | 0.48 | 0.38 | 0.65 | 0.62 | 0.25 | 0.23 |
| Hottest patch inside the edit | 3 / 14 | **8 / 14** | 8 / 14 | 10 / 14 | 2 / 5 | 1 / 5 |
| Top candidate on the edit | 8 / 14 | 8 / 14 | 10 / 14 | 11 / 14 | 2 / 5 | 2 / 5 |

- **TruFor localises the learned head's texture failures:** D001 0.43 → 0.97, D002 0.43 → 0.83, C006 0.64 → 0.90, C008 0.50 → 0.77. It loses on C009 (0.86 → 0.64, heat on the frame edge) and D003 (0.94 → 0.70). So these fills are detectable from pixel evidence.
- **But its map saturates on clean iPhone photos:** at its own 0.5 level it raises a region on 41 of 41 untouched native iPhone photos (the learned head: 10 of 41 at its independent threshold). The median untouched photo peaks at 0.97, and it takes a level of 0.98 to flag only 11 of 41, at which point only 8 of 14 iPhone edits raise any region.
- **Its integrity score barely separates edits from untouched photos** (AUROC 0.70; learned head 0.91): 9 of 41 untouched photos and 13 of 28 native edits score above 0.5.
- **Licence:** TruFor's licence allows non-profit, informational use only, requires its notices to be kept, and requires the authors to be cited when results are published.
- Running it on a rendered sheet or any resized or annotated copy measures the drawing, not the photo: run it on `dataset/apple/case_*/edited.*`.

**On the independent test set** (`--test-set`, results in `output/trufor/compare_test.json`, sheets in `output/trufor/sheets_test/`). Neither model has seen these pairs; the learned head's side is its one-time record from `scripts/score_test_set.py`.

| Test set (10 iPhone 18 Pro pairs) | Learned head (shipped) | TruFor |
|---|---|---|
| Mean / median patch AUROC | **0.945 / 0.971** | 0.700 / 0.727 |
| Top candidate on the edit | **6 / 10** | 3 / 10 |
| Hottest patch inside the edit | **4 / 10** | 0 / 10 |
| Top-2% patches inside the edit | **0.19** | 0.03 |

- TruFor's training-case advantage does not carry over: on these small edits it mostly lights object boundaries and busy structure (A002: palm trunks, the mascot's outline and the skyline; A006: 0.36, below chance).
- It still does better on repeated structure: A003 (lantern wall) 0.97 against the learned head's 0.80, but its heat covers the whole lantern texture, so its hottest spot is off the edit. Both are weak on A010 (fill against plain sky: 0.71 and 0.85).

## Blind handcrafted-signal experiment

`scripts/probe_blind_signals.py dataset/apple` computes each signal from the edited image only. It reports two AUROCs: fill against the whole image, and fill against a same-scene ring just outside the blend halo.

| Signal | A001 all / ring | A002\* all / ring | A003 all / ring | B001 all / ring |
|---|---|---|---|---|
| Same-table JPEG recompression change | 0.42 / 0.49 | 0.73 / 0.43 | 0.70 / 0.43 | 0.44 / 0.49 |
| High-frequency energy | 0.45 / 0.54 | 0.81 / 0.65 | 0.59 / 0.31 | 0.42 / 0.54 |
| Band-limit (fine / coarse detail) | 0.69 / 0.61 | 0.68 / 0.54 | 0.59 / 0.37 | 0.30 / 0.33 |
| Noise level (Immerkaer MAD) | 0.50 / 0.58 | 0.88 / 0.78 | 0.64 / 0.35 | 0.17 / 0.32 |
| Chroma-to-luma detail | 0.56 / 0.51 | 0.22 / 0.35 | 0.45 / 0.76 | 0.62 / 0.59 |
| Resampling periodicity (Kirchner) | 0.41 / 0.37 | 0.16 / 0.27 | 0.60 / 0.70 | 0.73 / 0.59 |

\*A002 was measured on the committed `edited.jpg` (see "Housekeeping").

Each signal flips direction on at least one case, because the result is driven by scene content, not by the fill's own statistics. Same-table recompression finds nothing even on the native file, because Photos re-renders the whole frame.

## Handcrafted-feature ablation

`scripts/experiment_handcrafted_head.py` tests whether a lightweight, network-free feature set can stand in for DINOv2. Only the features change; everything else matches `scripts/train_patch_head.py`: the same 33 pairs and 49 untouched photos as the shipped ViT-B record, the 14 px patch grid, the ring and image-mean context, the row sampling, the L2 logistic head, and leave-one-case-out scoring. The independent test set is not read. Results are in `output/handcrafted/result.json` (not in git).

- **Features:** 38 statistics per patch, each at 14, 42 and 98 px windows (114 values, 342 with context). They are built from means of pixel-level products: luma residual energy in three bands and their ratios, kurtosis, lag-1 and lag-2 residual autocorrelation, second-derivative energies and their anisotropy, R/G/B residual correlations, chroma residual energy and its covariance with luma, and mean colour and clipping.
- **Cost:** about 2 s per 12 MP image on the CPU, with no model download (DINOv2 ViT-B: about 15 s and 330 MB).

| Leave-one-case-out, corrected masks | Handcrafted | Shipped DINOv2 ViT-B/14 |
|---|---|---|
| **iPhone-source (14):** mean / median patch AUROC | 0.779 / 0.870 | **0.889 / 0.955** |
| top candidate on the edit / hottest patch inside the edit | 7 / 5 of 14 | **9 / 8 of 14** |
| **Samsung/Pixel-source (14):** mean / median patch AUROC | 0.955 / 0.994 | **0.991 / 0.999** |
| top candidate on the edit / hottest patch inside the edit | 11 / 11 of 14 | **12 / 12 of 14** |
| **Already re-shared (5):** mean patch AUROC | 0.397 | **0.839** |
| **Untouched native iPhone photos (41) with a false calibrated region** | 16 | **8** |
| **Image score: edit vs untouched iPhone** | 0.810 | **0.936** |

- **It loses on every group, and on AUROC in each of the 14 iPhone-source cases.**
- **It is not complementary.** It is weakest where the learned head is weakest: D002 (tiles) 0.13 against 0.47, D001 (escalator) 0.54 against 0.67, C008 (foliage) 0.62 against 0.76.
- **It gets the easy cases.** Clean Up fills are smoother than their surroundings, and against a Galaxy photo's sharpened output that alone localises most fills (0.955). Against iPhone output the same deficit is too small.
- **Re-shared copies break it** (below chance): downscaling and recompression remove the residual statistics it depends on.
- The 38 statistics were chosen in one pass and not tuned, so a better handcrafted set could narrow the gap; a deficit this consistent across groups is unlikely to reverse.

## More pairs, hard negatives and a non-linear head

Measured on 2026-11-10 with ViT-B/14 and the corrected masks. None of these heads is shipped. Records are in `output/e_pairs/` and `output/hardneg/` (not in git).

### Retraining with the E pairs

`dataset/apple/case_E001`–`E021` are 21 Clean Up pairs from the iPhone 18 Pro (iOS 27.0 and 27.0.1), mostly objects removed from ordinary scenes, with edits of 0.14–6.2% of the frame. `case_E020` is kept out of training as a test case: its original is named `IMG_0641.JPG`, so the training script skips the folder. Do not rename it.

The shipped head scored the 20 E pairs once before they were trained on (`scripts/score_test_set.py --test dataset/apple --pattern "case_E*"`, record in `output/e_pairs/shipped_on_E/`). The retrain is `scripts/train_patch_head.py --backbone dinov2_vitb14` on 53 pairs and the same 49 untouched photos, saved to `output/e_pairs/vitb/`.

| Leave-one-case-out unless noted | Shipped head (33 pairs) | Retrained (53 pairs) |
|---|---|---|
| **Older iPhone-source pairs (14):** mean / median patch AUROC | 0.889 / 0.955 | 0.918 / 0.958 |
| top candidate on the edit / hottest patch inside the edit | 9 / 8 of 14 | 10 / 9 of 14 |
| **E pairs (20):** mean / median patch AUROC | 0.910 / 0.951 (never trained on them) | 0.947 / 0.977 |
| top candidate on the edit / hottest patch inside the edit | 12 / 8 of 20 | 14 / 11 of 20 |
| **Samsung/Pixel-source pairs (14):** mean patch AUROC | 0.991 | 0.993 |
| **Untouched native iPhone photos (41) with a false calibrated region** | 8 | 11 |
| Median image score of an untouched native iPhone photo | 0.40 | 0.51 |
| **Image score: edit vs untouched iPhone** | 0.936 (28 edits) | 0.882 (48 edits) |
| **Independent test set (10):** mean / median patch AUROC | 0.960 / 0.976 | 0.936 / 0.983 |
| top candidate on an edit / hottest patch inside an edit | 7 / 6 of 10 | 7 / 7 of 10 |
| calibrated regions off every edit | 12 | 4 |
| `case_E020` (one pair, neither head trained on it): patch AUROC | 0.748 | 0.714 |

- **Localisation improves on the training cases.** C008 (foliage) goes from 0.76 to 0.90 and now has its top candidate on the edit; D001 from 0.67 to 0.82; D002 stays at chance (0.51). New weak cases: E011 (0.70) and E005 (0.86, an edit of 0.14% of the frame).
- **On the test set the hard pairs get worse:** A003 (lanterns) 0.90 → 0.77, A006 0.92 → 0.88, A010 (plain sky) 0.93 → 0.83. The other seven are equal or better. The fewer off-edit regions partly reflect the retrained head's higher region threshold (0.875 against 0.747).
- **The E fills are what raise the scores of untouched photos.** Refitting on the cached rows with only the E pairs' negatives added leaves the untouched scores where they were; adding only their fills gives both the localisation gain and the rise. Weighting the untouched rows 2 or 4 times, or the E fills by half, changes neither.
- **The mix of edits matters as much as the count.** The E pairs are one kind of edit on one phone, and the head moved toward it.
- The independent test set has now been scored under one more configuration. It should not be used to choose a model again.

### Hard-negative mining

`scripts/experiment_hard_negatives.py`. Training samples 1600 of about 125,000 patches from a 24 MP untouched photo, while the image score is the mean of the top 0.25%, so the clean patches that decide it are almost never trained on. The experiment scores each untouched photo, and each pair's original, with a head that never trained on it, keeps the top 1% of smoothed patches (64 to 800 per image) as extra negatives, refits, and repeats the evaluation of `train_patch_head.py`. A photo's mined rows are left out of any head that scores that photo. Mining added 30,739 rows from the untouched photos and 32,160 from the originals. The script runs feature extraction, scoring and fitting on the GPU; its no-mining column reproduces the retrained record above.

| 53 pairs, leave-one-case-out, 48 native | No mining | Mined: untouched photos | Mined: untouched photos and originals |
|---|---|---|---|
| Untouched native iPhone photos (41) with a false calibrated region | 11 | 7 | 6 |
| Image score: edit vs untouched iPhone | 0.882 | 0.905 | 0.887 |
| Image score: edit vs own original | 0.891 | 0.860 | 0.865 |
| Mean / median patch AUROC | 0.952 / 0.984 | 0.935 / 0.979 | 0.908 / 0.966 |
| iPhone-source pairs (34): mean patch AUROC | 0.935 | 0.912 | 0.875 |
| Top candidate on the edit / edit among the top 3 | 36 / 44 of 48 | 36 / 42 of 48 | 35 / 40 of 48 |
| Calibrated regions off the edit | 52 | 69 | 55 |
| Already re-shared (5): mean patch AUROC | 0.862 | 0.825 | 0.696 |

- **A trade, not a fix.** The false alarms fall, and so does localisation, most of all on the hard cases: E005 0.86 → 0.68, E011 0.70 → 0.57, D002 0.51 → 0.47. Samsung/Pixel-source pairs barely move (0.993 → 0.990).
- Mining from the pair originals as well is worse on every localisation measure.
- Only one round of mining was run.

### Non-linear head

`scripts/experiment_nonlinear_head.py` (results in `output/hardneg/nonlinear_screen.json`) compares the linear head with one-hidden-layer heads on held-out rows, in four folds over cases and untouched photos. It is a screen on sampled rows, not on whole-image maps. The key measure is new: iPhone-source fills against the mined clean patches of other untouched photos, which tests calibration across photos.

| Head (held-out rows) | iPhone fills vs hard clean patches | Fill vs untouched in the same edit: older iPhone-source / E |
|---|---|---|
| Linear | 0.53 | 0.888 / 0.920 |
| Linear, with mined rows | 0.59 | 0.869 / 0.893 |
| 64 hidden units, with mined rows | 0.60 | 0.855 / 0.899 |
| 256 hidden units, no mined rows | 0.56 | 0.871 / 0.912 |
| 256 hidden units, with mined rows | 0.60 | 0.857 / 0.895 |
| 256 hidden units, with mined rows, no dropout | 0.61 | 0.872 / 0.901 |
| 1024 hidden units, with mined rows | 0.60 | 0.859 / 0.898 |

- **No non-linear head beats the linear one**, and size makes no difference, so the whole-image evaluation was not run for them.
- The hard clean patches were chosen by the linear head, so they are the ones that look most like fill to it. A non-linear head trained on other photos' hard patches still could not separate them.
- **Conclusion:** frozen DINOv2 features only weakly separate a Clean Up fill from the smoothest clean areas of an iPhone photo. Changing the head or reweighting rows does not get past that; more varied data or adapted features might.

## What Clean Up does to a native export (B001 pair)

- The whole frame is re-encoded: mean difference outside the fill is about 1 level, and only 26% of pixels are bit-identical. There is no larger rectangular working crop.
- A feathered blend halo about 64 px wide surrounds the fill: mean difference is 4.3 levels in the first 16 px ring and 0.9 levels far away.

## Metadata fallback

`pocketfake/provenance.py` scans raw bytes, so it covers JPEG, HEIC and PNG. It is reported after the pixel evidence and never affects scores or regions.

- Apple Clean Up: XMP `photoshop:Credit` / IPTC `2:110` containing "Apple Photos … Clean Up", and `Iptc4xmpExt:DigitalSourceType = compositeWithTrainedAlgorithmicMedia`. iOS 18.1 wrote "Apple Photos Clean Up"; iOS 27 writes "Apple Photos Generative Edit: Clean Up". Photos keys its badge on DigitalSourceType. Credit and DigitalSourceType can both be removed with exiftool, so a mismatch between them suggests tampering.
- Google Photos and Samsung Galaxy AI: C2PA manifests (`c2pa.actions`, `digitalSourceType`). The signatures are **not** validated yet.
- Render structure: capture EXIF whose `PixelXDimension/PixelYDimension` are the transpose of the stored size, with `Orientation=1`. This means an editor rendered the file after capture. It is not specific to Apple and does not show a generative edit.
- Dataset sweep: 0 of 25 originals were flagged. B001, all 8 Samsung edits, and Gemini A001 carry declarations. A001–A003 carry none, because re-sharing stripped them.

## Next steps

1. **A stronger model.** DINOv2 ViT-B/14 or ViT-L/14 features, or LoRA fine-tuning of the backbone (DinoLizer) on the RX 7800 XT. The context head is the baseline to beat: compare on the leave-one-case-out record first, then once on the independent test set.
2. **Our own evidence for the remaining failures.** Context does not rescue C008 (foliage), D001 (escalator), D002 (tiles) or test A003 (repeated lanterns), and A010 (fill against plain sky) is missed. The TruFor benchmark shows these fills are detectable from pixels. Options, within our own method (TruFor itself is not used in the tool or for training):
   - the device's sensor fingerprint (PRNU) when other photos from the same phone are available, which can be tested now on the iPhone 17 and iPhone 18 Pro photos;
   - an edge- or boundary-aware target: in C006 the context head's candidates trace the fill's edge.
3. **More iPhone-source training pairs, aimed at the failure textures:** Clean Up on bare foliage, asphalt, grating, repeated structure and plain sky as well as on objects, several edits per photo. Fine-tuning needs them. Keep them in `case_*`, separate from the test set. The 20 E pairs showed that more pairs of one kind shift the head toward that kind, so the next pairs should widen the mix. The E pairs are not in the shipped head.
4. **Untouched photos from other iPhone models and photographers**, for example CSAFE (30 iPhone 11/12/14 Pro devices, CC BY 4.0). Only 8 of the 49 untouched photos are from the iPhone 18 Pro, the phone behind all the E pairs and the test set.
5. **Keep the new test set clean.** `dataset/apple/test/` has been scored once by each of two heads. Compare the next model on it once, after every choice is fixed on the training cases. The 20 E pairs are now also a comparison set, so pairs for the next retrain should come from other phones.
6. **Image-level decision.** Fit an image-level classifier on pooled patch statistics, and report its false-positive rate on held-out untouched photos before trusting it.
7. **Validate C2PA signatures** with `c2pa-python`, for the metadata fallback.
8. **Device workflow:** for casework with a device or iCloud extraction, the Photos library keeps the original beside `FullSizeRender.*`. Pair them and run `compare`. The Clean Up-specific identifiers in `Photos.sqlite` and `Adjustments.plist` are unverified.
9. **Re-shared copies (deferred).** If they come back into scope, retrain with `--reshares`; pair matching for WhatsApp copies of edits still has to be added.

## References

- DinoLizer: DINOv2 + LoRA for generative-inpainting localisation, [arXiv 2511.20722](https://arxiv.org/abs/2511.20722).
- Cozzolino et al., few-shot adaptation of frozen CLIP features to new generators: [project page](https://grip-unina.github.io/ClipBased-SyntheticImageDetection/).
- EXIF as Language, zero-shot splice localisation: [repo](https://github.com/hellomuffin/exif-as-language).
- Apple Clean Up metadata forensics: [malwr4n6](https://www.malwr4n6.com/post/apple-intelligence-photo-forensics).
- LaMa weights used for the proxy experiment: [Sanster/models big-lama](https://github.com/Sanster/models/releases/tag/add_big_lama).
- TruFor, used as a benchmark: Guillaro, Cozzolino, Sud, Dufour and Verdoliva, CVPR 2023, [project page](https://grip-unina.github.io/TruFor/).

## Housekeeping

- `dataset/apple/case_A002/edited.jpg` has an uncommitted change. The pixels are identical, but Windows added an `Orientation=8` tag, which breaks `compare`. The training script works around it; restore the file with `git checkout -- dataset/apple/case_A002/edited.jpg` unless the change was intended.
- Downloaded weights live in the gitignored `models/` folder (LaMa, and TruFor in `models/trufor/`) and in the `torch.hub` cache (DINOv2).

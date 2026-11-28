# PocketFake

PocketFake looks for local generative edits in photos, such as an object removed with Apple Photos Clean Up or Samsung Galaxy AI. It shows where in the photo an edit is likely to be, gives the photo an image score, and reads any edit declaration stored in the file's metadata.

**Results are leads for an examiner, not proof.** A hot spot means "look here", and finding nothing does not mean the photo is unedited.

## Setup

You need Windows, Python 3.10 or newer, about 4 GB of free disk space and internet access for the first run. Run every command in PowerShell from the repository folder.

```powershell
git clone https://github.com/unablebagel/PocketFake.git
cd PocketFake
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e .[learned,app]
```

The first analysis downloads the DINOv2 model (about 330 MB).

## Run the dashboard

```powershell
.venv\Scripts\python -m streamlit run pocketfake\app.py
```

A browser tab opens at <http://localhost:8501>. Choose a JPEG or PNG, click **Analyze** and wait about 1–2 minutes. You get:

- **Heatmaps** (Learned, Fused, Handcrafted): red is more suspicious. Numbered boxes rank the areas to check, box 1 first.
- **Image score** (0 to 1): 0.90 or above is a strong lead.
- **Metadata verdict**: whether the file declares an edit, for example `declared_apple_clean_up`. Metadata can be stripped or forged, so use it only to back up the pixel evidence.
- **Download report.json**: the full report.

Press `Ctrl+C` in the terminal to stop it. Run it locally only, and never click Streamlit's **Deploy** button: case photos are evidence.

## Run from the command line

Analyze one photo:

```powershell
.venv\Scripts\python -m pocketfake analyze dataset\apple\case_B001\edited.JPG --output output\check --learned
```

Read only the metadata:

```powershell
.venv\Scripts\python -m pocketfake provenance dataset\apple\case_B001\edited.JPG
```

Compare an edited photo with its original:

```powershell
.venv\Scripts\python -m pocketfake compare dataset\samsung\case_A001\edited.jpg dataset\samsung\case_A001\original.jpg --output output\samsung\case_A001\comparison
```

## Dataset

Photos are in `dataset\<source>\<case>\` (sources: `apple`, `gemini`, `local`, `samsung`). Each case holds `original.jpg` and `edited.jpg`. Record what you tested, and any misses or false alarms, in the case's `notes.md`.

To add photos and retrain the learned detector, see [docs/adding-training-data.md](docs/adding-training-data.md).

## Tips

- Analyze the original file, not a screenshot, a re-saved copy or one sent through a messaging app.
- Don't commit `output\` or `.venv` to git.
- Detection is weaker on very small edits, busy textures and plain sky. See [docs/apple-clean-up-detection.md](docs/apple-clean-up-detection.md) for test results.

"""Local Streamlit dashboard for PocketFake: analyze one photo in the browser.

Start with:  python -m streamlit run pocketfake/app.py
Runs locally only. Case photos are evidence; do not deploy this to a public server.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import streamlit as st

from pocketfake.pipeline import analyze_image

VERDICTS = {
    "declared_apple_clean_up": "The file declares an Apple Clean Up edit",
    "declared_generative_edit": "The file declares a generative AI edit",
    "undeclared_post_capture_render": "The file was rendered after capture, with no edit declaration",
    "no_provenance_markers": "No edit declaration found (this does not mean the photo is unedited)",
}
OVERLAYS = {"Learned": "learned_overlay", "Fused": "fused_overlay", "Handcrafted": "overlay"}

st.set_page_config(page_title="PocketFake", layout="wide")
st.title("PocketFake")
st.warning("Results are leads for an examiner to review, not proof of editing.")

uploaded = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.session_state.pop("result", None)
    st.stop()

# Drop results from a previous photo so they are never shown next to a new upload.
upload_key = (uploaded.name, uploaded.size)
if st.session_state.get("result", {}).get("key") != upload_key:
    st.session_state.pop("result", None)

if st.button("Analyze", type="primary"):
    # New folder per run, and the upload's exact bytes: re-encoding would destroy the
    # JPEG traces and metadata the analysis reads.
    folder = Path(tempfile.mkdtemp(prefix="pocketfake_"))
    try:
        image_path = folder / Path(uploaded.name).name
        image_path.write_bytes(uploaded.getvalue())
        with st.spinner("Analyzing (about 15 s)..."):
            report = analyze_image(image_path, folder / "output", learned=True)
        outputs = report["outputs"]
        # Keep only what the page shows, in memory, so the folder can be deleted below.
        st.session_state["result"] = {
            "key": upload_key,
            "report": report,
            "image": image_path.read_bytes(),
            "overlays": {key: Path(outputs[key]).read_bytes() for key in OVERLAYS.values() if outputs.get(key)},
            "report_json": Path(outputs["report"]).read_bytes(),
        }
    except Exception as error:  # show any failure (e.g. PyTorch missing) instead of crashing
        st.session_state.pop("result", None)
        st.error(f"Analysis failed: {type(error).__name__}: {error}")
    finally:
        # Each run writes 100-200 MB of heatmaps; leave none of it (or the photo) in Temp.
        shutil.rmtree(folder, ignore_errors=True)

result = st.session_state.get("result")
if result is None:
    st.stop()

report = result["report"]
learned = report["learned"]

left, right = st.columns(2)
left.image(result["image"], caption="Uploaded photo", width="stretch")
heatmaps = right.tabs(list(OVERLAYS))
for tab, key in zip(heatmaps, OVERLAYS.values()):
    if key in result["overlays"]:
        tab.image(result["overlays"][key], caption=key, width="stretch")
    else:
        tab.info("Not produced for this photo.")

st.metric("Image score", f"{learned['image_score']:.3f}")

st.subheader(f"Calibrated regions (probability >= {learned['region_threshold']:.3f})")
if learned["calibrated_regions"]:
    st.dataframe([{"region": f"L{n}", "bbox": str(r["bbox"]), "peak score": round(r["score"], 3),
                   "patches": r["patch_count"]} for n, r in enumerate(learned["calibrated_regions"], 1)],
                 hide_index=True)
else:
    st.write("None above the calibrated threshold.")

st.subheader("Ranked candidates")
st.caption("Top 2% of this image: where to look, not whether it was edited.")
st.dataframe([{"candidate": f"C{n}", "bbox": str(r["bbox"]), "patches": r["patch_count"]}
              for n, r in enumerate(learned["ranked_candidates"], 1)], hide_index=True)

st.subheader("Metadata verdict")
provenance = report["provenance"]
st.write(f"**{VERDICTS.get(provenance['verdict'], provenance['verdict'])}** (`{provenance['verdict']}`)")
st.markdown("\n".join(f"- {finding}" for finding in provenance["findings"]) or "No findings.")
st.caption("Metadata is corroboration only: it can be stripped or forged.")

with st.expander("Detector limitations"):
    st.write(learned["limitations"])

st.download_button("Download report.json", result["report_json"],
                   file_name="report.json", mime="application/json")

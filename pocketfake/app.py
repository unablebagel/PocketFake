"""Local Streamlit dashboard for PocketFake: analyze one photo in the browser.

Start with:  python -m streamlit run pocketfake/app.py
Runs locally only. Case photos are evidence; do not deploy this to a public server.
"""

from __future__ import annotations

import base64
import io
import shutil
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from pocketfake.pipeline import analyze_image

VERDICTS = {
    "declared_apple_clean_up": "The file declares an Apple Clean Up edit",
    "declared_generative_edit": "The file declares a generative AI edit",
    "undeclared_post_capture_render": "The file was rendered after capture, with no edit declaration",
    "no_provenance_markers": "No edit declaration found (this does not mean the photo is unedited)",
}

# Fixed display width in pixels, so a full photo and its heatmap fit on screen at a glance.
IMAGE_WIDTH = 380

HEATMAPS = [
    ("Learned", "learned_overlay",
     "Main evidence. A detector trained on real generative edits scores every small patch of the "
     "photo; red areas look most like a generative fill. Boxes L1, L2... are calibrated regions; "
     "C1, C2... are ranked candidates, shown when no region passes the threshold."),
    ("Fused", "fused_overlay",
     "The learned map averaged with the handcrafted map. A second opinion that sometimes picks out "
     "very small edits better than the learned map alone."),
    ("Handcrafted", "overlay",
     "Older hand-designed checks for seams, softness, texture and lighting breaks. Weaker evidence: "
     "extra places to look, not a verdict."),
]

ZOOM_VIEWER = """
<div id="view" style="position:relative;width:100%;height:600px;overflow:hidden;background:#111;
     cursor:grab;touch-action:none;border-radius:6px">
  <img id="img" src="data:__MIME__;base64,__DATA__" draggable="false"
       style="position:absolute;left:0;top:0;transform-origin:0 0;user-select:none">
  <div style="position:absolute;right:8px;top:8px;display:flex;gap:4px">
    <button id="out">&minus;</button><button id="in">+</button><button id="fit">Fit</button>
  </div>
  <div id="level" style="position:absolute;left:8px;bottom:6px;color:#ddd;font:12px sans-serif"></div>
</div>
<style>button{font:14px sans-serif;min-width:34px;padding:4px 8px;cursor:pointer}</style>
<script>
const view = document.getElementById("view"), img = document.getElementById("img");
const level = document.getElementById("level");
let scale = 1, fitScale = 1, x = 0, y = 0, drag = null;
function draw() {
  img.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
  level.textContent = Math.round(scale * 100) + "% (scroll to zoom, drag to move, double-click to fit)";
}
function fit() {
  if (!img.naturalWidth || !view.clientWidth) return;
  fitScale = Math.min(view.clientWidth / img.naturalWidth, view.clientHeight / img.naturalHeight);
  scale = fitScale;
  x = (view.clientWidth - img.naturalWidth * scale) / 2;
  y = (view.clientHeight - img.naturalHeight * scale) / 2;
  draw();
}
function zoomAt(factor, cx, cy) {
  const next = Math.min(Math.max(scale * factor, fitScale * 0.5), 8);
  x = cx - (cx - x) * next / scale;
  y = cy - (cy - y) * next / scale;
  scale = next;
  draw();
}
const centre = () => [view.clientWidth / 2, view.clientHeight / 2];
img.onload = fit;
img.decode().then(fit).catch(() => {});
window.addEventListener("resize", fit);
view.addEventListener("wheel", e => {
  e.preventDefault();
  const r = view.getBoundingClientRect();
  zoomAt(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - r.left, e.clientY - r.top);
}, {passive: false});
view.addEventListener("pointerdown", e => {
  if (e.target.tagName === "BUTTON") return;
  drag = [e.clientX - x, e.clientY - y];
  view.setPointerCapture(e.pointerId);
  view.style.cursor = "grabbing";
});
view.addEventListener("pointermove", e => { if (drag) { x = e.clientX - drag[0]; y = e.clientY - drag[1]; draw(); } });
view.addEventListener("pointerup", () => { drag = null; view.style.cursor = "grab"; });
view.addEventListener("dblclick", fit);
document.getElementById("in").onclick = () => zoomAt(1.5, ...centre());
document.getElementById("out").onclick = () => zoomAt(1 / 1.5, ...centre());
document.getElementById("fit").onclick = fit;
</script>
"""


@st.cache_data(max_entries=8, show_spinner=False)
def display_copy(data: bytes) -> tuple[str, str]:
    """Base64 image for the zoom viewer. The uploaded photo is shown from its own bytes; the
    10 MB heatmap PNGs are re-encoded to an in-memory JPEG so the viewer opens quickly.
    Nothing is written to disk."""
    if data.startswith(b"\xff\xd8"):  # JPEG
        return "image/jpeg", base64.b64encode(data).decode()
    if len(data) < 3_000_000:
        return "image/png", base64.b64encode(data).decode()
    buffer = io.BytesIO()
    with Image.open(io.BytesIO(data)) as image:
        image.convert("RGB").save(buffer, format="JPEG", quality=92)
    return "image/jpeg", base64.b64encode(buffer.getvalue()).decode()


@st.dialog("Zoom", width="large")
def zoom_dialog(image: bytes, title: str) -> None:
    st.caption(title)
    mime, data = display_copy(image)
    page = ZOOM_VIEWER.replace("__MIME__", mime).replace("__DATA__", data)  # base64 only, no user HTML
    if hasattr(st, "iframe"):  # newer Streamlit; components.html is deprecated there
        st.iframe(page, height=610)
    else:
        components.html(page, height=610)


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
        with st.spinner("Analyzing (about 1 min for a 12 MP photo, longer for larger ones)..."):
            report = analyze_image(image_path, folder / "output", learned=True)
        outputs = report["outputs"]
        # Keep only what the page shows, in memory, so the folder can be deleted below.
        st.session_state["result"] = {
            "key": upload_key,
            "report": report,
            "image": image_path.read_bytes(),
            "overlays": {key: Path(outputs[key]).read_bytes() for _, key, _ in HEATMAPS if outputs.get(key)},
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

# Heatmap picker and its explanation sit above the row, so the photo and heatmap start level.
heatmap_name = st.segmented_control("Heatmap", [name for name, _, _ in HEATMAPS], default="Learned",
                                    required=True, key="heatmap")
_, heatmap_key, explanation = next(h for h in HEATMAPS if h[0] == heatmap_name)
st.caption(explanation)

with st.container(horizontal=True, gap="medium"):
    with st.container(width=IMAGE_WIDTH):
        st.image(result["image"], caption="Uploaded photo", width="stretch")
        if st.button("Zoom photo", icon=":material/zoom_in:", width="stretch"):
            zoom_dialog(result["image"], "Uploaded photo")

    with st.container(width=IMAGE_WIDTH):
        if heatmap_key in result["overlays"]:
            st.image(result["overlays"][heatmap_key], caption=f"{heatmap_name} heatmap", width="stretch")
            if st.button(f"Zoom {heatmap_name.lower()} heatmap", icon=":material/zoom_in:", width="stretch"):
                zoom_dialog(result["overlays"][heatmap_key], f"{heatmap_name} heatmap ({heatmap_key})")
        else:
            st.info("Not produced for this photo.")

    with st.container(border=True):
        st.metric("Image score", f"{learned['image_score']:.3f}",
                  help="0 to 1. On native photos, 0.90 or more is a strong lead, not a verdict.")
        st.divider()
        provenance = report["provenance"]
        st.caption("Metadata verdict")
        st.markdown(f"**{VERDICTS.get(provenance['verdict'], provenance['verdict'])}**  \n"
                    f"`{provenance['verdict']}`")
        st.markdown("\n".join(f"- {finding}" for finding in provenance["findings"]) or "No findings.")
        st.caption("Metadata is corroboration only: it can be stripped or forged.")
        st.download_button("Download report.json", result["report_json"], file_name="report.json",
                           mime="application/json", icon=":material/download:")

st.divider()
regions_column, candidates_column = st.columns(2, gap="large")
with regions_column:
    st.markdown("#### Calibrated regions")
    st.caption(f"Probability at or above the calibrated threshold of {learned['region_threshold']:.3f}.")
    if learned["calibrated_regions"]:
        st.dataframe([{"region": f"L{n}", "bbox": str(r["bbox"]), "peak score": round(r["score"], 3),
                       "patches": r["patch_count"]} for n, r in enumerate(learned["calibrated_regions"], 1)],
                     hide_index=True, width="stretch")
    else:
        st.write("None above the calibrated threshold.")
with candidates_column:
    st.markdown("#### Ranked candidates")
    st.caption("Top 2% of this image: where to look, not whether it was edited.")
    st.dataframe([{"candidate": f"C{n}", "bbox": str(r["bbox"]), "patches": r["patch_count"]}
                  for n, r in enumerate(learned["ranked_candidates"], 1)], hide_index=True, width="stretch")

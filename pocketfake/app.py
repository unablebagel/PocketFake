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
from PIL import Image, ImageDraw

from pocketfake.pipeline import analyze_image
from pocketfake.visualization import OTHER_BOX, TOP_BOX

VERDICTS = {
    "declared_apple_clean_up": "The file declares an Apple Clean Up edit",
    "declared_generative_edit": "The file declares a generative AI edit",
    "undeclared_post_capture_render": "The file was rendered after capture, with no edit declaration",
    "no_provenance_markers": "No edit declaration found (this does not mean the photo is unedited)",
}

# Fixed display width in pixels, so a full photo and its heatmap fit on screen at a glance.
IMAGE_WIDTH = 380
LEADS = 8  # close-ups per box set under "Where to look" (the detector boxes at most 8 areas)


def where(bbox: list[int], width: int, height: int) -> str:
    """A box's position in words (thirds of the photo), e.g. 'top left' or 'centre'."""
    x = (bbox[0] + bbox[2]) / 2 / width
    y = (bbox[1] + bbox[3]) / 2 / height
    row = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "middle"
    column = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "centre"
    return "centre" if (row, column) == ("middle", "centre") else f"{row} {column}"


def size_of(bbox: list[int], width: int, height: int) -> str:
    share = 100 * (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / (width * height)
    return "under 0.1% of photo" if share < 0.05 else f"{share:.1f}% of photo"


def lead_closeups(photo: Image.Image, boxes: list[dict], prefix: str) -> list[dict]:
    """Close-ups of the boxes on the plain photo, in rank order, each outlined, with a label in words."""
    width, height = photo.size
    closeups = []
    for number, box in enumerate(boxes[:LEADS], start=1):
        x1, y1, x2, y2 = box["bbox"]
        margin = max(80, (x2 - x1) // 2, (y2 - y1) // 2)  # some surroundings, for context
        left, top = max(0, x1 - margin), max(0, y1 - margin)
        crop = photo.crop((left, top, min(width, x2 + margin), min(height, y2 + margin))).copy()
        line = max(3, max(crop.size) // 120)
        ImageDraw.Draw(crop).rectangle((x1 - left, y1 - top, x2 - left - 1, y2 - top - 1),
                                       outline=TOP_BOX if number == 1 else OTHER_BOX, width=line)
        crop.thumbnail((480, 480))
        buffer = io.BytesIO()
        crop.save(buffer, format="JPEG", quality=90)
        closeups.append({"image": buffer.getvalue(), "label": f"{number}. {prefix}{number}",
                         "where": where(box["bbox"], width, height),
                         "size": size_of(box["bbox"], width, height)})
    return closeups

HEATMAPS = [
    ("Learned", "learned_overlay",
     "Main evidence. A detector trained on real generative edits scores every small patch of the "
     "photo; red areas look most like a generative fill. Numbered boxes are ranked, most suspicious "
     "first: the yellow box 1 is where to look first. L boxes passed the calibrated threshold; C boxes "
     "are the most suspicious 2% of this photo. Switch between them with Boxes."),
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
        learned_report = report["learned"]
        with Image.open(outputs["analyzed_image"]) as analyzed:  # same orientation and size as the boxes
            photo_size = analyzed.size
            photo = analyzed.convert("RGB")
        closeups = {"L": lead_closeups(photo, learned_report["calibrated_regions"], "L"),
                    "C": lead_closeups(photo, learned_report["ranked_candidates"], "C")}
        # Keep only what the page shows, in memory, so the folder can be deleted below.
        st.session_state["result"] = {
            "photo_size": photo_size,
            "closeups": closeups,
            "key": upload_key,
            "report": report,
            "image": image_path.read_bytes(),
            "overlays": {key: Path(outputs[key]).read_bytes()
                         for key in [k for _, k, _ in HEATMAPS] + ["learned_candidates_overlay"] if outputs.get(key)},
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

# Which numbered boxes to show: calibrated regions (L) when there are any, or the ranked candidates (C).
BOX_SETS = {"L · calibrated regions": "L", "C · ranked candidates": "C"}
if learned["calibrated_regions"]:
    box_set = BOX_SETS[st.segmented_control(
        "Boxes", list(BOX_SETS), default="L · calibrated regions", required=True, key="boxes",
        help="L boxes passed the calibrated threshold. C boxes are the most suspicious 2% of this photo, "
             "which every photo has.")]
else:
    box_set = "C"
if heatmap_key == "learned_overlay" and box_set == "C" and "learned_candidates_overlay" in result["overlays"]:
    heatmap_key = "learned_candidates_overlay"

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
st.markdown("#### Where to look, in order")
kind = "calibrated region (L)" if box_set == "L" else "ranked candidate (C)"
st.caption(f"Every {kind} box from the learned heatmap, cut out of the photo, most suspicious first. "
           "Box 1 (yellow) is the top suspect. These are leads to check, not proof of an edit.")
closeups = result["closeups"][box_set]
if closeups:
    for start in range(0, len(closeups), 4):
        for column, closeup in zip(st.columns(4, gap="medium"), closeups[start:start + 4]):
            with column:
                st.image(closeup["image"], width="stretch")
                st.markdown(f"**{closeup['label']}** · {closeup['where']}  \n{closeup['size']}")
else:
    st.write("No suspicious areas were boxed in this photo.")

width, height = result["photo_size"]
regions_column, candidates_column = st.columns(2, gap="large")
with regions_column:
    st.markdown("#### Calibrated regions")
    st.caption(f"Probability at or above the calibrated threshold of {learned['region_threshold']:.3f}, "
               "which only 0.1% of patches in unedited photos reach. Ranked by peak score.")
    if learned["calibrated_regions"]:
        st.dataframe([{"rank": n, "box": f"L{n}", "where": where(r["bbox"], width, height),
                       "size": size_of(r["bbox"], width, height), "peak score": round(r["score"], 3),
                       "pixels (x1, y1, x2, y2)": str(r["bbox"])}
                      for n, r in enumerate(learned["calibrated_regions"], 1)], hide_index=True, width="stretch")
    else:
        st.write("None above the calibrated threshold, so the heatmap shows the ranked candidates instead.")
with candidates_column:
    st.markdown("#### Ranked candidates")
    st.caption("The most suspicious 2% of this photo, ranked. Every photo has them, so they show where "
               "to look, not whether it was edited.")
    st.dataframe([{"rank": n, "box": f"C{n}", "where": where(r["bbox"], width, height),
                   "size": size_of(r["bbox"], width, height), "pixels (x1, y1, x2, y2)": str(r["bbox"])}
                  for n, r in enumerate(learned["ranked_candidates"], 1)], hide_index=True, width="stretch")

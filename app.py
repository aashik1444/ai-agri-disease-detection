"""AI Based Agricultural Disease Detection and Severity Analysis: live demo.

Run locally:  streamlit run app.py
"""
import os
import time

import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Leaf Disease Detection and Severity Analysis", page_icon="🌿", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] { font-family: "Times New Roman", Times, serif; }
.block-container { padding-top: 3.2rem; max-width: 1200px; }
.card { border: 1px solid #d9dfd9; border-radius: 10px; padding: 14px 18px; background: #ffffff; margin-bottom: 12px; }
.badge-ok { background:#e5f4e4; color:#1e5a2b; border:1px solid #9cc7a0; padding:8px 14px; border-radius:8px; font-weight:600; }
.badge-unsure { background:#fff4dc; color:#7a4b00; border:1px solid #e3c27a; padding:8px 14px; border-radius:8px; font-weight:600; }
.small { color:#55605a; font-size:0.92rem; }
.big { font-size:1.6rem; font-weight:700; color:#1E3A2F; }
.label { color:#55605a; font-size:0.9rem; }
.sevbar { position:relative; height:22px; border-radius:6px; overflow:hidden; display:flex; margin:6px 0 2px 0; }
.sevbar div { height:100%; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained models (first time only)...")
def get_model(name):
    model = core.load_model(os.path.join(core.HERE, "models", core.MODELS[name]["file"]))
    return model, core.GradCAM(model)


# ---------------------------------------------------------------- header
st.markdown("<div class='big'>Leaf Disease Detection and Severity Analysis</div>", unsafe_allow_html=True)
st.markdown("<div class='small'>Final project demo · Department of Electrical and Electronics Engineering, NIT Calicut · "
            "MobileNetV2 (transfer learning, tuned by hyperparameter optimisation)</div>", unsafe_allow_html=True)

with st.expander("How to use", expanded=False):
    st.markdown("""
1. Choose the **model** and the **crop**, and whether to use **crop first** (Settings below).
2. Take a photo of **one leaf** (or upload one). Best results: leaf on a plain sheet of paper, photographed from directly above in daylight, filling most of the frame.
3. The app shows the **disease**, the model's **confidence**, whether it is **sure**, the **diseased area (severity)**, a **Grad-CAM heatmap** of where the model looked, and **advice** from published agricultural sources.
4. Download the **report card**, and see every photo of this session in the **history** table at the bottom.

*The model knows 13 classes of apple, potato, strawberry and tomato. It is a decision-support tool, not a replacement for the agricultural officer.*
""")

# ---------------------------------------------------------------- settings
st.markdown("#### Settings")
c1, c2, c3 = st.columns([1.4, 1, 1])
with c1:
    model_name = st.radio("Model", list(core.MODELS), index=0)
    st.caption(core.MODELS[model_name]["note"])
with c2:
    crop_first = st.toggle("Crop first", value=True,
                           help="The farmer chooses the crop; only that crop's classes are allowed and their probabilities are rescaled to add up to 100%.")
    if "crop" not in st.session_state:
        st.session_state.crop = "Tomato"
    crop = st.selectbox("Crop", core.CROPS, key="crop", disabled=not crop_first)
with c3:
    threshold = core.MODELS[model_name]["threshold"]
    st.metric("Confidence threshold", f"{threshold:.3f}")
    st.caption("Below this confidence the app says **Not sure** and refers the farmer to the officer. "
               "Chosen on held-out data in the project.")

# ---------------------------------------------------------------- input
st.markdown("#### Leaf photo")
tab_cam, tab_up, tab_sample = st.tabs(["📷 Take photo", "⬆️ Upload image", "🖼️ Sample images"])
# Each tab has its own "Analyse" button. The report is shown only for the photo that was analysed;
# if that photo is cleared or replaced, the report is hidden until Analyse is pressed again.
import hashlib


def _digest(data):
    return hashlib.md5(data).hexdigest()


def _sample_changed():
    name = st.session_state.get("sample", "(none)")
    for c in core.CROPS:
        if c.lower() in name.lower():
            st.session_state.crop = c


def analyse_button(src, data, name, key):
    if st.button("🔍 Analyse this photo", key=key, type="primary", disabled=data is None, width="stretch"):
        st.session_state.job_n = st.session_state.get("job_n", 0) + 1
        st.session_state.job = {"src": src, "digest": _digest(data), "bytes": data, "name": name, "n": st.session_state.job_n}


current = {}
with tab_cam:
    shot = st.camera_input("Point the camera at one leaf and press the button", key="cam")
    data = shot.getvalue() if shot is not None else None
    current["camera"] = data
    analyse_button("camera", data, "camera photo", "go_cam")
with tab_up:
    up = st.file_uploader("Choose a photo (on a phone this also offers 'Take Photo')", type=["jpg", "jpeg", "png", "webp"], key="upload")
    data = up.getvalue() if up is not None else None
    current["upload"] = data
    analyse_button("upload", data, up.name if up is not None else "", "go_up")
with tab_sample:
    sample_dir = os.path.join(core.HERE, "samples")
    samples = sorted(f for f in os.listdir(sample_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))) if os.path.isdir(sample_dir) else []
    pick = st.selectbox("Example images from the datasets (the crop is set automatically)", ["(none)"] + samples,
                        key="sample", on_change=_sample_changed)
    data = None
    if pick != "(none)":
        with open(os.path.join(sample_dir, pick), "rb") as fh:
            data = fh.read()
    current["sample"] = data
    analyse_button("sample", data, pick, "go_sample")

job = st.session_state.get("job")
if job is not None:
    now = current.get(job["src"])
    if now is None or _digest(now) != job["digest"]:  # the analysed photo was cleared or replaced
        st.session_state.job = job = None

if job is None:
    st.info("Take a photo, upload one or pick a sample, then press **Analyse this photo**.")
    st.stop()

img_bytes, src_name = job["bytes"], job["name"]
st.caption(f"Showing the report for: **{src_name}**")

# ---------------------------------------------------------------- analysis
t0 = time.time()
model, gradcam = get_model(model_name)
rgb = core.load_image(img_bytes)
x01 = core.model_input(rgb)
p_all = core.predict(model, x01)

free = core.decide(p_all, threshold)
cf = core.decide(core.restrict_to_crop(p_all, crop), threshold) if crop_first else None
final = cf if crop_first else free

small, leaf, lesion, pct = core.severity(rgb)
g = core.grade(pct)
sev_img = core.severity_overlay(small, leaf, lesion)
cam = gradcam(x01, core.CLASSES.index(final["cls"]))
cam_img = core.cam_overlay(small, cam)
advice, source = core.recommend(final["cls"], pct, final["not_sure"])
elapsed = time.time() - t0

# ---------------------------------------------------------------- results
st.markdown("#### Result")
if final["not_sure"]:
    st.markdown(f"<span class='badge-unsure'>NOT SURE ({final['conf'] * 100:.1f}% &lt; {threshold * 100:.1f}%): "
                f"show this leaf to the agricultural officer</span>", unsafe_allow_html=True)
else:
    st.markdown(f"<span class='badge-ok'>Confident answer ({final['conf'] * 100:.1f}% ≥ {threshold * 100:.1f}%)</span>",
                unsafe_allow_html=True)
st.write("")

def card(label, value, sub=""):
    return (f"<div class='card'><div class='label'>{label}</div><div style='font-size:1.35rem;font-weight:700;color:#1E3A2F'>{value}</div>"
            + (f"<div class='small'>{sub}</div>" if sub else "") + "</div>")


m1, m2, m3, m4 = st.columns([1, 1.6, 1, 1])
m1.markdown(card("Crop", crop if crop_first else core.crop_of(final["cls"]), "chosen by the farmer" if crop_first else "from the prediction"), unsafe_allow_html=True)
m2.markdown(card("Diagnosis", core.PRETTY[final["cls"]], f"runner-up: {core.PRETTY[final['runner_up']]} ({final['runner_conf'] * 100:.1f}%)"), unsafe_allow_html=True)
m3.markdown(card("Confidence", f"{final['conf'] * 100:.1f}%", f"threshold {threshold * 100:.1f}%"), unsafe_allow_html=True)
m4.markdown(card("Diseased area", f"{pct:.1f}%", f"grade: {g}"), unsafe_allow_html=True)

i1, i2, i3 = st.columns(3)
i1.image(rgb, caption=f"Input ({src_name})", width="stretch")
i2.image(sev_img, caption="Leaf outline (yellow) and diseased area (red)", width="stretch")
i3.image(cam_img, caption="Grad-CAM: where the model looked (red = most)", width="stretch")

# severity bar
cuts = [("Healthy-looking", 0, 2, "#9cc7a0"), ("Mild", 2, 10, "#e8d27a"), ("Moderate", 10, 25, "#e8a65a"), ("Severe", 25, 50, "#d0604a")]
segs = "".join(f"<div style='width:{(hi - lo) / 50 * 100}%;background:{col}' title='{nm}'></div>" for nm, lo, hi, col in cuts)
pos = min(pct, 50) / 50 * 100
st.markdown(f"""
<div class='card'><b>Severity:</b> {pct:.1f}% of the leaf is diseased → <b>{g}</b>
<div class='sevbar'>{segs}<span style='position:absolute;left:calc({pos}% - 2px);top:-2px;width:4px;height:26px;background:#1E3A2F'></span></div>
<div class='small'>0% · 2% · 10% · 25% · 50%+ &nbsp;&nbsp; Grades: Healthy-looking &lt; 2% ≤ Mild &lt; 10% ≤ Moderate &lt; 25% ≤ Severe</div>
</div>""", unsafe_allow_html=True)
if core.is_healthy(final["cls"]):
    st.caption("The model predicts a healthy leaf, so in the full system this severity would not be shown to the farmer; "
               "it is displayed here so you can see the measurement.")

st.markdown(f"<div class='card'><b>What to do</b><br>{advice}"
            + (f"<br><span class='small'>Source: {source}</span>" if source else "") + "</div>", unsafe_allow_html=True)

# with vs without crop first
st.markdown("#### With and without crop first")
rows = [{"Setting": "Without crop first (all 13 classes)", "Prediction": core.PRETTY[free["cls"]],
         "Confidence": f"{free['conf'] * 100:.1f}%", "Decision": "Not sure" if free["not_sure"] else "Answer"}]
if crop_first:
    rows.append({"Setting": f"With crop first ({crop})", "Prediction": core.PRETTY[cf["cls"]],
                 "Confidence": f"{cf['conf'] * 100:.1f}%", "Decision": "Not sure" if cf["not_sure"] else "Answer"})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# probabilities
st.markdown("#### Probability of each class")
probs = core.restrict_to_crop(p_all, crop) if crop_first else p_all
dfp = pd.DataFrame({"Class": [core.PRETTY[c] for c in core.CLASSES], "Probability": probs})
dfp = dfp[dfp["Probability"] > 0].sort_values("Probability", ascending=False)
st.dataframe(dfp, hide_index=True, width="stretch",
             column_config={"Probability": st.column_config.ProgressColumn("Probability", format="percent", min_value=0.0, max_value=1.0)})

with st.expander("What do these results mean?"):
    st.markdown(f"""
- **Diagnosis and confidence:** the model gives a probability for each class; the highest one is the diagnosis and its probability is the confidence.
- **Not sure rule:** if the confidence is below **{threshold:.3f}**, the app does not give a diagnosis and refers the farmer to the officer. This threshold was chosen on held-out data, not on the test set.
- **Crop first:** the farmer always knows the crop, so only that crop's classes are allowed. This removes wrong-crop mistakes.
- **Severity:** measured with image processing, not deep learning. GrabCut separates the leaf from the background; leaf pixels outside the healthy green colour range (in HSV) count as diseased. Severity = diseased pixels ÷ leaf pixels × 100%.
- **Grad-CAM:** a heatmap of the image regions that pushed the model towards its answer (from the last 7 × 7 convolutional layer).
- **Advice:** looked up from an action table built from ICAR-CPRI, TNAU and university extension sources; the model does not generate it.
""")

# report card
info = {"crop": crop if crop_first else core.crop_of(final["cls"]), "diagnosis": core.PRETTY[final["cls"]],
        "conf": final["conf"], "runner_up": core.PRETTY[final["runner_up"]], "runner_conf": final["runner_conf"],
        "severity": pct, "grade": g, "not_sure": final["not_sure"], "threshold": threshold,
        "model": model_name.split(" (")[0], "advice": advice, "source": source}
d1, d2 = st.columns(2)
d1.download_button("Download report card (PNG)", core.report_card(rgb, sev_img, cam_img, info, "png"),
                   file_name="leaf_report_card.png", mime="image/png", width="stretch")
d2.download_button("Download report card (PDF)", core.report_card(rgb, sev_img, cam_img, info, "pdf"),
                   file_name="leaf_report_card.pdf", mime="application/pdf", width="stretch")
st.caption(f"Analysis time: {elapsed:.1f} s")

# history
if "history" not in st.session_state:
    st.session_state.history = []
key = (job["n"], model_name, crop_first, crop)
if not st.session_state.history or st.session_state.history[-1]["_key"] != key:
    st.session_state.history.append({"_key": key, "#": len(st.session_state.history) + 1, "Image": src_name,
                                     "Model": model_name.split(" (")[0], "Crop first": crop if crop_first else "Off",
                                     "Prediction": core.PRETTY[final["cls"]], "Confidence %": round(final["conf"] * 100, 1),
                                     "Status": "Not sure" if final["not_sure"] else "Confident",
                                     "Severity %": round(pct, 1), "Grade": g})
st.markdown("#### Session history")
hist = pd.DataFrame(st.session_state.history).drop(columns="_key")
st.dataframe(hist, hide_index=True, width="stretch")
h1, h2 = st.columns(2)
h1.download_button("Download history (CSV)", hist.to_csv(index=False).encode(), file_name="session_history.csv",
                   mime="text/csv", width="stretch")
if h2.button("Clear history", width="stretch"):
    st.session_state.history = []
    st.rerun()

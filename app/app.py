import sys
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import infer

st.set_page_config(page_title="Brain MRI Analysis (Research Prototype)", layout="wide")
st.title("Brain Tumor MRI Analysis")
st.warning("Research prototype for clinical decision support only. It is NOT a medical diagnosis "
           "and must not replace review by a qualified radiologist.")
cls_path = st.sidebar.text_input("Classifier weights", str(ROOT / "models/cls_best.pt"))
seg_path = st.sidebar.text_input("Segmentation weights", str(ROOT / "models/seg_best.pt"))
show_seg = st.sidebar.checkbox("Show segmentation", True)


@st.cache_resource
def get_cls(p): return infer.load_cls(p)
@st.cache_resource
def get_seg(p): return infer.load_seg(p)


f = st.file_uploader("Upload a brain MRI slice (PNG / JPG)", type=["png", "jpg", "jpeg"])
if f:
    gray = np.array(Image.open(f).convert("L"))
    try:
        cm, cc = get_cls(cls_path)
    except Exception as e:
        st.error(f"Could not load classifier: {e}"); st.stop()
    r = infer.classify(cm, cc, gray)
    c1, c2, c3 = st.columns(3)
    c1.subheader("Uploaded scan"); c1.image(gray, use_container_width=True, clamp=True)
    c2.subheader("Grad-CAM (model focus)"); c2.image(r["cam"], use_container_width=True)
    c3.subheader("Tumor segmentation")
    if r["pred"] == "notumor":
        c3.info("No tumor predicted, so no region is highlighted.")
    elif show_seg:
        try:
            sm, sc = get_seg(seg_path)
            mask = infer.segment(sm, sc, gray)
            c3.image(infer.overlay_mask(gray, mask), use_container_width=True)
            c3.caption(f"Highlighted area: {int(mask.sum())} px")
        except Exception as e:
            c3.error(f"Segmentation unavailable: {e}")
    st.subheader(f"Prediction: {r['pred']}  (confidence {r['conf']:.1%})")
    if r["conf"] < 0.6:
        st.warning("Low confidence: treat this result with extra caution.")
    for name, prob in sorted(r["probs"].items(), key=lambda item: item[1], reverse=True):
        st.progress(prob, text=f"{name}: {prob:.1%}")

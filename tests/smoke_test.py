"""Smoke test: loads both weights, runs classify + Grad-CAM + segmentation on a few test images,
and checks that the Streamlit app starts without errors.
  python tests/smoke_test.py                                   # no dataset needed (synthetic image)
  python tests/smoke_test.py data/processed/kaggle_splits.csv  # real test images (needs the dataset on disk)"""
import sys
from pathlib import Path
import numpy as np, cv2, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import infer
from common import read_gray

cm, cc = infer.load_cls(ROOT / "models/cls_best.pt")
sm, sc = infer.load_seg(ROOT / "models/seg_best.pt")
if len(sys.argv) > 1:
    df = pd.read_csv(sys.argv[1]); df = df[df.split == "test"].groupby("label").head(3)
    items = [(r.label, read_gray(r.path)) for _, r in df.iterrows()]
else:  # synthetic head-like image: checks the code path only, NOT accuracy
    g = np.zeros((512, 512), np.uint8)
    cv2.ellipse(g, (256, 256), (180, 220), 0, 0, 360, 120, -1)
    cv2.circle(g, (200, 200), 40, 230, -1)
    items = [("synthetic", cv2.GaussianBlur(g, (7, 7), 0))]
ok = 0
for label, g in items:
    o = infer.classify(cm, cc, g)
    assert o["cam"].ndim == 3 and abs(sum(o["probs"].values()) - 1) < 1e-3
    if o["pred"] != "notumor":
        m = infer.segment(sm, sc, g); assert m.shape == g.shape; infer.overlay_mask(g, m)
    ok += o["pred"] == label
    print(f"{label:11s} -> {o['pred']:11s} conf {o['conf']:.2f}")
print("model code path OK" + (f", {ok}/{len(items)} correct" if len(sys.argv) > 1 else " (synthetic image, accuracy not checked)"))
try:
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    print("app starts without errors")
except ImportError:
    print("streamlit.testing not available; skipped app start check")

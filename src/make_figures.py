"""Prediction visualisations (class + Grad-CAM + segmentation). python src/make_figures.py"""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import read_gray
import infer

cm, cc = infer.load_cls("models/cls_best.pt")
sm, sc = infer.load_seg("models/seg_best.pt")
df = pd.read_csv("data/processed/kaggle_splits.csv"); df = df[df.split == "test"]
s = pd.concat([df[df.label == l].sample(2, random_state=3) for l in cc["classes"]])
fig, ax = plt.subplots(len(s), 3, figsize=(9, 3 * len(s)))
for i, (_, r) in enumerate(s.iterrows()):
    g = read_gray(r.path); c = infer.classify(cm, cc, g)
    ax[i, 0].imshow(g, cmap="gray"); ax[i, 0].set_title(f"true: {r.label}", fontsize=9)
    ax[i, 1].imshow(c["cam"]); ax[i, 1].set_title(f"pred: {c['pred']} ({c['conf']:.2f}) Grad-CAM", fontsize=9)
    if c["pred"] != "notumor":
        ax[i, 2].imshow(infer.overlay_mask(g, infer.segment(sm, sc, g))); ax[i, 2].set_title("segmentation", fontsize=9)
    else:
        ax[i, 2].text(0.5, 0.5, "no tumor predicted", ha="center"); ax[i, 2].set_title("segmentation", fontsize=9)
    for k in range(3): ax[i, k].axis("off")
plt.tight_layout(); plt.savefig("reports/figures/predictions.png", dpi=110); print("saved reports/figures/predictions.png")

"""Build comparison tables + pick best weights. python src/compare.py"""
import json, glob, shutil
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [json.load(open(f)) for f in glob.glob("reports/metrics/*.json")]
cls = pd.DataFrame([{"model": r["name"], "dataset": r["dataset"], "params_M": r["params_m"],
                     "accuracy": r["accuracy"], "precision": r["macro_precision"], "recall": r["macro_recall"],
                     "f1": r["macro_f1"], "auc": r["roc_auc"], "val_f1": r["val_f1"],
                     "train_s": r["train_time_s"]} for r in rows if r["type"] == "cls"])
seg = pd.DataFrame([{"model": r["name"], "dice": r["test_dice"], "iou": r["test_iou"], "val_dice": r["val_dice"],
                     "train_s": r["train_time_s"]} for r in rows if r["type"] == "seg"])


def md(df):
    df = df.round(4)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in df.values])


out = ["# Model comparison (test set)\n"]
if len(cls):
    cls = cls.sort_values(["dataset", "f1"], ascending=[True, False]); out += ["## Classification\n", md(cls), ""]
    ax = cls.set_index("model")[["accuracy", "precision", "recall", "f1"]].plot(kind="bar", figsize=(9, 4), ylim=(0.5, 1))
    plt.title("Classification comparison"); plt.tight_layout(); plt.savefig("reports/figures/cls_comparison.png", dpi=130)
    k = cls[cls.dataset == "kaggle"]
    if len(k):
        best = k.sort_values("val_f1", ascending=False).iloc[0].model
        shutil.copy(f"models/{best}.pt", "models/cls_best.pt"); out.append(f"Best classifier (by val F1): **{best}** -> models/cls_best.pt\n")
if len(seg):
    seg = seg.sort_values("dice", ascending=False); out += ["## Segmentation\n", md(seg), ""]
    best = seg.sort_values("val_dice", ascending=False).iloc[0].model
    shutil.copy(f"models/{best}.pt", "models/seg_best.pt"); out.append(f"Best segmenter (by val Dice): **{best}** -> models/seg_best.pt\n")
Path("reports/comparison.md").write_text("\n".join(out)); print("\n".join(out))

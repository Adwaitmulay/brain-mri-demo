"""EDA: python src/eda.py data/processed/kaggle_splits.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

csv = sys.argv[1]; name = Path(csv).stem.split("_")[0]
Path("reports/figures").mkdir(parents=True, exist_ok=True)
df = pd.read_csv(csv)
ct = df.groupby(["split", "label"]).size().unstack(); print(ct)
ct.plot(kind="bar", figsize=(7, 4), title=f"{name}: class balance per split")
plt.tight_layout(); plt.savefig(f"reports/figures/{name}_eda_balance.png", dpi=120); plt.close()
s = df.sample(min(400, len(df)), random_state=0)
sizes = [cv2.imread(p, 0).shape[::-1] for p in s.path]
print("image sizes (w,h) most common:", pd.Series(sizes).value_counts().head(5).to_dict())
means = pd.DataFrame(dict(label=s.label.values, mean=[cv2.imread(p, 0).mean() for p in s.path]))
plt.figure(figsize=(6, 4)); sns.boxplot(data=means, x="label", y="mean"); plt.title("Mean intensity by class")
plt.tight_layout(); plt.savefig(f"reports/figures/{name}_eda_intensity.png", dpi=120); plt.close()
labs = sorted(df.label.unique()); fig, ax = plt.subplots(len(labs), 5, figsize=(10, 2.1 * len(labs)))
for i, l in enumerate(labs):
    for j, p in enumerate(df[df.label == l].sample(5, random_state=1).path):
        ax[i, j].imshow(cv2.imread(p, 0), cmap="gray"); ax[i, j].axis("off")
    ax[i, 0].set_title(l, loc="left", fontsize=9)
plt.tight_layout(); plt.savefig(f"reports/figures/{name}_eda_samples.png", dpi=110)
print("saved EDA figures")

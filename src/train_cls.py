"""Train + evaluate a classifier.
python src/train_cls.py --csv data/processed/kaggle_splits.csv --arch resnet50 --epochs 15
"""
import argparse, json, time, copy
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             roc_auc_score, f1_score)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from tqdm import tqdm
from common import ClsDS, build_model

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--arch", default="resnet50")
ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--img", type=int, default=224)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--patience", type=int, default=5); ap.add_argument("--name", default=None)
a = ap.parse_args()

torch.manual_seed(42); np.random.seed(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
dataset = Path(a.csv).stem.split("_")[0]
name = a.name or f"{dataset}_{a.arch}"
for d in ["models", "reports/metrics", "reports/figures"]:
    Path(d).mkdir(parents=True, exist_ok=True)

df = pd.read_csv(a.csv)
classes = sorted(df.label.unique())
dls = {}
for s in ["train", "val", "test"]:
    sub = df[df.split == s]
    dls[s] = DataLoader(ClsDS(sub, classes, a.img, s == "train"), batch_size=a.bs, shuffle=s == "train",
                        num_workers=2, pin_memory=True, drop_last=s == "train")

model = build_model(a.arch, len(classes)).to(dev)
n_params = sum(p.numel() for p in model.parameters()) / 1e6
cnt = df[df.split == "train"].label.value_counts()
w = torch.tensor([len(df[df.split == "train"]) / (len(classes) * cnt[c]) for c in classes],
                 dtype=torch.float32, device=dev)
crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
lr = a.lr or (1e-3 if a.arch == "cnn" else 3e-4)
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


@torch.no_grad()
def predict(dl):
    model.eval(); P, Y = [], []
    for x, y in dl:
        with torch.autocast(device_type="cuda", enabled=use_amp):
            out = model(x.to(dev))
        P.append(torch.softmax(out.float(), 1).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


best_f1, best_state, bad, hist, t0 = -1, None, 0, [], time.time()
for ep in range(a.epochs):
    model.train(); tl = 0
    for x, y in tqdm(dls["train"], leave=False, desc=f"ep{ep+1}"):
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            loss = crit(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tl += loss.item() * len(y)
    sched.step()
    yv, pv = predict(dls["val"])
    vf1 = f1_score(yv, pv.argmax(1), average="macro"); vacc = accuracy_score(yv, pv.argmax(1))
    hist.append(dict(epoch=ep + 1, train_loss=tl / len(dls["train"].dataset), val_acc=vacc, val_f1=vf1))
    print(f"[{name}] ep{ep+1} loss {hist[-1]['train_loss']:.4f} val_acc {vacc:.4f} val_f1 {vf1:.4f}")
    if vf1 > best_f1:
        best_f1, bad = vf1, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience:
            print("early stop"); break

torch.save(dict(state=best_state, arch=a.arch, classes=classes, img=a.img), f"models/{name}.pt")
model.load_state_dict(best_state)
yt, pt = predict(dls["test"]); yp = pt.argmax(1)
pr, rc, f1, sup = precision_recall_fscore_support(yt, yp, labels=range(len(classes)), zero_division=0)
cm = confusion_matrix(yt, yp, labels=range(len(classes)))
try:
    auc = float(roc_auc_score(yt, pt, multi_class="ovr", average="macro"))
except Exception:
    auc = None
res = dict(type="cls", name=name, arch=a.arch, dataset=dataset, classes=classes, val_f1=best_f1,
           epochs_run=len(hist), train_time_s=round(time.time() - t0), params_m=round(n_params, 2),
           accuracy=float(accuracy_score(yt, yp)), macro_precision=float(pr.mean()),
           macro_recall=float(rc.mean()), macro_f1=float(f1.mean()), roc_auc=auc,
           per_class={c: dict(precision=float(pr[i]), recall=float(rc[i]), f1=float(f1[i]), support=int(sup[i]))
                      for i, c in enumerate(classes)},
           confusion_matrix=cm.tolist(), history=hist)
if "notumor" in classes:  # tumor-vs-no-tumor detection
    ni = classes.index("notumor"); true_t = yt != ni; pred_t = yp != ni
    res["detection"] = dict(sensitivity=float((pred_t & true_t).sum() / max(true_t.sum(), 1)),
                            specificity=float((~pred_t & ~true_t).sum() / max((~true_t).sum(), 1)),
                            accuracy=float((pred_t == true_t).mean()))
json.dump(res, open(f"reports/metrics/{name}.json", "w"), indent=1)
pd.DataFrame(dict(path=df[df.split == "test"].path.values, true=[classes[i] for i in yt],
                  pred=[classes[i] for i in yp], conf=pt.max(1))).to_csv(f"reports/metrics/{name}_preds.csv", index=False)
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{name} (acc {res['accuracy']:.3f})")
plt.tight_layout(); plt.savefig(f"reports/figures/{name}_confusion.png", dpi=130)
print(f"[{name}] TEST acc {res['accuracy']:.4f} macroF1 {res['macro_f1']:.4f} AUC {auc}")

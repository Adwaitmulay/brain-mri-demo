"""Train + evaluate a segmentation model (Figshare masks).
python src/train_seg.py --csv data/processed/figshare_splits.csv --arch Unet [--attn]
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from common import SegDS, make_seg, NORM

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--arch", default="Unet")
ap.add_argument("--encoder", default="resnet34"); ap.add_argument("--attn", action="store_true")
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--img", type=int, default=256)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--patience", type=int, default=6)
a = ap.parse_args()

torch.manual_seed(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"; use_amp = dev == "cuda"
name = f"seg_{a.arch}{'_scse' if a.attn else ''}_{a.encoder}"
for d in ["models", "reports/metrics", "reports/figures"]:
    Path(d).mkdir(parents=True, exist_ok=True)
df = pd.read_csv(a.csv)
dls = {s: DataLoader(SegDS(df[df.split == s], a.img, s == "train"), batch_size=a.bs, shuffle=s == "train",
                     num_workers=2, pin_memory=True, drop_last=s == "train") for s in ["train", "val", "test"]}
model = make_seg(a.arch, a.encoder, a.attn, True).to(dev)
dice_loss, bce = smp.losses.DiceLoss("binary"), nn.BCEWithLogitsLoss()
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


@torch.no_grad()
def evaluate(dl, keep=False):
    model.eval(); dices, ious, vis = [], [], []
    for x, y in dl:
        with torch.autocast(device_type="cuda", enabled=use_amp):
            out = model(x.to(dev))
        p = (torch.sigmoid(out.float()) > 0.5).float().cpu(); y = y.float()
        inter = (p * y).sum((1, 2, 3)); ps, ys = p.sum((1, 2, 3)), y.sum((1, 2, 3))
        dices += ((2 * inter + 1e-6) / (ps + ys + 1e-6)).tolist()
        ious += ((inter + 1e-6) / (ps + ys - inter + 1e-6)).tolist()
        if keep and len(vis) < 8:
            for i in range(min(len(x), 8 - len(vis))):
                vis.append((x[i], y[i, 0], p[i, 0]))
    return float(np.mean(dices)), float(np.mean(ious)), vis


best, best_state, bad, hist, t0 = -1, None, 0, [], time.time()
for ep in range(a.epochs):
    model.train(); tl = 0
    for x, y in tqdm(dls["train"], leave=False, desc=f"ep{ep+1}"):
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            out = model(x)
        loss = dice_loss(out.float(), y) + bce(out.float(), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item() * len(x)
    sched.step()
    vd, vi, _ = evaluate(dls["val"])
    hist.append(dict(epoch=ep + 1, train_loss=tl / len(dls["train"].dataset), val_dice=vd, val_iou=vi))
    print(f"[{name}] ep{ep+1} loss {hist[-1]['train_loss']:.4f} val_dice {vd:.4f} val_iou {vi:.4f}")
    if vd > best:
        best, bad = vd, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience:
            print("early stop"); break

torch.save(dict(state=best_state, arch=a.arch, encoder=a.encoder, attn=a.attn, img=a.img), f"models/{name}.pt")
model.load_state_dict(best_state)
td, ti, vis = evaluate(dls["test"], keep=True)
json.dump(dict(type="seg", name=name, arch=a.arch + ("+scSE" if a.attn else ""), encoder=a.encoder,
               val_dice=best, test_dice=td, test_iou=ti, epochs_run=len(hist),
               train_time_s=round(time.time() - t0), history=hist),
          open(f"reports/metrics/{name}.json", "w"), indent=1)
mean, std = np.array(NORM["mean"]), np.array(NORM["std"])
fig, ax = plt.subplots(3, len(vis), figsize=(2.2 * len(vis), 6.6))
for j, (x, gt, pr) in enumerate(vis):
    img = np.clip(x.permute(1, 2, 0).numpy() * std + mean, 0, 1)
    for r, (m, t) in enumerate([(None, "MRI"), (gt, "Ground truth"), (pr, "Prediction")]):
        ax[r, j].imshow(img)
        if m is not None:
            ax[r, j].imshow(np.ma.masked_where(m.numpy() == 0, m.numpy()), cmap="autumn", alpha=0.5)
        ax[r, j].axis("off")
        if j == 0: ax[r, j].set_title(t, loc="left", fontsize=9)
plt.tight_layout(); plt.savefig(f"reports/figures/{name}_examples.png", dpi=120)
print(f"[{name}] TEST dice {td:.4f} iou {ti:.4f}")

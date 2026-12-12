"""Build split CSVs.
  python src/prepare_data.py kaggle  --root <kaggle_dir>   -> data/processed/kaggle_splits.csv
  python src/prepare_data.py figshare --root <dir_with_mat> -> data/processed/figshare_splits.csv
Kaggle: no patient IDs -> near-duplicate slices are grouped and kept in ONE split (still optimistic).
Figshare: split by patient ID; script aborts if any patient is in 2 splits.
"""
import sys, glob, hashlib
from pathlib import Path
import numpy as np, pandas as pd, cv2
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path("data/processed"); OUT.mkdir(parents=True, exist_ok=True)
EXT = {".jpg", ".jpeg", ".png"}


def dhash(im, n=16):
    s = cv2.resize(im, (n + 1, n), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).flatten())  # 256-bit hash as 32 bytes


def groups_from_hashes(h, thr=8, max_group=15):
    """Group near-duplicates (hamming <= thr of 256 bits). Chained giant groups (> max_group)
    are artifacts, so they are dissolved back into single images."""
    arr = np.stack(h); n = len(arr); parent = list(range(n))
    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(n - 1):
        d = np.unpackbits(arr[i] ^ arr[i + 1:], axis=1).sum(1)
        for j in np.where(d <= thr)[0]:
            parent[f(i)] = f(i + 1 + int(j))
    g = np.array([f(i) for i in range(n)])
    sizes = pd.Series(g).value_counts()
    big = sizes[sizes > max_group].index
    print(f"near-dup groups: {len(sizes)}, largest {sizes.max()}, dissolved {len(big)} oversized")
    g = np.where(np.isin(g, big), np.arange(n) + n, g)
    return g


def split3(df, group_col, seed=42):
    """80/10/10 stratified by label, grouped."""
    sgk = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = np.zeros(len(df), int)
    for k, (_, te) in enumerate(sgk.split(df, df.label, df[group_col])):
        folds[te] = k
    df["split"] = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
    for a in ["train", "val", "test"]:
        for b in ["train", "val", "test"]:
            if a < b:
                assert not (set(df[df.split == a][group_col]) & set(df[df.split == b][group_col])), \
                    f"LEAK: {group_col} in {a} and {b}"
    return df


def kaggle(root):
    files = [p for p in Path(root).rglob("*") if p.suffix.lower() in EXT]
    rows, hashes = [], []
    for p in files:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        rows.append(dict(path=str(p), label=p.parent.name.lower(), md5=hashlib.md5(im.tobytes()).hexdigest()))
        hashes.append(dhash(im))
    df = pd.DataFrame(rows); n0 = len(df)
    bad = df.groupby("md5").label.nunique(); bad = bad[bad > 1].index
    keep = (~df.md5.isin(bad)) & (~df.md5.duplicated())  # drop exact dups + conflicting labels
    df = df[keep].reset_index(drop=True); hashes = [h for h, k in zip(hashes, keep) if k]
    df["group"] = groups_from_hashes(hashes)
    df = split3(df, "group").drop(columns=["md5"])
    print(f"kaggle: {n0} files -> {len(df)} after exact-duplicate removal")
    print(df.groupby(["split", "label"]).size().unstack())
    assert (df.split == "test").mean() > 0.05, "test split too small"
    df.to_csv(OUT / "kaggle_splits.csv", index=False)


def figshare(root):
    import h5py
    names = {1: "meningioma", 2: "glioma", 3: "pituitary"}
    img_dir, mk_dir = OUT / "figshare_img", OUT / "figshare_mask"
    img_dir.mkdir(exist_ok=True); mk_dir.mkdir(exist_ok=True)
    rows = []
    for f in sorted(glob.glob(str(Path(root) / "**/*.mat"), recursive=True)):
        with h5py.File(f, "r") as h:
            if "cjdata" not in h: continue  # skips cvind.mat
            d = h["cjdata"]
            im = np.array(d["image"]).T.astype(np.float32)
            mk = np.array(d["tumorMask"]).T.astype(np.uint8)
            lab = int(np.array(d["label"]).flatten()[0])
            pid = "".join(chr(int(c)) for c in np.array(d["PID"]).flatten())
        lo, hi = np.percentile(im, [0.5, 99.5])
        im8 = np.clip((im - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        st = Path(f).stem
        cv2.imwrite(str(img_dir / f"{st}.png"), im8); cv2.imwrite(str(mk_dir / f"{st}.png"), mk * 255)
        rows.append(dict(path=str(img_dir / f"{st}.png"), mask=str(mk_dir / f"{st}.png"),
                         label=names[lab], patient=pid))
    df = split3(pd.DataFrame(rows), "patient")
    print(f"figshare: {len(df)} slices, {df.patient.nunique()} patients; patient-level split OK")
    print(df.groupby(["split", "label"]).size().unstack())
    df.to_csv(OUT / "figshare_splits.csv", index=False)


if __name__ == "__main__":
    {"kaggle": kaggle, "figshare": figshare}[sys.argv[1]](sys.argv[sys.argv.index("--root") + 1])

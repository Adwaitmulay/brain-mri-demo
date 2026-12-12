# AI-Based Brain Tumor Detection and Classification (research prototype)

Classifies a brain MRI slice as glioma, meningioma, pituitary tumor or no tumor, outlines the tumor, and shows a Grad-CAM map of where the classifier looked.

**Research and decision-support demo only. Not a diagnosis and not a medical device.**

## Results at a glance (held-out test splits, one run, seed 42)
| Task | Best model | Test result |
|---|---|---|
| 4-class classification (704 images) | EfficientNet-B0 (4.0 M params) | accuracy 0.977, macro-F1 0.977, AUC 0.999 |
| Tumor vs no tumor | same model | sensitivity 0.989, specificity 0.989 |
| Tumor segmentation (303 slices) | U-Net, ResNet34 encoder | Dice 0.773, IoU 0.687 |

EfficientNet-B0 and ResNet50 (accuracy 0.976) are statistically tied. A from-scratch CNN reached 0.933.
**These numbers are probably optimistic**: the Kaggle set has no patient IDs and there is no independent test set. Grad-CAM often points outside the tumor, so the classifier may use shortcuts. Read `docs/02_performance_report.md` before quoting any number.

## Run the app
```
pip install -r requirements.txt
streamlit run app/app.py
```
Weights are included: `models/cls_best.pt` (classifier) and `models/seg_best.pt` (segmenter). Upload a PNG or JPG slice in the app.
Check the setup first with `python tests/smoke_test.py` (works without the dataset), or add `data/processed/kaggle_splits.csv` to test real images (needs the dataset on disk).

## Reproduce the training
1. Open `colab_train.ipynb` in Google Colab with a GPU runtime (T4 is enough). Upload this folder as `brain-tumor-ai.zip` first.
2. Run `pip install -r requirements.txt`, then the notebook cells in order. They download both datasets (Kaggle login needed), prepare the splits, run EDA, train 3 classifiers and 2 segmenters, compare them, make figures and export `results.zip`.
3. Total time about 1 hour on a T4.

## Layout
- `src/`: `prepare_data.py`, `eda.py`, `train_cls.py`, `train_seg.py`, `compare.py`, `infer.py`, `make_figures.py`, `common.py`
- `app/app.py`: Streamlit app
- `models/`: trained weights
- `reports/`: `comparison.md`, `metrics/` (JSON and per-image predictions), `figures/`
- `data/processed/`: the exact train/val/test split files used
- `docs/`: `01_dataset_licensing_report.md`, `02_performance_report.md`, `03_model_card.md`
- `tests/smoke_test.py`

## Data, leakage and licences
- Figshare (Cheng et al.): 3,064 slices from 233 patients, split by patient ID (checked in code). Used for segmentation.
- Kaggle Brain Tumor MRI (Nickparvar): 6,878 images after removing exact duplicates; near-duplicates kept in the same split. Used for classification.
- The Kaggle set already contains Figshare images, so the two sets are not independent.
- Licences are reported as CC BY 4.0 (Figshare) and CC0 (Kaggle) by secondary sources. **Confirm both on the dataset pages before submitting.** Quick check for Figshare:
  `import requests; print(requests.get("https://api.figshare.com/v2/articles/1512427").json()["license"])`
- Details and citations: `docs/01_dataset_licensing_report.md`.

## Limitations
No patient-level split for the Kaggle data, no external validation, possible shortcut learning, four labels only, 2D slices only, single run per model, no clinical validation. Full list in `docs/03_model_card.md`.

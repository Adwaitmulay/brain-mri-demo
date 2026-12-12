# Combined performance report

Research prototype. Not a medical device and not a diagnosis.
All numbers come from `reports/metrics/*.json` and `reports/comparison.md` (final run, seed 42).

## 1. Setup
| Item | Classification | Segmentation |
|---|---|---|
| Data | Kaggle Brain Tumor MRI, 6,878 images after de-duplication | Figshare (Cheng), 3,064 slices, 233 patients |
| Split | 80/10/10, grouped by near-duplicate group | 80/10/10, grouped by patient |
| Train / val / test | 5,463 / 711 / 704 | see `data/processed/figshare_splits.csv` (test = 303 slices) |
| Input | brain crop (threshold-based), 224x224 | full slice, 256x256 |
| Training | AdamW, cosine schedule, class-weighted loss with label smoothing 0.1, mixed precision, early stopping (patience 5) | AdamW (lr 3e-4), cosine schedule, early stopping (patience 6) |
| Augmentation | flip, small affine, brightness/contrast, elastic | flip, small affine, brightness/contrast |
| Model chosen by | validation macro-F1 | validation Dice |
| Hardware | Colab T4 GPU, 8-16 min per model | same |

The test set was not used for model selection or tuning (models were chosen on validation scores).

## 2. Classification (test set, 704 images)
| Model | Params (M) | Accuracy | Macro-F1 | ROC-AUC | Val F1 | Epochs |
|---|---|---|---|---|---|---|
| **EfficientNet-B0** (selected) | 4.01 | **0.9773** | **0.9772** | **0.9986** | **0.9887** | 12 |
| ResNet50 | 23.52 | 0.9759 | 0.9756 | 0.9967 | 0.9873 | 13 |
| Simple CNN (from scratch) | 1.17 | 0.9332 | 0.9319 | 0.9884 | 0.9498 | 23 |

95% bootstrap intervals for test accuracy (2,000 resamples): EfficientNet-B0 0.967 to 0.987, ResNet50 0.963 to 0.987, CNN 0.915 to 0.950.
**EfficientNet-B0 and ResNet50 are statistically tied** (a difference of 1 image out of 704). EfficientNet-B0 was selected because it had the higher validation F1 and is 6x smaller. The from-scratch CNN is clearly worse, which shows the benefit of ImageNet pre-training.

### Per-class results, EfficientNet-B0
| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| glioma | 0.983 | 0.961 | 0.972 | 178 |
| meningioma | 0.970 | 0.970 | 0.970 | 167 |
| notumor | 0.968 | 0.989 | 0.978 | 182 |
| pituitary | 0.989 | 0.989 | 0.989 | 177 |

Confusion matrix (rows = true, columns = predicted: glioma, meningioma, notumor, pituitary):
glioma [171, 3, 4, 0], meningioma [2, 162, 2, 1], notumor [1, 0, 180, 1], pituitary [0, 2, 0, 175].

### Tumor vs no tumor (detection, same models)
| Model | Sensitivity | Specificity | Accuracy |
|---|---|---|---|
| EfficientNet-B0 | 0.9885 (6 of 522 tumors called "no tumor") | 0.9890 | 0.9886 |
| ResNet50 | 0.9923 (4 of 522 missed) | 0.9945 | 0.9929 |
| CNN | 0.9732 | 0.9780 | 0.9744 |

For a screening-style use, missed tumors matter most. ResNet50 missed fewer (4 vs 6), but the difference is too small to separate the models. The most common single error type is glioma predicted as "no tumor" (4 cases) or as meningioma (3 cases).

## 3. Segmentation (Figshare test split, tumor slices only)
| Model | Test Dice | Test IoU | Val Dice | Epochs |
|---|---|---|---|---|
| **U-Net, ResNet34 encoder** (selected) | **0.773** | **0.687** | 0.785 | 20 |
| U-Net + scSE attention, ResNet34 | 0.727 | 0.640 | 0.778 | 12 |

Validation Dice was nearly equal (0.785 vs 0.778), but test Dice differs by 0.046. With a single run each, this gap may come from run-to-run variation and early stopping at epoch 12, so **the data do not prove that attention hurts**. The attention variant gave no benefit here.
A Dice of about 0.77 is moderate. Small or low-contrast tumors are the likely weak point (not measured per size here).

## 4. Explainability check (Grad-CAM, `reports/figures/predictions.png`)
Grad-CAM was produced for 8 test examples. The segmentation outlines look plausible on the visible tumors (visual check only, 6 examples). **Grad-CAM, however, often highlights regions outside the tumor**: the upper skull and frontal area in both glioma cases, the head edges in the second meningioma case, and the skull edge in both "no tumor" cases. Only 1 of 2 meningioma examples is clearly centred on the tumor, and the pituitary maps are broad.
This suggests the classifier partly uses cues other than the tumor itself. A likely cause is that the "no tumor" images come from a different source and look different (other MRI sequence, contrast, framing) than the tumor images. High accuracy therefore does not prove the model recognises tumors the way a radiologist would. This is a shortcut-learning risk, not confirmed by an experiment here.

## 5. Limitations (must be stated with the results)
1. **Optimistic estimates.** The Kaggle split is not patient-level (no patient IDs). Slices of one patient may appear in train and test.
2. **No independent test set.** The Kaggle set contains Figshare images, so results on the two sets are not independent. Nothing was tested on a separate hospital or scanner.
3. **Possible shortcut learning** (section 4). A test on external "no tumor" images from a matching sequence is needed before trusting the tumor/no-tumor result.
4. **Single run per model** (seed 42), no repeated runs. Differences below about 1.5 points between the two best classifiers are not meaningful.
5. **2D slices only**, one view each; no 3D context and no patient-level decision.
6. **Segmentation was trained on tumor slices only.** It will draw a region on any image the classifier calls a tumor, including wrong calls. The app hides it when "no tumor" is predicted.
7. **Narrow label set.** Only glioma, meningioma, pituitary and no tumor. Other findings (metastasis, stroke, cysts, normal variants) are not covered and will be forced into one of the four classes.
8. **Not clinically validated.** No radiologist review, no calibration study, no subgroup (age, sex, scanner) analysis.

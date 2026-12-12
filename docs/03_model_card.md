# Model card: brain MRI tumor classifier and segmenter (research prototype)

## Intended use
- **Intended:** coursework and research demonstration; showing how classification, tumor outlining and Grad-CAM can be combined in a decision-support style tool.
- **Not intended:** diagnosis, triage, treatment decisions, or any use on real patients. Every output needs review by a qualified radiologist. The app displays this warning.

## Models
| | Classifier | Segmenter |
|---|---|---|
| File | `models/cls_best.pt` | `models/seg_best.pt` |
| Architecture | EfficientNet-B0 (ImageNet pre-trained, 4.01 M params) | U-Net with ResNet34 encoder |
| Input | single 2D grayscale MRI slice, cropped to the head, resized to 224x224, replicated to 3 channels | single slice, 256x256 |
| Output | glioma / meningioma / notumor / pituitary with probabilities; Grad-CAM map | binary tumor mask (largest connected region kept) |
| Training data | Kaggle Brain Tumor MRI (6,878 images after de-duplication) | Figshare Cheng dataset (3,064 slices, 233 patients, T1 contrast-enhanced) |
| Selected by | validation macro-F1 (0.9887) | validation Dice (0.785) |

## Performance (held-out test split, single run, seed 42)
- Classifier: accuracy 0.977 (95% bootstrap CI 0.967 to 0.987), macro-F1 0.977, macro ROC-AUC 0.9986, on 704 images.
- Tumor vs no tumor: sensitivity 0.989, specificity 0.989 (6 of 522 tumor images called "no tumor").
- Segmenter: Dice 0.773, IoU 0.687 on 303 tumor slices from unseen patients.
- Full tables, per-class results and confusion matrices: `docs/02_performance_report.md`.

These figures are likely **optimistic** (see below). Do not quote them as clinical performance.

## Data
- Kaggle set (classification): pooled and re-split by this project; exact duplicates removed; near-duplicates kept in one split. No patient IDs, so no patient-level separation. It includes Figshare, SARTAJ and Br35H images.
- Figshare set (segmentation): split by patient, verified in code.
- Licences and citations: `docs/01_dataset_licensing_report.md`. Licence pages are not yet confirmed first-hand.

## Known limitations and risks
1. Possible leakage between train and test in the Kaggle set (same patient, different slices).
2. No external validation: no data from a different hospital, scanner or protocol.
3. Shortcut-learning risk: Grad-CAM often points outside the tumor (skull, head edges), and the "no tumor" images come from a different source than the tumor images. The model may partly separate the sources instead of recognising tumors.
4. Only four labels. Any other finding (metastasis, stroke, abscess, cyst, post-surgical change, artefacts) is forced into one of the four classes with possibly high confidence.
5. Single 2D slices; image quality, orientation and sequence (T1, T2, FLAIR) vary and were not controlled. The segmenter was trained on T1 contrast-enhanced slices only.
6. The segmenter always draws a region once a tumor is predicted, even when the classification is wrong.
7. Confidence values are not calibrated and no calibration study was done. The app flags confidence below 60%, but a high value is not a guarantee.
8. No analysis by age, sex, tumor size or scanner, so performance differences between groups are unknown.
9. Single training run per model; small differences between the two best classifiers are not significant.

## Ethical and safety notes
- The training data are public, de-identified research images. Do not upload identifiable patient data to the demo app.
- Errors in both directions have costs: a missed tumor can delay care, a false alarm causes distress. The model is not tuned for either.

## How to use
See `README.md`. Run `python tests/smoke_test.py` to check that the weights load and the app starts.

## Citation and contact
Cite the datasets listed in `docs/01_dataset_licensing_report.md`. Author and contact: add your name here.

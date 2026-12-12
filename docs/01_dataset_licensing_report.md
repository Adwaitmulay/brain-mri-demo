# Dataset research and licensing report

## Datasets

| Dataset | Use here | Size | Labels | Patient IDs | Licence (status) | Known issues |
|---|---|---|---|---|---|---|
| Figshare brain tumor dataset (Cheng et al., 2015/2017) | Segmentation (U-Net), patient-level split | 3,064 T1-CE slices, 233 patients | glioma, meningioma, pituitary + tumor masks | Yes | CC BY 4.0, reported by secondary sources; **not confirmed on the Figshare page itself** (see below) | No "no tumor" class; T1-CE only; one centre |
| Kaggle Brain Tumor MRI Dataset (Nickparvar) | 4-class classification | 7,200 files here (7,023 in the listing); 6,878 after exact-duplicate removal | glioma, meningioma, pituitary, notumor | No | CC0, reported by a secondary source (a Hugging Face dataset card); **not confirmed on the Kaggle page itself** | Merge of Figshare + SARTAJ + Br35H; creator removed SARTAJ glioma images as mislabelled; images of different sizes; near-duplicates; mixed MRI sequences |
| Br35H | Source of the "no tumor" images (only via the Kaggle set) | - | tumor / no tumor | No | Not checked | Not used directly |
| BraTS | Not used | - | 3D glioma segmentation | Yes | Registration and data use agreement | Out of scope for a 2D prototype |

## Licence verification status (be honest about this in the submission)
- **Figshare (Cheng):** CC BY 4.0 is stated by two secondary sources (a Hugging Face copy of the data and a GitHub README). The Figshare page text I could read showed a "Licence" heading but not its value. Open https://figshare.com/articles/dataset/brain_tumor_dataset/1512427 and read the licence box, or run the one-line check in the project README.
- **Kaggle (Nickparvar):** CC0 is stated by a Hugging Face dataset card that mirrors the Kaggle listing. The Kaggle page itself could not be opened. Open https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset and confirm the licence in the sidebar.
- **Even if the Kaggle set is CC0,** it contains Figshare images (CC BY 4.0, attribution required) and Br35H images (licence not checked). A CC0 label on the compilation does not remove the attribution duty for the Figshare images inside it. This project therefore cites Cheng et al. for both datasets.

## Required citations
- Cheng, J. (2017). *brain tumor dataset*. Figshare. https://doi.org/10.6084/m9.figshare.1512427
- Cheng, J. et al. (2015). Enhanced performance of brain tumor classification via tumor region augmentation and partition. *PLoS ONE* 10(10).
- Cheng, J. et al. (2016). Retrieval of brain tumors by adaptive spatial pooling and Fisher vector representation. *PLoS ONE* 11(6).
- Nickparvar, M. (2021). Brain Tumor MRI Dataset. Kaggle.

## Leakage handling (what the code actually does)
- **Figshare:** split by patient ID (80/10/10, stratified by tumor type). The script stops if any patient appears in two splits. Result: 233 patients, 3,064 slices, no patient overlap.
- **Kaggle:** no patient IDs exist. The original Training/Testing folders were pooled and re-split. Exact duplicates and images with conflicting labels were removed (7,200 -> 6,878). Near-duplicates are found with a 256-bit difference hash (Hamming distance <= 8) and kept in the same split. Three oversized chained groups (largest 19 images) were dissolved. This gave 6,051 groups for 6,878 images, and a test split of 704 images (10%).
- **This is not patient-level separation.** Slices of the same patient can still land in different splits if they look different enough, so the Kaggle numbers are probably optimistic.
- **No independent test set exists.** The Kaggle set contains Figshare images, so Kaggle results and Figshare results are not independent of each other.

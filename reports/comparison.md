# Model comparison (test set)

## Classification

| model | dataset | params_M | accuracy | precision | recall | f1 | auc | val_f1 | train_s |
|---|---|---|---|---|---|---|---|---|---|
| kaggle_efficientnet_b0 | kaggle | 4.01 | 0.9773 | 0.9773 | 0.9771 | 0.9772 | 0.9986 | 0.9887 | 511 |
| kaggle_resnet50 | kaggle | 23.52 | 0.9759 | 0.9758 | 0.9758 | 0.9756 | 0.9967 | 0.9873 | 550 |
| kaggle_cnn | kaggle | 1.17 | 0.9332 | 0.9331 | 0.9321 | 0.9319 | 0.9884 | 0.9498 | 931 |

Best classifier (by val F1): **kaggle_efficientnet_b0** -> models/cls_best.pt

## Segmentation

| model | dice | iou | val_dice | train_s |
|---|---|---|---|---|
| seg_Unet_resnet34 | 0.7732 | 0.6869 | 0.7847 | 502 |
| seg_Unet_scse_resnet34 | 0.7271 | 0.6404 | 0.7777 | 376 |

Best segmenter (by val Dice): **seg_Unet_resnet34** -> models/seg_best.pt

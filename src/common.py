import cv2, numpy as np, torch, torch.nn as nn, timm
from torch.utils.data import Dataset

NORM = dict(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


def read_gray(p):
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(p)
    return im


def to3(im):
    return np.stack([im] * 3, -1)


def crop_brain(im, pad=8):
    """Crop to the head/brain region by thresholding (classification only)."""
    blur = cv2.GaussianBlur(im, (5, 5), 0)
    _, m = cv2.threshold(blur, max(10, int(0.1 * blur.max())), 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return im
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if w * h < 0.2 * im.shape[0] * im.shape[1]:
        return im
    return im[max(0, y - pad): y + h + pad, max(0, x - pad): x + w + pad]


def cls_transforms(size, train):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    t = [A.Resize(size, size)]
    if train:
        t += [A.HorizontalFlip(p=0.5),
              A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.7),
              A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
              A.ElasticTransform(p=0.2)]
    return A.Compose(t + [A.Normalize(**NORM), ToTensorV2()])


def seg_transforms(size, train):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    t = [A.Resize(size, size)]
    if train:
        t += [A.HorizontalFlip(p=0.5),
              A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.7),
              A.RandomBrightnessContrast(0.2, 0.2, p=0.5)]
    return A.Compose(t + [A.Normalize(**NORM), ToTensorV2()])


class ClsDS(Dataset):
    def __init__(self, df, classes, size, train):
        self.p = df.path.tolist()
        self.y = [classes.index(l) for l in df.label]
        self.tf = cls_transforms(size, train)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        im = crop_brain(read_gray(self.p[i]))
        return self.tf(image=to3(im))["image"], self.y[i]


class SegDS(Dataset):
    def __init__(self, df, size, train):
        self.p, self.m = df.path.tolist(), df["mask"].tolist()
        self.tf = seg_transforms(size, train)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        im = read_gray(self.p[i])
        mk = (read_gray(self.m[i]) > 127).astype(np.uint8)
        o = self.tf(image=to3(im), mask=mk)
        return o["image"], o["mask"].unsqueeze(0).float()


class SimpleCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.features = nn.Sequential(blk(3, 32), nn.MaxPool2d(2), blk(32, 64), nn.MaxPool2d(2),
                                      blk(64, 128), nn.MaxPool2d(2), blk(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4),
                                  nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(arch, n_classes, pretrained=True):
    if arch == "cnn":
        return SimpleCNN(n_classes)
    return timm.create_model(arch, pretrained=pretrained, num_classes=n_classes, drop_rate=0.3)


def get_target_layer(arch, m):
    if arch == "cnn":
        return m.features[-1]
    if arch.startswith("resnet"):
        return m.layer4[-1]
    if arch.startswith("efficientnet"):
        return m.blocks[-1]
    if arch.startswith("densenet"):
        return m.features.norm5
    raise ValueError(f"no Grad-CAM layer for {arch}")


def make_seg(arch, encoder, attn, pretrained):
    import segmentation_models_pytorch as smp
    kw = {"decoder_attention_type": "scse"} if attn else {}
    return getattr(smp, arch)(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                              in_channels=3, classes=1, **kw)

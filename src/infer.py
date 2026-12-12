"""Inference helpers shared by the app and the figure script."""
import gc
import cv2, numpy as np, torch
torch.set_num_threads(1)

from common import build_model, get_target_layer, crop_brain, to3, make_seg, NORM

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_cls(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["arch"], len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state"])
    metadata = {k: ck[k] for k in ("arch", "classes", "img")}
    del ck
    gc.collect()
    return m.to(DEV).eval(), metadata


def load_seg(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = make_seg(ck["arch"], ck["encoder"], ck["attn"], False)
    m.load_state_dict(ck["state"])
    metadata = {k: ck[k] for k in ("arch", "encoder", "attn", "img")}
    del ck
    gc.collect()
    return m.to(DEV).eval(), metadata


def _tensor(im3, size):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    tf = A.Compose([A.Resize(size, size), A.Normalize(**NORM), ToTensorV2()])
    return tf(image=im3)["image"].unsqueeze(0)


def classify(model, ck, gray):
    crop, size = crop_brain(gray), ck["img"]
    x = _tensor(to3(crop), size).to(DEV)
    with torch.inference_mode():
        probs = torch.softmax(model(x), 1)[0].cpu().numpy()
    idx = int(probs.argmax())
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    with GradCAM(model=model, target_layers=[get_target_layer(ck["arch"], model)]) as cam:
        g = cam(input_tensor=x, targets=[ClassifierOutputTarget(idx)])[0]
    rgb = np.float32(to3(cv2.resize(crop, (size, size)))) / 255
    return dict(pred=ck["classes"][idx], conf=float(probs[idx]),
                probs=dict(zip(ck["classes"], map(float, probs))), cam=show_cam_on_image(rgb, g, use_rgb=True))


def segment(model, ck, gray, thr=0.5):
    x = _tensor(to3(gray), ck["img"]).to(DEV)
    with torch.inference_mode():
        p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    m = (cv2.resize(p, (gray.shape[1], gray.shape[0])) > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:  # keep the largest blob only
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return m


def overlay_mask(gray, mask):
    rgb = to3(gray).copy(); red = np.zeros_like(rgb); red[..., 0] = 255
    out = np.where(mask[..., None] > 0, (0.65 * rgb + 0.35 * red).astype(np.uint8), rgb)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), 1)
    return out

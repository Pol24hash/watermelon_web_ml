import numpy as np
from PIL import Image
import cv2
from skimage.feature import hog
from skimage.color import rgb2hsv

IMG_SIZE = (224, 224)

def gray_world_white_balance(rgb01: np.ndarray) -> np.ndarray:
    rgb01 = rgb01.astype(np.float32)
    mean = rgb01.reshape(-1, 3).mean(axis=0) + 1e-6
    gray = mean.mean()
    scale = gray / mean
    out = rgb01 * scale
    return np.clip(out, 0.0, 1.0)

def clahe_on_l_channel(rgb01: np.ndarray) -> np.ndarray:
    bgr = (rgb01[..., ::-1] * 255).astype(np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)

    lab2 = cv2.merge([l2, a, b])
    bgr2 = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    rgb2 = bgr2[..., ::-1].astype(np.float32) / 255.0
    return rgb2

def center_crop(rgb01: np.ndarray, frac: float = 0.85) -> np.ndarray:
    h, w, _ = rgb01.shape
    nh, nw = int(h * frac), int(w * frac)
    y0 = (h - nh) // 2
    x0 = (w - nw) // 2
    return rgb01[y0:y0+nh, x0:x0+nw]

def hsv_hist(rgb01: np.ndarray, bins=(12, 6, 6)) -> np.ndarray:
    hsv = rgb2hsv(rgb01)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hist, _ = np.histogramdd(
        np.stack([h.ravel(), s.ravel(), v.ravel()], axis=1),
        bins=bins,
        range=[(0, 1), (0, 1), (0, 1)]
    )
    hist = hist.astype(np.float32).ravel()
    hist /= (hist.sum() + 1e-8)
    return hist

def hog_feat(rgb01: np.ndarray) -> np.ndarray:
    gray = (0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]).astype(np.float32)
    feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
    )
    return feat.astype(np.float32)

def extract_features(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    rgb01 = np.asarray(img).astype(np.float32) / 255.0

    rgb01 = center_crop(rgb01, frac=0.85)
    rgb01 = gray_world_white_balance(rgb01)
    rgb01 = clahe_on_l_channel(rgb01)

    f_color = hsv_hist(rgb01)
    f_shape = hog_feat(rgb01)

    return np.concatenate([f_color, f_shape], axis=0)

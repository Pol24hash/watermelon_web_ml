from pathlib import Path
import numpy as np
import joblib

from sklearn.metrics import confusion_matrix

from backend.src.features import extract_features


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_split(split_dir: Path, class_to_idx: dict):
    X, y = [], []
    for cls, idx in class_to_idx.items():
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing folder: {cls_dir}")

        for p in cls_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                X.append(extract_features(str(p)))
                y.append(idx)

    if len(X) == 0:
        raise ValueError(f"No images found under: {split_dir}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

def compute_metrics_from_cm(tp, tn, fp, fn):
    # Thesis formulas are based on TP, TN, FP, FN. [file:211]
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    # F1 = 2PR/(P+R) (harmonic mean). [file:211]
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)

    return accuracy, precision, recall, f1

def interpret_score_percent(score_percent: float) -> str:
    # Table 3.8.7 performance score ranges. [file:211]
    if 90.00 <= score_percent <= 100.00:
        return "Excellent"
    if 80.00 <= score_percent <= 89.99:
        return "Good"
    if 70.00 <= score_percent <= 79.99:
        return "Fair"
    return "Poor"

def evaluate_model_on_val(model_path: Path, val_dir: Path, class_to_idx: dict):
    model = joblib.load(model_path)

    X_val, y_val = load_split(val_dir, class_to_idx)
    y_pred = model.predict(X_val)

    labels = [class_to_idx[c] for c in class_to_idx.keys()]
    cm = confusion_matrix(y_val, y_pred, labels=labels)

    if cm.shape != (2, 2):
        raise ValueError(f"Expected 2x2 confusion matrix, got {cm.shape}")

    # We assume positive class is index=1 (the second class in class_to_idx)
    tn, fp, fn, tp = cm.ravel()

    acc, prec, rec, f1 = compute_metrics_from_cm(tp, tn, fp, fn)

    return {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f1_percent": float(f1 * 100.0),
        "f1_interpretation": interpret_score_percent(f1 * 100.0),
    }
from pathlib import Path
import numpy as np
import joblib

from sklearn.metrics import confusion_matrix

from backend.src.features import extract_features

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_split(split_dir: Path, class_to_idx: dict):
    X, y = [], []
    for cls, idx in class_to_idx.items():
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing folder: {cls_dir}")

        for p in cls_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                X.append(extract_features(str(p)))
                y.append(idx)

    if len(X) == 0:
        raise ValueError(f"No images found under: {split_dir}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

def compute_metrics_from_cm(tp, tn, fp, fn):
    # Thesis formulas are based on TP, TN, FP, FN. [file:211]
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    # F1 = 2PR/(P+R) (harmonic mean). [file:211]
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)

    return accuracy, precision, recall, f1

def interpret_score_percent(score_percent: float) -> str:
    # Table 3.8.7 performance score ranges. [file:211]
    if 90.00 <= score_percent <= 100.00:
        return "Excellent"
    if 80.00 <= score_percent <= 89.99:
        return "Good"
    if 70.00 <= score_percent <= 79.99:
        return "Fair"
    return "Poor"

def evaluate_model_on_val(model_path: Path, val_dir: Path, class_to_idx: dict):
    model = joblib.load(model_path)

    X_val, y_val = load_split(val_dir, class_to_idx)
    y_pred = model.predict(X_val)

    labels = [class_to_idx[c] for c in class_to_idx.keys()]
    cm = confusion_matrix(y_val, y_pred, labels=labels)

    if cm.shape != (2, 2):
        raise ValueError(f"Expected 2x2 confusion matrix, got {cm.shape}")

    # We assume positive class is index=1 (the second class in class_to_idx)
    tn, fp, fn, tp = cm.ravel()

    acc, prec, rec, f1 = compute_metrics_from_cm(tp, tn, fp, fn)

    return {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f1_percent": float(f1 * 100.0),
        "f1_interpretation": interpret_score_percent(f1 * 100.0),
    }

import joblib
from pathlib import Path

from backend.src.features import extract_features


def _expected_feature_count(model) -> int | None:
    # Pipeline usually has scaler with n_features_in_
    try:
        if hasattr(model, "named_steps") and "scaler" in model.named_steps:
            return int(model.named_steps["scaler"].n_features_in_)
    except Exception:
        pass

    # Fallback: some estimators store n_features_in_
    try:
        if hasattr(model, "n_features_in_"):
            return int(model.n_features_in_)
    except Exception:
        pass

    return None

def predict_two_stage(image_path: str, stageA_model_path: Path, stageB_model_path: Path):
    if not stageA_model_path.exists():
        raise FileNotFoundError(f"Missing Stage A model: {stageA_model_path}")
    if not stageB_model_path.exists():
        raise FileNotFoundError(f"Missing Stage B model: {stageB_model_path}")

    x = extract_features(image_path).reshape(1, -1)

    stageA = joblib.load(stageA_model_path)
    expA = _expected_feature_count(stageA)
    if expA is not None and x.shape[1] != expA:
        raise ValueError(
            f"Stage A feature mismatch: model expects {expA} features but got {x.shape[1]}. "
            f"Delete old .joblib and retrain Stage A using the current features.py."
        )

    a_pred = int(stageA.predict(x)[0])  # 0 not, 1 watermelon
    a_prob = float(stageA.predict_proba(x)[0][a_pred]) if hasattr(stageA, "predict_proba") else None

    if a_pred == 0:
        return {
            "is_watermelon": False,
            "watermelon_confidence": a_prob,
            "ripeness": None,
            "ripeness_confidence": None,
        }

    stageB = joblib.load(stageB_model_path)
    expB = _expected_feature_count(stageB)
    if expB is not None and x.shape[1] != expB:
        raise ValueError(
            f"Stage B feature mismatch: model expects {expB} features but got {x.shape[1]}. "
            f"Delete old .joblib and retrain Stage B using the current features.py."
        )

    b_pred = int(stageB.predict(x)[0])  # 0 unripe, 1 ripe
    b_prob = float(stageB.predict_proba(x)[0][b_pred]) if hasattr(stageB, "predict_proba") else None

    return {
        "is_watermelon": True,
        "watermelon_confidence": a_prob,
        "ripeness": "ripe" if b_pred == 1 else "unripe",
        "ripeness_confidence": b_prob,
    }

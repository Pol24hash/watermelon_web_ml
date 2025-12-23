from pathlib import Path
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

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

def main():
    project_root = Path(__file__).resolve().parents[2]
    data_root = project_root / "data" / "stageA_watermelon_vs_not"
    out_dir = project_root / "backend" / "models" / "stageA_watermelon_vs_not"
    out_dir.mkdir(parents=True, exist_ok=True)

    class_to_idx = {"not_watermelon": 0, "watermelon": 1}
    X_train, y_train = load_split(data_root / "train", class_to_idx)
    X_val, y_val = load_split(data_root / "val", class_to_idx)

    search_spaces = {
        "svm": (
            SVC(probability=True, random_state=42, class_weight="balanced"),
            {"clf__kernel": ["rbf"], "clf__C": [0.5, 1, 5, 10, 20], "clf__gamma": ["scale", 0.01, 0.05, 0.1]}
        ),
        "rf": (
            RandomForestClassifier(random_state=42, class_weight="balanced"),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 10, 20], "clf__min_samples_split": [2, 5]}
        ),
        "knn": (
            KNeighborsClassifier(),
            {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]}
        )
    }

    for name, (estimator, grid) in search_spaces.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
        gs = GridSearchCV(pipe, param_grid=grid, cv=5, scoring="f1", n_jobs=-1)
        gs.fit(X_train, y_train)

        best = gs.best_estimator_
        pred = best.predict(X_val)

        print(f"\nStage A - {name} best params: {gs.best_params_}")
        print(f"Stage A - {name} accuracy: {accuracy_score(y_val, pred):.4f}")
        print(classification_report(y_val, pred, target_names=["not_watermelon", "watermelon"]))

        joblib.dump(best, out_dir / f"{name}.joblib")

if __name__ == "__main__":
    main()

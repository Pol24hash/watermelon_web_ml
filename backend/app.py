from flask import Flask, render_template, request, url_for, send_from_directory
from pathlib import Path
from werkzeug.utils import secure_filename

from backend import config
from backend.src.predict import predict_two_stage
from backend.src.metrics import evaluate_model_on_val

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_MODELS = {"rf", "knn", "svm"}

app = Flask(
    __name__,
    template_folder=str((config.PROJECT_ROOT / "frontend" / "templates").resolve()),
    static_folder=None
)

@app.get("/uploads/<path:filename>")
def uploads(filename):
    return send_from_directory(str(config.UPLOAD_DIR), filename)

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/predict")
def predict():
    # Always define these so result.html never crashes
    stageA_choice = request.form.get("stageA_model", "svm").lower()
    stageB_choice = request.form.get("stageB_model", "svm").lower()

    if "image" not in request.files:
        return render_template("result.html", error="No file field named 'image'.", result=None)

    f = request.files["image"]
    if not f or not f.filename:
        return render_template("result.html", error="No selected file.", result=None)

    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return render_template("result.html", error=f"Unsupported file type: {ext}", result=None)

    if stageA_choice not in ALLOWED_MODELS or stageB_choice not in ALLOWED_MODELS:
        return render_template("result.html", error="Invalid model selection.", result=None)

    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    filename = secure_filename(f.filename)
    save_path = config.UPLOAD_DIR / filename
    f.save(str(save_path))

    stageA_path = config.STAGEA_DIR / f"{stageA_choice}.joblib"
    stageB_path = config.STAGEB_DIR / f"{stageB_choice}.joblib"

    try:
        result = predict_two_stage(str(save_path), stageA_path, stageB_path)
        return render_template(
            "result.html",
            filename=filename,
            image_url=url_for("uploads", filename=filename),
            stageA_choice=stageA_choice,
            stageB_choice=stageB_choice,
            result=result,
            error=None
        )
    except Exception as e:
        return render_template(
            "result.html",
            filename=filename,
            image_url=url_for("uploads", filename=filename),
            stageA_choice=stageA_choice,
            stageB_choice=stageB_choice,
            result=None,
            error=str(e)
        )

@app.get("/metrics")
def metrics():
    stage = request.args.get("stage", "stageA")
    model_name = request.args.get("model", "svm").lower()

    if model_name not in ALLOWED_MODELS:
        return render_template("metrics.html", error="Invalid model.", stage=stage, model=model_name)

    if stage == "stageA":
        class_to_idx = {"not_watermelon": 0, "watermelon": 1}
        val_dir = config.PROJECT_ROOT / "data" / "stageA_watermelon_vs_not" / "val"
        model_path = config.STAGEA_DIR / f"{model_name}.joblib"
        title = "Stage A Metrics (Watermelon vs Not)"
    elif stage == "stageB":
        class_to_idx = {"unripe": 0, "ripe": 1}
        val_dir = config.PROJECT_ROOT / "data" / "stageB_ripe_vs_unripe" / "val"
        model_path = config.STAGEB_DIR / f"{model_name}.joblib"
        title = "Stage B Metrics (Ripe vs Unripe)"
    else:
        return render_template("metrics.html", error="Invalid stage.", stage=stage, model=model_name)

    try:
        stats = evaluate_model_on_val(model_path, val_dir, class_to_idx)
        return render_template("metrics.html", error=None, title=title, stage=stage, model=model_name, stats=stats)
    except Exception as e:
        return render_template("metrics.html", error=str(e), stage=stage, model=model_name)

if __name__ == "__main__":
    app.run(debug=True)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

UPLOAD_DIR = PROJECT_ROOT / "uploads"

MODEL_DIR = BASE_DIR / "models"
STAGEA_DIR = MODEL_DIR / "stageA_watermelon_vs_not"
STAGEB_DIR = MODEL_DIR / "stageB_ripe_vs_unripe"

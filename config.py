import base64
import os

# ---------------- PATH CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model folder paths
MODEL_PATHS = {
    "dataset_embeddings": os.path.join(BASE_DIR, "models", "dataset_embeddings.pkl"),
    "lda_model": os.path.join(BASE_DIR, "models", "lda_model.pkl"),
    "df_names_deep": os.path.join(BASE_DIR, "models", "df_names_deep.pkl"),
    "df_names_lda": os.path.join(BASE_DIR, "models", "df_names_lda.pkl"),
    "df_names_initial": os.path.join(BASE_DIR, "models", "df_names_initial.pkl"),
    "scaler": os.path.join(BASE_DIR, "models", "scaler.pkl")
}

# Data file (CSV)
FACIAL_CSV = os.path.join(BASE_DIR, "data", "facial_features_final.csv")

# Sample demo image (used in demo mode)
SAMPLE_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "sample_demo.jpg")

# Watermark emblem (optional)
WATERMARK_PATH = os.path.join(BASE_DIR, "assets", "img.png")

# ---------------- WATERMARK ENCODING ----------------
# If watermark image exists, convert it to base64 for embedding in HTML
if os.path.exists(WATERMARK_PATH):
    with open(WATERMARK_PATH, "rb") as f:
        WATERMARK_BASE64 = base64.b64encode(f.read()).decode()
else:
    WATERMARK_BASE64 = ""

"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

# LLM backend: "gemini" or "canned"
LLM_BACKEND: str = os.getenv("LLM", "gemini")

GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

MODEL_PATH: Path = BASE_DIR / "models" / "classifier.joblib"
VECTORIZER_PATH: Path = BASE_DIR / "models" / "vectorizer.joblib"
LABEL_ENCODER_PATH: Path = BASE_DIR / "models" / "label_encoder.joblib"

DATA_PATH: Path = BASE_DIR / "data" / "sample_resumes.csv"

UPLOAD_FOLDER: Path = BASE_DIR / "uploads"
OUTPUT_FOLDER: Path = BASE_DIR / "outputs"

MAX_CONTENT_LENGTH: int = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS: set[str] = {"pdf", "docx", "txt"}

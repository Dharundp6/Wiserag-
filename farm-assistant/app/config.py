"""
Configuration loaded from environment variables.
All defaults are safe for local development with stubs/canned fallbacks.
"""

import os


# ── Detector ──────────────────────────────────────────────────────────────────
# Set DETECTOR=yolo to enable real YOLO inference (requires YOLO_WEIGHTS).
# Defaults to "stub" so the app works without any heavy ML deps installed.
DETECTOR: str = os.getenv("DETECTOR", "stub").lower()

# Absolute or relative path to a YOLO .pt weights file.
YOLO_WEIGHTS: str = os.getenv("YOLO_WEIGHTS", "")

# ── Explainer ─────────────────────────────────────────────────────────────────
# Set EXPLAINER=canned to skip Ollama entirely and use offline canned responses.
EXPLAINER: str = os.getenv("EXPLAINER", "ollama").lower()

# Ollama base URL, e.g. http://localhost:11434
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Model tag to pull and use with Ollama
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

# Timeout (seconds) when calling Ollama's HTTP API
OLLAMA_TIMEOUT: int = int(os.getenv("OLLAMA_TIMEOUT", "30"))

# ── Server ────────────────────────────────────────────────────────────────────
APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT: int = int(os.getenv("APP_PORT", "8002"))

"""
Farm Assistant API

Entry point for the FastAPI application. Mounts the static UI at '/' and
exposes the detection, explanation, and combined analysis endpoints.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.detector import detect
from app.explainer import get_explainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Farm Assistant",
    description="Plant disease detection and plain-language explanations.",
    version="1.0.0",
)

# Mount static files. The directory is resolved relative to this file so the
# app works regardless of the working directory uvicorn is started from.
_STATIC_DIR = Path(__file__).parent.parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ── Pydantic models ───────────────────────────────────────────────────────────


class BoundingBoxOut(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    disease: str
    confidence: float
    source: str  # "yolo" | "stub"
    bbox: BoundingBoxOut | None = None


class DetectResponse(BaseModel):
    detections: list[DetectionOut]
    image_width: int
    image_height: int
    backend: str


class ExplainRequest(BaseModel):
    disease: str


class ExplainResponse(BaseModel):
    disease: str
    explanation: str


class AnalyzeResponse(BaseModel):
    detections: list[DetectionOut]
    image_width: int
    image_height: int
    backend: str
    # Explanation for the top-confidence detection
    primary_disease: str | None
    explanation: str | None


# ── Shared explainer instance (created once at startup) ───────────────────────

_explainer = get_explainer()


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    """Serve the upload UI from static/index.html."""
    index_path = _STATIC_DIR / "index.html"
    if not index_path.is_file():
        return HTMLResponse("<h1>Farm Assistant API</h1><p>Static UI not found.</p>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict:
    """Liveness probe — always returns 200 if the server is up."""
    return {"status": "ok"}


@app.post("/detect", response_model=DetectResponse)
async def detect_disease(image: UploadFile = File(...)) -> DetectResponse:
    """
    Detect plant disease in an uploaded leaf image.

    Accepts any common image format (JPEG, PNG, WEBP, …).
    Returns a list of detections with disease label, confidence, and source.
    """
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {image.content_type!r}. Upload an image.",
        )

    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = detect(raw)
    except Exception as exc:
        logger.exception("Detection failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return DetectResponse(
        detections=[
            DetectionOut(
                disease=d.disease,
                confidence=d.confidence,
                source=d.source,
                bbox=(
                    BoundingBoxOut(
                        x1=d.bbox.x1,
                        y1=d.bbox.y1,
                        x2=d.bbox.x2,
                        y2=d.bbox.y2,
                    )
                    if d.bbox
                    else None
                ),
            )
            for d in result.detections
        ],
        image_width=result.image_width,
        image_height=result.image_height,
        backend=result.backend,
    )


@app.post("/explain", response_model=ExplainResponse)
async def explain_disease(body: ExplainRequest) -> ExplainResponse:
    """
    Generate a plain-language explanation for a detected disease name.

    Accepts a JSON body: {"disease": "Tomato___Late_blight"}
    """
    disease = body.disease.strip()
    if not disease:
        raise HTTPException(status_code=400, detail="'disease' must not be empty.")

    try:
        explanation = _explainer.explain(disease)
    except Exception as exc:
        logger.exception("Explanation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ExplainResponse(disease=disease, explanation=explanation)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(image: UploadFile = File(...)) -> AnalyzeResponse:
    """
    Convenience endpoint: detect disease then explain the top result in one call.
    """
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {image.content_type!r}. Upload an image.",
        )

    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = detect(raw)
    except Exception as exc:
        logger.exception("Detection failed during analyze")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    primary_disease: str | None = None
    explanation: str | None = None

    if result.detections:
        # Pick the detection with the highest confidence score
        top = max(result.detections, key=lambda d: d.confidence)
        primary_disease = top.disease
        try:
            explanation = _explainer.explain(primary_disease)
        except Exception as exc:
            logger.warning("Explanation step failed: %s", exc)
            explanation = None

    return AnalyzeResponse(
        detections=[
            DetectionOut(
                disease=d.disease,
                confidence=d.confidence,
                source=d.source,
                bbox=(
                    BoundingBoxOut(
                        x1=d.bbox.x1,
                        y1=d.bbox.y1,
                        x2=d.bbox.x2,
                        y2=d.bbox.y2,
                    )
                    if d.bbox
                    else None
                ),
            )
            for d in result.detections
        ],
        image_width=result.image_width,
        image_height=result.image_height,
        backend=result.backend,
        primary_disease=primary_disease,
        explanation=explanation,
    )

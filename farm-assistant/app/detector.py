"""
Plant disease detector.

Two modes controlled by the DETECTOR env var (and YOLO_WEIGHTS):
  - "yolo"  — loads real Ultralytics YOLO weights from YOLO_WEIGHTS path.
  - "stub"  — returns a clearly labelled sample prediction; no ML deps needed.

The public surface is a single function: detect(image_bytes) -> DetectionResult.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import List

from PIL import Image

from app.config import DETECTOR, YOLO_WEIGHTS

logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Detection:
    disease: str
    confidence: float
    # Optional bounding box; None when using the stub or when the model
    # returns only a classification result (no localisation).
    bbox: BoundingBox | None = None
    source: str = "yolo"  # "yolo" | "stub"


@dataclass
class DetectionResult:
    detections: List[Detection] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0
    # Human-readable note about which backend produced this result.
    backend: str = ""


# ── Stub detector ─────────────────────────────────────────────────────────────

# A representative set of diseases from the PlantVillage dataset so the stub
# response is genuinely informative rather than lorem-ipsum.
_STUB_DISEASES = [
    "Tomato___Late_blight",
    "Potato___Early_blight",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Apple___Apple_scab",
]

_STUB_INDEX = 0  # cycles deterministically so tests are reproducible


def _stub_detect(image_bytes: bytes) -> DetectionResult:
    """Return a clearly labelled sample prediction — never claims a real model ran."""
    global _STUB_INDEX  # noqa: PLW0603

    img = Image.open(io.BytesIO(image_bytes))
    w, h = img.size

    disease = _STUB_DISEASES[_STUB_INDEX % len(_STUB_DISEASES)]
    _STUB_INDEX += 1

    detection = Detection(
        disease=disease,
        confidence=0.0,
        bbox=None,
        source="stub",
    )

    logger.info("Stub detector returning sample prediction: %s", disease)

    return DetectionResult(
        detections=[detection],
        image_width=w,
        image_height=h,
        backend=(
            "stub — no real model loaded. "
            "Set DETECTOR=yolo and provide YOLO_WEIGHTS to use a real model."
        ),
    )


# ── YOLO detector ─────────────────────────────────────────────────────────────


def _yolo_detect(image_bytes: bytes, weights_path: str) -> DetectionResult:
    """
    Run Ultralytics YOLO inference on image_bytes using the weights at
    weights_path.  Raises ImportError if ultralytics is not installed.
    """
    try:
        from ultralytics import YOLO  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "ultralytics is not installed. "
            "Install it with: pip install ultralytics"
        ) from exc

    import numpy as np

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_array = np.array(img)
    w, h = img.size

    model = _load_yolo_model(weights_path)
    results = model(img_array, verbose=False)

    detections: List[Detection] = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = (
                result.names[cls_id]
                if result.names and cls_id in result.names
                else str(cls_id)
            )
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                Detection(
                    disease=label,
                    confidence=round(conf, 4),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    source="yolo",
                )
            )

    logger.info("YOLO detected %d objects in image", len(detections))
    return DetectionResult(
        detections=detections,
        image_width=w,
        image_height=h,
        backend=f"yolo — weights: {weights_path}",
    )


# Cache the loaded model so repeated requests don't reload weights from disk.
_yolo_model_cache: dict = {}


def _load_yolo_model(weights_path: str):  # type: ignore[return]
    from ultralytics import YOLO  # type: ignore[import]

    if weights_path not in _yolo_model_cache:
        logger.info("Loading YOLO weights from: %s", weights_path)
        _yolo_model_cache[weights_path] = YOLO(weights_path)
    return _yolo_model_cache[weights_path]


# ── Public API ────────────────────────────────────────────────────────────────


def detect(image_bytes: bytes) -> DetectionResult:
    """
    Detect plant disease in image_bytes.

    Selects the backend according to DETECTOR / YOLO_WEIGHTS env vars:
      - If DETECTOR=yolo and YOLO_WEIGHTS points to an existing file → real YOLO.
      - Otherwise → stub (safe, no heavy deps, clearly labelled).
    """
    use_yolo = DETECTOR == "yolo" and bool(YOLO_WEIGHTS)

    if use_yolo:
        import os

        if not os.path.isfile(YOLO_WEIGHTS):
            logger.warning(
                "YOLO_WEIGHTS path '%s' does not exist — falling back to stub.",
                YOLO_WEIGHTS,
            )
            return _stub_detect(image_bytes)

        try:
            return _yolo_detect(image_bytes, YOLO_WEIGHTS)
        except ImportError as exc:
            logger.warning("YOLO import failed (%s) — falling back to stub.", exc)
            return _stub_detect(image_bytes)
    else:
        return _stub_detect(image_bytes)

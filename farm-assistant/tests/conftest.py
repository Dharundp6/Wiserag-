"""
Pytest configuration and shared fixtures.

Environment is set to stub/canned before any app module is imported so that
tests never attempt network calls or load heavy ML weights.
"""

import os

import pytest

# Force offline / lightweight backends before app modules load
os.environ.setdefault("DETECTOR", "stub")
os.environ.setdefault("EXPLAINER", "canned")


@pytest.fixture(scope="session")
def client():
    """FastAPI TestClient configured with stub detector and canned explainer."""
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def tiny_jpeg() -> bytes:
    """
    Return a minimal 1×1 white JPEG image as bytes.
    Created using only Pillow — no disk I/O, no network.
    """
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1, 1), color=(255, 255, 255)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def tiny_png() -> bytes:
    """Return a minimal 2×2 green PNG image as bytes."""
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (2, 2), color=(34, 197, 94)).save(buf, format="PNG")
    return buf.getvalue()

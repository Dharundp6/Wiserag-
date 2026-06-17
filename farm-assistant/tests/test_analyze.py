"""
Tests for the /analyze endpoint (combined detect + explain).
"""

from __future__ import annotations

import io

from PIL import Image


def make_jpeg(w: int = 8, h: int = 8) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(60, 120, 60)).save(buf, format="JPEG")
    return buf.getvalue()


class TestAnalyzeEndpoint:
    def test_analyze_200(self, client, tiny_jpeg):
        resp = client.post("/analyze", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")})
        assert resp.status_code == 200

    def test_analyze_response_fields(self, client, tiny_jpeg):
        data = client.post(
            "/analyze", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()

        assert "detections" in data
        assert "image_width" in data
        assert "image_height" in data
        assert "backend" in data
        assert "primary_disease" in data
        assert "explanation" in data

    def test_analyze_primary_disease_set(self, client, tiny_jpeg):
        data = client.post(
            "/analyze", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()

        assert data["primary_disease"] is not None
        assert isinstance(data["primary_disease"], str)

    def test_analyze_explanation_set(self, client, tiny_jpeg):
        data = client.post(
            "/analyze", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()

        assert data["explanation"] is not None
        assert len(data["explanation"]) > 10

    def test_analyze_non_image_rejected(self, client):
        resp = client.post(
            "/analyze",
            files={"image": ("doc.pdf", b"%PDF", "application/pdf")},
        )
        assert resp.status_code == 415

    def test_analyze_empty_rejected(self, client):
        resp = client.post(
            "/analyze",
            files={"image": ("empty.jpg", b"", "image/jpeg")},
        )
        assert resp.status_code == 400

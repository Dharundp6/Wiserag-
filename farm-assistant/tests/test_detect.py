"""
Tests for the /detect endpoint using the stub detector.

All tests run fully offline — no YOLO weights, no network, no GPU.
"""

from __future__ import annotations

import io

from PIL import Image


# ── Helpers ───────────────────────────────────────────────────────────────────


def make_jpeg(width: int = 10, height: int = 10) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(100, 150, 80)).save(buf, format="JPEG")
    return buf.getvalue()


# ── /detect endpoint tests ────────────────────────────────────────────────────


class TestDetectEndpoint:
    def test_detect_returns_200(self, client, tiny_jpeg):
        resp = client.post("/detect", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")})
        assert resp.status_code == 200

    def test_detect_response_shape(self, client, tiny_jpeg):
        data = client.post(
            "/detect", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()

        assert "detections" in data
        assert "image_width" in data
        assert "image_height" in data
        assert "backend" in data

    def test_stub_returns_at_least_one_detection(self, client, tiny_jpeg):
        data = client.post(
            "/detect", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()

        assert len(data["detections"]) >= 1

    def test_stub_detection_fields(self, client, tiny_jpeg):
        detection = client.post(
            "/detect", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()["detections"][0]

        assert "disease" in detection
        assert "confidence" in detection
        assert "source" in detection
        assert isinstance(detection["disease"], str) and detection["disease"]

    def test_stub_source_is_stub(self, client, tiny_jpeg):
        detection = client.post(
            "/detect", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()["detections"][0]

        assert detection["source"] == "stub"

    def test_stub_confidence_is_zero(self, client, tiny_jpeg):
        detection = client.post(
            "/detect", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()["detections"][0]

        # Stub always returns 0.0 to make it clear this is not real inference
        assert detection["confidence"] == 0.0

    def test_backend_mentions_stub(self, client, tiny_jpeg):
        data = client.post(
            "/detect", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
        ).json()

        assert "stub" in data["backend"].lower()

    def test_image_dimensions_match(self, client):
        """The reported dimensions should match the uploaded image."""
        img_bytes = make_jpeg(width=64, height=48)
        data = client.post(
            "/detect", files={"image": ("leaf.jpg", img_bytes, "image/jpeg")}
        ).json()

        assert data["image_width"] == 64
        assert data["image_height"] == 48

    def test_png_accepted(self, client, tiny_png):
        resp = client.post("/detect", files={"image": ("leaf.png", tiny_png, "image/png")})
        assert resp.status_code == 200

    def test_non_image_rejected(self, client):
        resp = client.post(
            "/detect",
            files={"image": ("notes.txt", b"hello world", "text/plain")},
        )
        assert resp.status_code == 415

    def test_empty_file_rejected(self, client):
        resp = client.post(
            "/detect",
            files={"image": ("empty.jpg", b"", "image/jpeg")},
        )
        assert resp.status_code == 400

    def test_stub_cycles_diseases(self, client, tiny_jpeg):
        """Multiple calls should cycle through different stub diseases."""
        diseases = set()
        for _ in range(6):
            data = client.post(
                "/detect", files={"image": ("leaf.jpg", tiny_jpeg, "image/jpeg")}
            ).json()
            diseases.add(data["detections"][0]["disease"])

        # After 6 calls we expect to have seen at least 2 different labels
        assert len(diseases) >= 2

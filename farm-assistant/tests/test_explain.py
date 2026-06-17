"""
Tests for the /explain endpoint using the canned explainer.

All tests run fully offline — no Ollama, no network.
"""

from __future__ import annotations

import pytest


# ── /explain endpoint tests ───────────────────────────────────────────────────


class TestExplainEndpoint:
    def test_explain_returns_200(self, client):
        resp = client.post("/explain", json={"disease": "Tomato___Late_blight"})
        assert resp.status_code == 200

    def test_explain_response_fields(self, client):
        data = client.post(
            "/explain", json={"disease": "Tomato___Late_blight"}
        ).json()

        assert "disease" in data
        assert "explanation" in data
        assert isinstance(data["explanation"], str)
        assert len(data["explanation"]) > 10

    def test_disease_echoed_back(self, client):
        disease = "Tomato___Late_blight"
        data = client.post("/explain", json={"disease": disease}).json()
        assert data["disease"] == disease

    def test_known_disease_has_specific_explanation(self, client):
        """Canned explainer should return a non-default response for known diseases."""
        data = client.post(
            "/explain", json={"disease": "Tomato___Late_blight"}
        ).json()
        # The canned explanation mentions the pathogen or fungal term
        assert "blight" in data["explanation"].lower() or "phytophthora" in data["explanation"].lower()

    def test_potato_late_blight(self, client):
        data = client.post(
            "/explain", json={"disease": "Potato___Late_blight"}
        ).json()
        assert len(data["explanation"]) > 20

    def test_corn_northern_leaf_blight(self, client):
        data = client.post(
            "/explain", json={"disease": "Corn_(maize)___Northern_Leaf_Blight"}
        ).json()
        assert len(data["explanation"]) > 20

    def test_healthy_plant(self, client):
        data = client.post("/explain", json={"disease": "Healthy"}).json()
        assert "explanation" in data
        assert len(data["explanation"]) > 10

    def test_unknown_disease_returns_generic(self, client):
        """Completely unknown disease should still return a sensible default."""
        data = client.post(
            "/explain", json={"disease": "XYZ___Unknown_Disease_2099"}
        ).json()
        assert "explanation" in data
        assert len(data["explanation"]) > 10

    def test_empty_disease_rejected(self, client):
        resp = client.post("/explain", json={"disease": ""})
        assert resp.status_code == 400

    def test_whitespace_only_rejected(self, client):
        resp = client.post("/explain", json={"disease": "   "})
        assert resp.status_code == 400

    def test_missing_disease_field_rejected(self, client):
        resp = client.post("/explain", json={})
        assert resp.status_code == 422  # FastAPI / Pydantic validation error


# ── CannedExplainer unit tests ────────────────────────────────────────────────


class TestCannedExplainer:
    @pytest.fixture(autouse=True)
    def explainer(self):
        from app.explainer import CannedExplainer

        self.exp = CannedExplainer()

    def test_exact_match(self):
        result = self.exp.explain("Tomato___Late_blight")
        assert "blight" in result.lower()

    def test_case_insensitive_match(self):
        result = self.exp.explain("TOMATO___LATE_BLIGHT")
        assert len(result) > 10

    def test_partial_match(self):
        result = self.exp.explain("apple scab fungus")
        assert len(result) > 10

    def test_fallback_for_unknown(self):
        result = self.exp.explain("completely_unknown_xyz_99999")
        # Should return the default string, not raise
        assert isinstance(result, str) and len(result) > 10

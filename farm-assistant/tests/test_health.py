"""
Tests for the /health endpoint and the UI root route.
"""


class TestHealth:
    def test_health_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_payload(self, client):
        data = client.get("/health").json()
        assert data.get("status") == "ok"


class TestRootUI:
    def test_root_returns_html(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

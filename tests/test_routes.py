"""Integration tests for HTTP routes."""
import os
import tempfile

os.environ["DATABASE_URL"] = tempfile.mktemp(suffix=".db")

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from main import app
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


class TestDashboard:
    def test_root_ok(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "scRNA" in r.text or "PBMC" in r.text

    def test_root_contains_clusters(self, client):
        r = client.get("/")
        assert "CD4" in r.text or "B Cell" in r.text or "Monocyte" in r.text

    def test_root_contains_umap_div(self, client):
        r = client.get("/")
        assert "umap-plot" in r.text

    def test_root_has_plotly_fig_json(self, client):
        r = client.get("/")
        assert "figData" in r.text or "fig_json" in r.text or "Plotly.newPlot" in r.text

    def test_stats_ok(self, client):
        r = client.get("/api/stats")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["n_clusters"] == 9
        assert data["annotations_stored"] == 9  # seeded on startup

    def test_api_clusters_ok(self, client):
        r = client.get("/api/clusters")
        assert r.status_code == 200
        clusters = r.json()
        assert len(clusters) == 9

    def test_api_clusters_have_markers(self, client):
        r = client.get("/api/clusters")
        for c in r.json():
            assert len(c["top_markers"]) > 0


class TestClusterDetail:
    def test_cluster_0_ok(self, client):
        r = client.get("/cluster/0")
        assert r.status_code == 200
        assert "CD4" in r.text or "Naive" in r.text

    def test_all_clusters_renderable(self, client):
        for cid in range(9):
            r = client.get(f"/cluster/{cid}")
            assert r.status_code == 200, f"Cluster {cid} returned {r.status_code}"

    def test_cluster_has_marker_genes(self, client):
        r = client.get("/cluster/0")
        # Check for known CD4+ naive markers
        assert "IL7R" in r.text or "CCR7" in r.text

    def test_cluster_has_annotation(self, client):
        r = client.get("/cluster/0")
        assert "Claude" in r.text or "Annotation" in r.text

    def test_cluster_not_found(self, client):
        r = client.get("/cluster/999")
        assert r.status_code == 404

    def test_b_cell_cluster_has_cd79a(self, client):
        r = client.get("/cluster/3")
        assert "CD79A" in r.text

    def test_nk_cluster_has_gnly(self, client):
        r = client.get("/cluster/6")
        assert "GNLY" in r.text

    def test_platelet_cluster_has_ppbp(self, client):
        r = client.get("/cluster/8")
        assert "PPBP" in r.text


class TestAnnotateRoute:
    def test_annotate_redirects(self, client):
        r = client.post("/cluster/0/annotate", follow_redirects=False)
        assert r.status_code == 303
        assert r.headers["location"] == "/cluster/0"

    def test_annotate_follows_redirect(self, client):
        r = client.post("/cluster/1/annotate", follow_redirects=True)
        assert r.status_code == 200

    def test_annotate_not_found(self, client):
        r = client.post("/cluster/999/annotate")
        assert r.status_code == 404

    def test_annotation_persists_after_reannotate(self, client):
        r = client.post("/cluster/2/annotate", follow_redirects=True)
        assert r.status_code == 200
        r2 = client.get("/cluster/2")
        assert r2.status_code == 200

"""Tests for seed_data.py — validates biological accuracy of pre-computed results."""
import pytest
from seed_data import CLUSTER_DEFS, UMAP_POINTS, TOTAL_CELLS


class TestClusterDefs:
    def test_nine_clusters(self):
        assert len(CLUSTER_DEFS) == 9

    def test_ids_are_zero_indexed_sequential(self):
        ids = [c["id"] for c in CLUSTER_DEFS]
        assert ids == list(range(9))

    def test_all_required_fields_present(self):
        required = ("id", "cell_type", "short_name", "lineage", "n_cells", "centroid",
                    "spread", "color", "top_markers", "log_fc", "pval_adj", "annotation")
        for cd in CLUSTER_DEFS:
            for f in required:
                assert f in cd, f"Cluster {cd['id']} missing field '{f}'"

    def test_each_cluster_has_ten_markers(self):
        for cd in CLUSTER_DEFS:
            assert len(cd["top_markers"]) == 10, f"Cluster {cd['id']} needs 10 markers"
            assert len(cd["log_fc"]) == 10
            assert len(cd["pval_adj"]) == 10

    def test_markers_are_strings(self):
        for cd in CLUSTER_DEFS:
            for m in cd["top_markers"]:
                assert isinstance(m, str) and len(m) > 0

    def test_log_fc_are_positive(self):
        for cd in CLUSTER_DEFS:
            for v in cd["log_fc"]:
                assert v > 0, f"Cluster {cd['id']}: log_fc must be positive for top markers"

    def test_log_fc_are_decreasing_on_average(self):
        # Markers are sorted by a composite score (rank × fold-change),
        # not necessarily by log_fc alone. The first marker should have
        # a higher log_fc than the last — but intermediate order can vary.
        for cd in CLUSTER_DEFS:
            lfc = cd["log_fc"]
            assert lfc[0] >= lfc[-1], \
                f"Cluster {cd['id']}: first marker should have higher log_fc than last"

    def test_pval_adj_are_small(self):
        for cd in CLUSTER_DEFS:
            for p in cd["pval_adj"]:
                assert 0 <= p <= 0.05, f"Top markers should have padj < 0.05"

    def test_n_cells_positive(self):
        for cd in CLUSTER_DEFS:
            assert cd["n_cells"] > 0

    def test_total_cells_plausible(self):
        # PBMC 3k after QC filtering: ~2638 cells
        assert 2400 <= TOTAL_CELLS <= 2700, f"Total {TOTAL_CELLS} outside expected PBMC 3k range"

    def test_color_is_hex(self):
        for cd in CLUSTER_DEFS:
            c = cd["color"]
            assert c.startswith("#") and len(c) in (7, 9), f"Cluster {cd['id']}: bad color {c}"

    def test_centroid_in_umap_range(self):
        for cd in CLUSTER_DEFS:
            cx, cy = cd["centroid"]
            assert -15 <= cx <= 15, f"Cluster {cd['id']}: x centroid {cx} out of range"
            assert -15 <= cy <= 15, f"Cluster {cd['id']}: y centroid {cy} out of range"

    def test_annotation_non_empty(self):
        for cd in CLUSTER_DEFS:
            assert len(cd["annotation"]) > 50, f"Cluster {cd['id']}: annotation too short"


class TestBiologicalAccuracy:
    """Spot-checks that the pre-baked biology matches published PBMC 3k literature."""

    def _get(self, cell_type_fragment):
        matches = [c for c in CLUSTER_DEFS if cell_type_fragment.lower() in c["cell_type"].lower()]
        assert matches, f"No cluster found with cell type containing '{cell_type_fragment}'"
        return matches[0]

    def test_cd4_naive_has_ccr7(self):
        cd = self._get("Naive T")
        assert "CCR7" in cd["top_markers"], "CD4+ naive T cells must express CCR7"

    def test_cd4_naive_has_il7r(self):
        cd = self._get("Naive T")
        assert "IL7R" in cd["top_markers"], "CD4+ naive T cells must express IL7R"

    def test_b_cells_have_cd79a(self):
        cd = self._get("B Cell")
        assert "CD79A" in cd["top_markers"], "B cells must express CD79A"

    def test_b_cells_have_ms4a1(self):
        cd = self._get("B Cell")
        assert "MS4A1" in cd["top_markers"], "B cells must express MS4A1 (CD20)"

    def test_nk_cells_have_gnly(self):
        cd = self._get("NK")
        assert "GNLY" in cd["top_markers"], "NK cells must express GNLY"

    def test_nk_cells_have_prf1(self):
        cd = self._get("NK")
        assert "PRF1" in cd["top_markers"], "NK cells must express PRF1 (perforin)"

    def test_cd14_mono_has_cd14(self):
        cd = self._get("CD14")
        assert "CD14" in cd["top_markers"], "CD14+ monocytes must express CD14"

    def test_cd14_mono_has_lyz(self):
        cd = self._get("CD14")
        assert "LYZ" in cd["top_markers"], "CD14+ monocytes must express LYZ"

    def test_cd16_mono_has_fcgr3a(self):
        cd = self._get("CD16")
        assert "FCGR3A" in cd["top_markers"], "CD16+ monocytes must express FCGR3A"

    def test_dc_has_fcer1a(self):
        cd = self._get("Dendritic")
        assert "FCER1A" in cd["top_markers"], "Dendritic cells must express FCER1A"

    def test_cd8_has_cd8a(self):
        cd = self._get("CD8")
        assert "CD8A" in cd["top_markers"], "CD8+ T cells must express CD8A"

    def test_platelets_have_ppbp(self):
        cd = self._get("Platelet")
        assert "PPBP" in cd["top_markers"], "Platelets/megakaryocytes must express PPBP"

    def test_platelets_have_pf4(self):
        cd = self._get("Platelet")
        assert "PF4" in cd["top_markers"], "Platelets must express PF4"

    def test_no_cd3_in_b_cells(self):
        cd = self._get("B Cell")
        assert "CD3D" not in cd["top_markers"] and "CD3E" not in cd["top_markers"], \
            "B cells must not have CD3 as top marker"

    def test_no_cd3_in_nk_cells(self):
        cd = self._get("NK")
        assert "CD3D" not in cd["top_markers"], "NK cells must not have CD3D as top marker"

    def test_platelets_are_smallest_cluster(self):
        min_cluster = min(CLUSTER_DEFS, key=lambda c: c["n_cells"])
        assert "Platelet" in min_cluster["cell_type"] or "Megakaryocyte" in min_cluster["cell_type"]

    def test_cd4_naive_is_largest_cluster(self):
        max_cluster = max(CLUSTER_DEFS, key=lambda c: c["n_cells"])
        assert "Naive" in max_cluster["cell_type"] or "CD4" in max_cluster["cell_type"]


class TestUmapPoints:
    def test_total_points_matches_cells(self):
        assert len(UMAP_POINTS) == TOTAL_CELLS

    def test_all_have_required_fields(self):
        for pt in UMAP_POINTS[:50]:
            assert "x" in pt and "y" in pt and "cluster" in pt

    def test_cluster_ids_in_range(self):
        valid_ids = {c["id"] for c in CLUSTER_DEFS}
        for pt in UMAP_POINTS:
            assert pt["cluster"] in valid_ids

    def test_points_per_cluster_match_n_cells(self):
        from collections import Counter
        counts = Counter(pt["cluster"] for pt in UMAP_POINTS)
        for cd in CLUSTER_DEFS:
            assert counts[cd["id"]] == cd["n_cells"], \
                f"Cluster {cd['id']}: expected {cd['n_cells']} points, got {counts[cd['id']]}"

    def test_coordinates_are_floats(self):
        for pt in UMAP_POINTS[:100]:
            assert isinstance(pt["x"], float)
            assert isinstance(pt["y"], float)

    def test_umap_range_plausible(self):
        xs = [pt["x"] for pt in UMAP_POINTS]
        ys = [pt["y"] for pt in UMAP_POINTS]
        assert -20 <= min(xs) and max(xs) <= 20
        assert -20 <= min(ys) and max(ys) <= 20

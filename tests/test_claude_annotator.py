"""Tests for claude_annotator.py — Claude calls are mocked."""
import json
import pytest
from unittest.mock import patch, MagicMock
from claude_annotator import annotate_cluster, AnnotationError, _extract_cell_type


DEMO_ANN = (
    "**CD4+ Naive T Cells**. IL7R marks naive T cell survival. "
    "CCR7 is lymph node homing receptor. TCF7 is a Wnt transcription factor."
)


class TestDemoMode:
    def test_returns_pre_baked_annotation(self):
        cell_type, ann = annotate_cluster(
            cluster_id=0,
            top_markers=["IL7R", "CCR7"],
            log_fc=[2.4, 2.1],
            pval_adj=[1e-100, 1e-80],
            demo_mode=True,
            demo_annotation=DEMO_ANN,
        )
        assert ann == DEMO_ANN

    def test_does_not_call_claude_in_demo(self):
        with patch("claude_annotator.anthropic.Anthropic") as mock_cls:
            annotate_cluster(
                cluster_id=0,
                top_markers=["IL7R"],
                log_fc=[2.4],
                pval_adj=[1e-100],
                demo_mode=True,
                demo_annotation=DEMO_ANN,
            )
        mock_cls.assert_not_called()

    def test_extracts_cell_type_from_demo_annotation(self):
        cell_type, _ = annotate_cluster(
            cluster_id=0,
            top_markers=["IL7R"],
            log_fc=[2.4],
            pval_adj=[1e-100],
            demo_mode=True,
            demo_annotation=DEMO_ANN,
        )
        assert "CD4" in cell_type or "Naive" in cell_type or "T Cell" in cell_type


class TestLiveMode:
    def _mock_client(self, text):
        mock_msg = MagicMock()
        mock_msg.content = [MagicMock(text=text)]
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_msg
        return mock_client

    def test_valid_annotation_returned(self):
        resp = "**CD4+ Naive T Cells**. IL7R marks T cell survival. CCR7 is the lymph node receptor."
        with patch("claude_annotator.anthropic.Anthropic", return_value=self._mock_client(resp)):
            cell_type, ann = annotate_cluster(
                cluster_id=0,
                top_markers=["IL7R", "CCR7"],
                log_fc=[2.4, 2.1],
                pval_adj=[1e-100, 1e-80],
                demo_mode=False,
            )
        assert "CD4" in cell_type or "Naive" in cell_type
        assert len(ann) > 10

    def test_api_exception_raises_annotation_error(self):
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("API down")
        with patch("claude_annotator.anthropic.Anthropic", return_value=mock_client):
            with pytest.raises(AnnotationError):
                annotate_cluster(
                    cluster_id=0,
                    top_markers=["IL7R"],
                    log_fc=[2.4],
                    pval_adj=[1e-100],
                    demo_mode=False,
                )

    def test_no_demo_annotation_calls_claude(self):
        resp = "**B Cells**. CD79A is the BCR signaling component."
        mock_client = self._mock_client(resp)
        with patch("claude_annotator.anthropic.Anthropic", return_value=mock_client):
            annotate_cluster(
                cluster_id=3,
                top_markers=["CD79A", "MS4A1"],
                log_fc=[5.3, 4.7],
                pval_adj=[1e-300, 1e-270],
                demo_mode=False,
            )
        mock_client.messages.create.assert_called_once()


class TestExtractCellType:
    def test_bold_format(self):
        result = _extract_cell_type("**CD4+ Naive T Cells**. Some explanation.")
        assert result == "CD4+ Naive T Cells"

    def test_plain_first_sentence(self):
        result = _extract_cell_type("NK Cells. These markers indicate natural killer cells.")
        assert result == "NK Cells"

    def test_empty_string_truncation(self):
        result = _extract_cell_type("x" * 100)
        assert len(result) <= 50

    def test_no_double_asterisks(self):
        result = _extract_cell_type("B Cells")
        assert "**" not in result

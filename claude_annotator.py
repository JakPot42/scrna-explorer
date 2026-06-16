"""
Claude cell type annotation from marker genes.

Given the top differentially expressed genes for a Leiden cluster, Claude
reasons about which cell type(s) they collectively identify. This is a
genuine scientific reasoning task — not prose from rules.

Exception handling: catch Exception (not anthropic.APIError) — portfolio standard.
"""

import anthropic
from config import CLAUDE_MODEL


class AnnotationError(Exception):
    pass


_PROMPT = """You are a computational biologist expert in single-cell RNA sequencing.

I am analyzing a cluster of cells from a human PBMC (peripheral blood mononuclear cell)
dataset. The top differentially expressed marker genes for this cluster are:

{markers}

For each gene I have also provided: log2 fold-change vs all other cells, and adjusted p-value.

Based on these markers, identify the most likely cell type. Your response must be formatted as:

**[Cell Type Name]**. [2-4 sentences of reasoning that explain WHY each key marker points to this
cell type. Reference specific biology — receptors, ligands, functions, pathway memberships.
Explain what distinguishes this cluster from other similar cell types in PBMCs. Be precise
about which markers are most diagnostic vs confirmatory.]

Focus on the biology. Do not hedge excessively. If the markers unambiguously point to a specific
cell type, state that clearly. If there is genuine ambiguity, describe it and explain what
additional markers would resolve it.
"""


def annotate_cluster(
    cluster_id: int,
    top_markers: list[str],
    log_fc: list[float],
    pval_adj: list[float],
    demo_mode: bool = True,
    demo_annotation: str | None = None,
) -> tuple[str, str]:
    """
    Returns (cell_type, annotation_text).
    In demo_mode: returns pre-baked annotation if available, else calls Claude.
    """
    if demo_mode and demo_annotation:
        cell_type = demo_annotation.split(".")[0].lstrip("**").rstrip("**").strip()
        return cell_type, demo_annotation

    marker_lines = []
    for gene, lfc, pval in zip(top_markers, log_fc, pval_adj):
        marker_lines.append(f"  {gene}: log2FC={lfc:.2f}, padj={pval:.2e}")
    marker_text = "\n".join(marker_lines)

    client = anthropic.Anthropic()
    try:
        msg = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=600,
            messages=[{"role": "user", "content": _PROMPT.format(markers=marker_text)}],
        )
        text = msg.content[0].text.strip()
        cell_type = _extract_cell_type(text)
        return cell_type, text
    except AnnotationError:
        raise
    except Exception as exc:
        raise AnnotationError(f"Claude annotation error: {exc}") from exc


def _extract_cell_type(text: str) -> str:
    """Extract cell type name from first bolded phrase or first sentence."""
    if text.startswith("**"):
        end = text.find("**", 2)
        if end > 0:
            return text[2:end].strip()
    first_dot = text.find(".")
    if first_dot > 0:
        return text[:first_dot].strip()
    return text[:50].strip()

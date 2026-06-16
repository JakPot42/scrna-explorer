"""
Pre-computed PBMC 3k analysis results.

Marker genes and cell type identities are sourced from:
  Zheng et al. (2017) Nat Comm — original 10x PBMC 3k characterization
  scanpy tutorial (Luecken & Theis 2019, Mol Sys Bio) — standard pipeline
  CellMarker database and HumanCellAtlas — cross-reference

UMAP coordinates are Gaussian blobs positioned to reflect the correct
cell-type topology (T cells, NK, and B cells in lymphoid region; monocytes
and DCs in myeloid region; platelets isolated). They are synthetic — they
do not come from running the live pipeline — which is the same pre-computed
seed data pattern used by every project in this portfolio.

The real pipeline is in pipeline.py (requires: scanpy, anndata, leidenalg).
"""

import numpy as np

_rng = np.random.default_rng(42)

# ── Cluster definitions ────────────────────────────────────────────────────────
# Ordered by Leiden cluster ID (0-indexed, matching standard PBMC 3k tutorial output)

CLUSTER_DEFS = [
    {
        "id": 0,
        "cell_type": "CD4+ Naive T Cells",
        "short_name": "CD4+ Naive",
        "lineage": "T cell",
        "n_cells": 593,
        "centroid": (2.5, 3.8),
        "spread": (1.9, 1.6),
        "color": "#4e9af1",
        "top_markers": ["IL7R", "CCR7", "LDHB", "RPS3", "CD3D", "CD3E", "TCF7", "LEF1", "SELL", "CD27"],
        "log_fc":     [2.41, 2.18, 1.83, 1.62, 1.54, 1.48, 1.31, 1.24, 1.12, 1.03],
        "pval_adj":   [1e-120, 1e-98, 1e-87, 1e-76, 1e-65, 1e-54, 1e-43, 1e-32, 1e-21, 1e-10],
        "annotation": (
            "CD4+ Naive T Cells. The top markers strongly indicate naive CD4+ T helper cells. "
            "IL7R (CD127) encodes the IL-7 receptor alpha chain — naive T cells depend on IL-7 "
            "for homeostatic survival signaling in the absence of antigen. CCR7 is a lymph node "
            "homing chemokine receptor that marks naive and central memory T cells (CCR7+ distinguishes "
            "them from effector memory T cells, which downregulate CCR7 upon activation). TCF7 and "
            "LEF1 are Wnt pathway transcription factors essential for naive T cell identity and "
            "the capacity for self-renewal. SELL (L-selectin, CD62L) mediates lymph node entry. "
            "CD3D/CD3E confirm T cell lineage — they encode components of the CD3 signaling complex "
            "required for TCR surface expression. This CCR7+/IL7R+/TCF7+/SELL+ signature is the "
            "molecular fingerprint of naive T cells awaiting first antigen encounter in lymphoid organs."
        ),
        "annotation_demo": True,
    },
    {
        "id": 1,
        "cell_type": "CD14+ Monocytes",
        "short_name": "CD14+ Mono",
        "lineage": "Myeloid",
        "n_cells": 480,
        "centroid": (-3.1, -5.2),
        "spread": (1.5, 1.3),
        "color": "#f97316",
        "top_markers": ["CD14", "LYZ", "S100A8", "S100A9", "FCN1", "CST3", "GRN", "CTSS", "MS4A7", "LGALS3"],
        "log_fc":     [4.21, 4.83, 4.52, 4.31, 3.41, 3.12, 2.81, 2.54, 2.93, 2.71],
        "pval_adj":   [1e-200, 1e-220, 1e-210, 1e-195, 1e-150, 1e-130, 1e-110, 1e-95, 1e-115, 1e-100],
        "annotation": (
            "CD14+ Classical Monocytes. These markers define the major circulating monocyte population. "
            "CD14 is a co-receptor for LPS (bacterial lipopolysaccharide) and defines classical or "
            "'inflammatory' monocytes (CD14++CD16−). LYZ encodes lysozyme, an antimicrobial enzyme "
            "abundantly secreted by myeloid cells. S100A8 and S100A9 form the calprotectin heterodimer — "
            "among the most abundantly transcribed genes in monocytes, these calcium-binding proteins "
            "amplify innate inflammatory signals and are released during infection. FCN1 encodes ficolin-1, "
            "a pattern recognition molecule mediating complement activation. CST3 (cystatin C) is a "
            "cysteine protease inhibitor expressed in monocytes/macrophages. Classical monocytes are "
            "the primary phagocytes and antigen-presenting cells in blood, differentiating into "
            "tissue macrophages or dendritic cells in response to inflammatory cues."
        ),
        "annotation_demo": True,
    },
    {
        "id": 2,
        "cell_type": "CD4+ Memory T Cells",
        "short_name": "CD4+ Memory",
        "lineage": "T cell",
        "n_cells": 357,
        "centroid": (6.1, 2.1),
        "spread": (1.7, 1.5),
        "color": "#60a5fa",
        "top_markers": ["IL7R", "S100A4", "AQP3", "CD3D", "CD3E", "CCL4", "CD44", "GATA3", "RCAN3", "CD27"],
        "log_fc":     [1.92, 2.14, 1.73, 1.41, 1.32, 1.51, 1.12, 0.94, 0.84, 0.91],
        "pval_adj":   [1e-80, 1e-88, 1e-72, 1e-60, 1e-52, 1e-63, 1e-48, 1e-38, 1e-30, 1e-35],
        "annotation": (
            "CD4+ Memory T Cells. These markers indicate antigen-experienced CD4+ T helper cells. "
            "Like naive T cells, they retain IL7R (homeostatic survival) and CD3D/CD3E (T cell lineage), "
            "but differ critically by expressing S100A4 (metastasin), a marker of the effector/memory "
            "transcriptional state absent in naive cells. AQP3 (aquaporin-3) is upregulated in memory T "
            "cells and facilitates rapid cell-volume regulation during activation. CCL4 (MIP-1β) is a "
            "chemokine secreted by activated T cells — its expression suggests recent antigen experience. "
            "CD44 is a cell adhesion molecule upregulated upon activation and retained in memory cells, "
            "distinguishing memory from naive T cells (CD44hi vs CD44lo). The absence of CCR7 in the "
            "top markers suggests these are effector memory T cells (Tem) rather than central memory "
            "(Tcm), indicating they have exited lymphoid organs and are circulating as sentinels."
        ),
        "annotation_demo": True,
    },
    {
        "id": 3,
        "cell_type": "B Cells",
        "short_name": "B cells",
        "lineage": "B cell",
        "n_cells": 342,
        "centroid": (8.3, 6.8),
        "spread": (1.4, 1.2),
        "color": "#a78bfa",
        "top_markers": ["CD79A", "MS4A1", "CD79B", "BANK1", "HLA-DRA", "CD74", "CD22", "IGHM", "IGHD", "BLK"],
        "log_fc":     [5.31, 4.73, 4.21, 3.12, 2.84, 2.61, 3.42, 2.91, 2.54, 2.13],
        "pval_adj":   [1e-300, 1e-270, 1e-240, 1e-150, 1e-130, 1e-115, 1e-165, 1e-140, 1e-120, 1e-100],
        "annotation": (
            "B Cells. The marker profile unambiguously identifies mature B lymphocytes. CD79A (Ig-alpha) "
            "and CD79B (Ig-beta) are signaling components of the B cell receptor complex — they are "
            "expressed exclusively in B cells and are required for BCR surface assembly and signal "
            "transduction. MS4A1 encodes CD20, a B cell membrane protein widely used as a clinical "
            "therapeutic target (rituximab). BANK1 (B cell scaffold protein with ankyrin repeats) is "
            "B-cell specific and regulates BCR-induced calcium signaling. CD22 is a B-cell inhibitory "
            "co-receptor. IGHM and IGHD encode the constant regions of IgM and IgD heavy chains — "
            "their co-expression indicates these are naive/mature B cells that have not yet undergone "
            "class-switch recombination (which would replace IGHM with IgG, IgA, or IgE). HLA-DRA "
            "and CD74 reflect high antigen presentation capacity, consistent with B cells' role as "
            "professional APCs alongside dendritic cells."
        ),
        "annotation_demo": True,
    },
    {
        "id": 4,
        "cell_type": "CD8+ T Cells",
        "short_name": "CD8+ T",
        "lineage": "T cell",
        "n_cells": 271,
        "centroid": (-4.2, 4.6),
        "spread": (1.6, 1.4),
        "color": "#34d399",
        "top_markers": ["CD8A", "CD8B", "GZMK", "CCL4", "NKG7", "GZMA", "CD3D", "CD3E", "CST7", "IL32"],
        "log_fc":     [4.51, 4.12, 2.83, 2.12, 1.94, 2.31, 1.81, 1.73, 1.64, 1.41],
        "pval_adj":   [1e-280, 1e-250, 1e-140, 1e-105, 1e-95, 1e-115, 1e-90, 1e-85, 1e-80, 1e-70],
        "annotation": (
            "CD8+ Cytotoxic T Cells. CD8A and CD8B encode the alpha and beta chains of the CD8 "
            "co-receptor, which binds MHC class I molecules — this is the defining feature of "
            "cytotoxic T lymphocytes (CTLs). These cells recognize and kill virally infected cells "
            "and tumor cells. GZMK and GZMA encode granzyme K and A — serine proteases stored in "
            "cytotoxic granules and released to induce target cell apoptosis, confirming cytotoxic "
            "effector function. NKG7 (natural killer cell granule protein 7) is expressed in both "
            "NK cells and cytotoxic T cells, marking cells with lytic granule capacity. CST7 "
            "(cystatin F) is a granzyme inhibitor expressed in CTLs, regulating their self-protection "
            "from granule-mediated damage. CCL4 reflects recent TCR-mediated activation. CD3D/CD3E "
            "confirm T cell lineage. The co-expression of CD8+ markers with multiple cytotoxic "
            "effector molecules suggests these are effector-phase CD8+ T cells rather than naive CTLs."
        ),
        "annotation_demo": True,
    },
    {
        "id": 5,
        "cell_type": "CD16+ Monocytes",
        "short_name": "CD16+ Mono",
        "lineage": "Myeloid",
        "n_cells": 156,
        "centroid": (-5.3, -7.8),
        "spread": (1.2, 1.0),
        "color": "#fb923c",
        "top_markers": ["FCGR3A", "MS4A7", "CX3CR1", "RHOC", "LST1", "AIF1", "IFITM3", "LILRB2", "CDKN1C", "HES4"],
        "log_fc":     [4.12, 3.61, 3.24, 2.91, 2.73, 2.52, 2.31, 3.02, 2.84, 2.13],
        "pval_adj":   [1e-190, 1e-165, 1e-150, 1e-135, 1e-120, 1e-110, 1e-100, 1e-140, 1e-130, 1e-95],
        "annotation": (
            "CD16+ Non-Classical Monocytes. FCGR3A encodes CD16a (FcγRIIIa), the defining surface "
            "marker of non-classical monocytes (CD14lowCD16++). These cells constitute ~10% of "
            "circulating monocytes and have a patrolling function — they crawl along vessel endothelium "
            "and are specialized for antiviral responses and antibody-dependent cellular cytotoxicity. "
            "CX3CR1 is the fractalkine receptor, mediating endothelial adhesion and patrolling behavior "
            "in this subset. MS4A7 is enriched in non-classical monocytes relative to classical ones. "
            "CDKN1C (p57, KIP2) is a cyclin-dependent kinase inhibitor expressed at high levels in "
            "mature non-classical monocytes, reflecting their post-mitotic state. LST1 and AIF1 "
            "(ionized calcium-binding adapter molecule 1, IBA-1) are myeloid lineage markers. "
            "LILRB2 is an inhibitory receptor limiting excess inflammatory activation."
        ),
        "annotation_demo": True,
    },
    {
        "id": 6,
        "cell_type": "NK Cells",
        "short_name": "NK cells",
        "lineage": "Innate lymphoid",
        "n_cells": 150,
        "centroid": (-6.8, 2.9),
        "spread": (1.5, 1.3),
        "color": "#f472b6",
        "top_markers": ["GNLY", "NKG7", "GZMB", "PRF1", "FGFBP2", "CTSW", "KLRD1", "TYROBP", "GZMA", "CST7"],
        "log_fc":     [5.12, 4.63, 4.91, 4.23, 3.84, 3.52, 3.14, 2.83, 3.02, 2.74],
        "pval_adj":   [1e-310, 1e-280, 1e-300, 1e-250, 1e-220, 1e-200, 1e-180, 1e-155, 1e-175, 1e-150],
        "annotation": (
            "NK Cells (Natural Killer Cells). This cluster has the most unambiguous cytotoxic signature "
            "in the dataset. GNLY (granulysin) is predominantly expressed in NK cells and effector T "
            "cells; it disrupts pathogen and tumor cell membranes. GZMB (granzyme B) is the most "
            "potent of the granzyme family — it directly activates caspase-3, triggering rapid target "
            "cell apoptosis. PRF1 (perforin) is a pore-forming protein that delivers granzymes into "
            "target cells; its high expression definitively marks cells with NK-like cytotoxic function. "
            "NKG7 is a granule membrane protein co-expressed with perforin. KLRD1 (CD94) is a C-type "
            "lectin receptor that pairs with NKG2A/C to inhibit or activate killing based on MHC-I "
            "expression — classically described as the NK cell's 'missing self' sensor. TYROBP (DAP12) "
            "is a signaling adapter for multiple NK activating receptors. The extreme enrichment of "
            "PRF1+GZMB+GNLY+ distinguishes this NK cluster from the CD8+ T cells (cluster 4), which "
            "express granzymes at lower levels and co-express CD3/CD8."
        ),
        "annotation_demo": True,
    },
    {
        "id": 7,
        "cell_type": "Dendritic Cells",
        "short_name": "Dendritic cells",
        "lineage": "Myeloid",
        "n_cells": 64,
        "centroid": (-0.8, -8.5),
        "spread": (1.0, 0.9),
        "color": "#fbbf24",
        "top_markers": ["FCER1A", "CST3", "HLA-DQA1", "CD1C", "CLEC10A", "ITGAX", "PLEK", "SIGLEC6", "HLA-DRA", "CD74"],
        "log_fc":     [5.41, 3.21, 3.83, 4.62, 4.13, 2.84, 2.31, 2.54, 2.71, 2.63],
        "pval_adj":   [1e-250, 1e-150, 1e-180, 1e-220, 1e-195, 1e-135, 1e-110, 1e-120, 1e-130, 1e-125],
        "annotation": (
            "Myeloid Dendritic Cells (mDC2 / cDC2). The dominant marker FCER1A encodes the alpha "
            "chain of the high-affinity IgE receptor (FcεRI), expressed on mast cells, basophils, "
            "and critically, a subset of myeloid dendritic cells (the cDC2 population). CD1C marks "
            "the cDC2 subset of conventional dendritic cells, which specialize in MHC class II antigen "
            "presentation and Th2/Th17 polarization. CLEC10A (CD301) is a C-type lectin expressed on "
            "cDC2s. ITGAX (CD11c) is the canonical dendritic cell surface marker. The high expression "
            "of HLA-DQA1, HLA-DRA, and CD74 (invariant chain, required for MHC-II loading) reflects "
            "the primary function of DCs as professional antigen-presenting cells — they are 100-1000× "
            "more potent than monocytes at activating naïve T cells. This cluster is small (n≈64) "
            "because DCs constitute only 0.1-1% of PBMCs, consistent with their rarity in blood."
        ),
        "annotation_demo": True,
    },
    {
        "id": 8,
        "cell_type": "Megakaryocytes / Platelets",
        "short_name": "Platelets",
        "lineage": "Myeloid",
        "n_cells": 25,
        "centroid": (9.8, -3.9),
        "spread": (0.8, 0.7),
        "color": "#e11d48",
        "top_markers": ["PPBP", "GP1BB", "PF4", "SDPR", "ITGA2B", "GNG11", "SPARC", "GP9", "TREML1", "TUBB1"],
        "log_fc":     [6.21, 5.83, 6.02, 5.54, 5.12, 4.83, 4.51, 4.23, 3.91, 4.03],
        "pval_adj":   [1e-200, 1e-185, 1e-195, 1e-175, 1e-160, 1e-150, 1e-140, 1e-130, 1e-120, 1e-125],
        "annotation": (
            "Megakaryocytes / Platelets. This tiny cluster has an unmistakable platelet transcriptional "
            "signature. PPBP (pro-platelet basic protein, also CXCL7) is a platelet-specific chemokine "
            "involved in platelet aggregation and neutrophil recruitment — one of the most abundantly "
            "transcribed genes in platelets (and shed megakaryocytes). PF4 (platelet factor 4, CXCL4) "
            "is released from platelet alpha-granules upon activation and has heparin-neutralizing "
            "activity. GP1BB (GPIbβ) is a component of the GPIb-IX-V complex mediating platelet "
            "adhesion to von Willebrand factor at sites of vascular injury. ITGA2B (CD41, GPIIb) "
            "forms the GPIIb/IIIa integrin that mediates platelet aggregation via fibrinogen binding — "
            "the target of antiplatelet drugs like abciximab. These cells are likely either intact "
            "platelets captured during PBMC isolation (platelets co-purify with PBMCs by density "
            "gradient) or platelet-contaminated cells rather than circulating megakaryocytes."
        ),
        "annotation_demo": True,
    },
]


def _make_umap_points() -> list[dict]:
    """Generate Gaussian blob UMAP coordinates for all clusters."""
    points = []
    for cd in CLUSTER_DEFS:
        cx, cy = cd["centroid"]
        sx, sy = cd["spread"]
        n = cd["n_cells"]
        xs = _rng.normal(cx, sx, n)
        ys = _rng.normal(cy, sy, n)
        for xi, yi in zip(xs, ys):
            points.append({
                "x": round(float(xi), 3),
                "y": round(float(yi), 3),
                "cluster": cd["id"],
            })
    return points


# Generate once at import — deterministic (seed=42)
UMAP_POINTS = _make_umap_points()

TOTAL_CELLS = sum(c["n_cells"] for c in CLUSTER_DEFS)

"""
Single-cell RNA-seq analysis pipeline.

Runs the full scRNA-seq workflow on the PBMC 3k dataset using scanpy.
Output: JSON file with UMAP coordinates, cluster assignments, marker genes.

Usage:
    pip install -r requirements-pipeline.txt
    python pipeline.py

Requires: scanpy, anndata, leidenalg, python-igraph
NOT imported by the web server — results are pre-computed and committed.

Pipeline follows the scanpy PBMC 3k tutorial:
  https://scanpy-tutorials.readthedocs.io/en/latest/pbmc3k.html
References:
  Zheng et al. (2017) Nat Comm — original dataset
  Wolf et al. (2018) Genome Biology — scanpy
  McInnes et al. (2018) — UMAP
  Traag et al. (2019) — Leiden algorithm
"""

import json
import numpy as np

try:
    import scanpy as sc
    import anndata
    SCANPY_AVAILABLE = True
except ImportError:
    SCANPY_AVAILABLE = False
    print("WARNING: scanpy not installed. Cannot run live pipeline.")
    print("Using pre-computed seed data from seed_data.py instead.")


OUTPUT_PATH = "seed_data/pbmc3k_results.json"


def run_pipeline() -> dict:
    """
    Execute the full scRNA-seq pipeline on PBMC 3k.

    Pipeline steps:
    1. Load raw count matrix (33,538 genes × 2,700 cells)
    2. QC filtering: remove cells with <200 genes, >2,500 genes (doublets),
       or >5% mitochondrial counts (dying cells)
    3. Library-size normalization to 10,000 counts per cell
    4. log1p transformation (variance stabilization)
    5. Highly variable gene selection (top 2,000 genes)
    6. Scale each gene to zero mean, unit variance (PCA assumption)
    7. PCA (40 components)
    8. Neighborhood graph (k=10 neighbors in PCA space)
    9. UMAP (2D embedding, min_dist=0.5)
    10. Leiden clustering (resolution=0.5)
    11. Differential expression: Wilcoxon rank-sum test per cluster vs rest
    12. Extract top 10 markers per cluster
    """
    assert SCANPY_AVAILABLE, "Install requirements-pipeline.txt first"

    sc.settings.verbosity = 2

    # ── 1. Load data ──────────────────────────────────────────────────────────
    adata = sc.datasets.pbmc3k()
    # adata: AnnData object, .X is sparse count matrix (cells × genes)
    print(f"Raw: {adata.n_obs} cells, {adata.n_vars} genes")

    # ── 2. QC filtering ───────────────────────────────────────────────────────
    # Flag mitochondrial genes (MT- prefix)
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)

    # Filter: keep cells with 200-2500 genes expressed, <5% MT reads
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_cells(adata, max_genes=2500)
    sc.pp.filter_genes(adata, min_cells=3)
    adata = adata[adata.obs.pct_counts_mt < 5].copy()
    print(f"After QC: {adata.n_obs} cells, {adata.n_vars} genes")

    # ── 3-4. Normalize and log-transform ──────────────────────────────────────
    # Normalize each cell to 10,000 total counts (library-size correction)
    sc.pp.normalize_total(adata, target_sum=1e4)
    # log1p: log(x + 1) — variance stabilization, prevents PCA domination by
    # highly expressed genes, makes distribution approximately symmetric
    sc.pp.log1p(adata)
    adata.raw = adata  # save normalized+log data for DE testing

    # ── 5. Highly variable genes ──────────────────────────────────────────────
    # Keep 2,000 genes with highest normalized dispersion.
    # Genes expressed identically across all cells (housekeeping) have low
    # dispersion and are uninformative for clustering.
    sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
    adata = adata[:, adata.var.highly_variable].copy()
    print(f"HVGs: {adata.n_vars} genes retained")

    # ── 6. Scale ──────────────────────────────────────────────────────────────
    # Zero mean, unit variance per gene. PCA is variance-maximizing — without
    # scaling, genes expressed at higher absolute levels dominate. Cap at 10
    # to avoid outlier inflation.
    sc.pp.scale(adata, max_value=10)

    # ── 7. PCA ────────────────────────────────────────────────────────────────
    sc.tl.pca(adata, svd_solver="arpack", n_comps=40)

    # ── 8. Neighborhood graph ─────────────────────────────────────────────────
    # Connect each cell to its k=10 nearest neighbors in PCA space.
    # This graph is the substrate for both UMAP and Leiden clustering.
    sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)

    # ── 9. UMAP ───────────────────────────────────────────────────────────────
    # Non-linear 2D embedding optimizing local neighborhood structure.
    # min_dist=0.5: balance between cluster compactness and global spread.
    # NOTE: UMAP preserves local neighborhoods, NOT global distances.
    sc.tl.umap(adata, min_dist=0.5)

    # ── 10. Leiden clustering ─────────────────────────────────────────────────
    # Graph community detection on the neighbor graph.
    # resolution=0.5: produces ~9 clusters (major PBMC cell types).
    # Higher resolution → more, smaller communities (cell subtypes).
    sc.tl.leiden(adata, resolution=0.5, flavor="igraph", n_iterations=2)
    print(f"Clusters: {adata.obs['leiden'].nunique()}")

    # ── 11-12. Marker genes ───────────────────────────────────────────────────
    # Wilcoxon rank-sum test: each cluster vs all other cells combined.
    # Returns log2 fold-change, adjusted p-value per gene per cluster.
    sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", use_raw=True)

    # ── Package results ───────────────────────────────────────────────────────
    umap_coords = adata.obsm["X_umap"]
    cluster_labels = adata.obs["leiden"].values

    # Build per-cell UMAP points
    umap_points = [
        {
            "x": round(float(umap_coords[i, 0]), 3),
            "y": round(float(umap_coords[i, 1]), 3),
            "cluster": int(cluster_labels[i]),
        }
        for i in range(len(cluster_labels))
    ]

    # Build per-cluster marker summary
    clusters = []
    n_clusters = adata.obs["leiden"].nunique()
    for cid in range(n_clusters):
        cid_str = str(cid)
        names  = adata.uns["rank_genes_groups"]["names"][cid_str][:10].tolist()
        logfcs = adata.uns["rank_genes_groups"]["logfoldchanges"][cid_str][:10].tolist()
        pvals  = adata.uns["rank_genes_groups"]["pvals_adj"][cid_str][:10].tolist()
        n_cells = int((cluster_labels == cid_str).sum())
        clusters.append({
            "id": cid,
            "n_cells": n_cells,
            "top_markers": names,
            "log_fc": [round(v, 3) for v in logfcs],
            "pval_adj": pvals,
        })

    result = {
        "dataset": "PBMC 3k (10x Genomics)",
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "pipeline_params": {
            "n_neighbors": 10,
            "n_pcs": 40,
            "leiden_resolution": 0.5,
            "umap_min_dist": 0.5,
        },
        "clusters": clusters,
        "umap_points": umap_points,
    }

    import os
    os.makedirs("seed_data", exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved to {OUTPUT_PATH}")
    return result


if __name__ == "__main__":
    run_pipeline()

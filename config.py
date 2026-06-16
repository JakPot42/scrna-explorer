"""Configuration for Single-Cell RNA-seq Explorer."""
import os

DEMO_MODE = os.environ.get("DEMO_MODE", "True").lower() in ("true", "1")
CLAUDE_MODEL = "claude-haiku-4-5-20251001"

# Dataset info (PBMC 3k from 10x Genomics, after QC filtering)
DATASET_NAME = "PBMC 3k (10x Genomics)"
DATASET_CITE = "Zheng et al. (2017). Massively parallel digital transcriptional profiling of single cells. Nature Communications."
N_CELLS_RAW = 2700
N_CELLS_QC = 2638        # after filtering low-quality cells
N_GENES_TOTAL = 32738    # total genes detected
N_HVGS = 2000            # highly variable genes used for PCA

# Pipeline parameters
N_NEIGHBORS = 10         # k-nearest neighbors for graph construction
N_PCS = 40               # principal components
LEIDEN_RESOLUTION = 0.5  # community detection granularity
UMAP_MIN_DIST = 0.5      # UMAP local/global structure trade-off

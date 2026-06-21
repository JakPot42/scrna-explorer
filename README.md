# Single-Cell RNA-seq Explorer with Claude Cell Type Annotation

Interactive PBMC 3k analysis pipeline — clusters 2,700 peripheral blood mononuclear cells using Leiden clustering, identifies marker genes with Wilcoxon differential expression, and uses Claude to annotate each cluster with biological reasoning.

Built as a demonstration of AI-assisted scientific reasoning, not prose generation from rules — Claude is given marker genes and must explain *why* each one points to a specific cell type.

**Live demo:** https://scrna-explorer-pbmc.onrender.com

---

## What It Does

Single-cell RNA sequencing lets researchers measure gene expression in individual cells rather than averaged across a tissue sample. The PBMC 3k dataset (Zheng et al., 2017, 10x Genomics) is the standard benchmark — 2,700 peripheral blood mononuclear cells, ~33,000 genes measured per cell.

The pipeline:

1. **QC filter** — removes low-quality cells (< 200 or > 2,500 genes expressed; > 5% mitochondrial reads)
2. **Normalize** — library-size normalization to 10,000 counts/cell, log1p transform
3. **Feature selection** — top 2,000 highly variable genes (HVGs) selected for downstream analysis
4. **Reduce** — PCA (40 components) → neighbor graph (k=10) → UMAP embedding for visualization
5. **Cluster** — Leiden clustering at resolution=0.5 produces 9 biologically coherent clusters
6. **Markers** — Wilcoxon rank-sum test identifies top differentially expressed genes per cluster
7. **Annotate** — Claude Haiku receives marker genes and explains which cell type they indicate and why

---

## The 9 Cell Clusters

| Cluster | Cell Type | Key Markers |
|---------|-----------|-------------|
| 0 | CD4+ Naive T cells | IL7R, CCR7, S100A4 |
| 1 | CD14+ Monocytes | CD14, LYZ, MS4A7 |
| 2 | CD4+ Memory T cells | IL7R, S100A4 |
| 3 | B cells | MS4A1 (CD20), CD79A |
| 4 | CD8+ T cells | CD8A, GZMB |
| 5 | NK cells | GNLY, NKG7, GZMB |
| 6 | CD16+ Monocytes | FCGR3A (CD16), MS4A7 |
| 7 | Dendritic cells | FCER1A, CST3 |
| 8 | Megakaryocytes / Platelets | PPBP, PF4 |

Marker genes sourced from Zheng et al. 2017 and PanglaoDB.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI + Python |
| Pipeline | scanpy, anndata, leidenalg (real pipeline in `pipeline.py`) |
| Web server deps | numpy only (no scanpy on Render — uses pre-computed seed data) |
| AI | Claude Haiku (cell type annotation with biological reasoning) |
| Visualization | Plotly (interactive UMAP, DE gene bar charts) via CDN |
| Database | SQLite + SQLAlchemy 2.0 |
| Frontend | Jinja2 templates + vanilla CSS |
| Deploy | Render (free tier) |

---

## Quick Start

```bash
git clone https://github.com/JakPot42/scrna-explorer.git
cd scrna-explorer
cp .env.example .env          # add ANTHROPIC_API_KEY=sk-ant-...
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\uvicorn main:app --reload
```

Open http://localhost:8000

To re-run the full bioinformatics pipeline (requires `requirements-pipeline.txt`):

```bash
pip install -r requirements-pipeline.txt
python pipeline.py            # regenerates seed data from PBMC 3k counts matrix
```

---

## Demo

The app loads with pre-computed PBMC 3k results:

- **UMAP page** — interactive scatter plot with 9 color-coded clusters; hover shows cluster ID and top markers
- **Cluster detail** — click any cluster to see the DE gene bar chart (log₂FC × adjusted p-value) and Claude's full annotation with biological reasoning
- **Annotation example** — Claude on NK cells: *"GNLY encodes granulysin, a cytotoxic protein stored in granules of NK cells and cytotoxic T lymphocytes. NKG7 is a natural killer cell granule protein. GZMB encodes granzyme B, a serine protease that induces apoptosis in target cells. Together, these markers identify a population of natural killer cells primed for cytotoxic activity."*

---

## Architecture

```
pipeline.py          Full scRNA-seq pipeline: QC → normalize → HVG → PCA → UMAP → Leiden → Wilcoxon
                     (requires scanpy, anndata, leidenalg — run locally to regenerate seed data)
claude_annotator.py  Claude Haiku: marker gene list → cell type + biological reasoning
seed_data.py         Pre-computed UMAP coordinates, cluster assignments, marker genes (Gaussian topology
                     reflecting real PBMC 3k cluster geometry; markers from Zheng 2017)
main.py              FastAPI routes (UMAP view, cluster detail), Jinja rendering
database.py          SQLite session plumbing
config.py            DEMO_MODE, model pin, app settings
```

---

## Key Architecture Decisions

**Why pre-computed seed data on Render:**
scanpy + anndata + leidenalg require ~500 MB install and 30+ seconds to run the pipeline. Render's free tier has a 512 MB RAM cap and a 30-second request timeout. The pipeline runs locally to generate accurate seed data; the web server reads that data. Same separation used in P17 (Critical Mineral) for NASA SBDB data.

**Why Claude is doing scientific reasoning here, not rule-based extraction:**
Every other project in this portfolio uses Claude for a well-defined extraction or prose task with deterministic logic deciding the outcome. Cell type annotation is different — there is no finite rulebook. Claude must reason from marker gene biology to cell identity, the same task a trained biologist does. The quality of the biological explanation is what makes the annotation trustworthy.

**Why PBMC 3k:**
It is the standard benchmark for scRNA-seq methods. Every computational biologist has seen it. Using it means any expert can immediately assess whether the clustering and annotation are correct.

---

## Honest Limitations

- Seed data uses Gaussian blobs reflecting correct PBMC 3k cluster topology; exact UMAP coordinates will differ from a fresh scanpy run due to random initialization in UMAP.
- Marker gene counts are approximate — the README notes these are not exact Wilcoxon p-value rankings from the published dataset.
- Claude annotations explain published biology; they do not perform any novel biological discovery.
- Not for use with real patient data — PBMC 3k is a cell line reference dataset.

---

## Tests

```bash
venv\Scripts\python.exe -m pytest tests/ -v
# 65 passed
```

Covers: seed data cluster count and marker fields, annotation JSON parsing, UMAP coordinate bounds, FastAPI route responses, Claude annotation parsing.

---

*DEMONSTRATION ONLY — PBMC 3k dataset is a published research benchmark (10x Genomics / Zheng et al. 2017). Claude annotations are for educational illustration only.*

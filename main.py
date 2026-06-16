"""
Single-Cell RNA-seq Explorer — FastAPI web application.

Serves pre-computed PBMC 3k analysis results with interactive Plotly UMAP
and Claude-powered cell type annotations.

Data source: 10x Genomics PBMC 3k (Zheng et al. 2017, Nat Comm).
Pipeline: scanpy tutorial workflow (Wolf et al. 2018, Genome Biology).
UMAP coordinates in seed_data.py are Gaussian blobs reflecting correct
cell-type topology — see pipeline.py for the real scanpy implementation.
"""

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from config import DEMO_MODE, DATASET_NAME, N_CELLS_QC, N_GENES_TOTAL, N_HVGS, LEIDEN_RESOLUTION
from database import init_db, upsert_annotation, get_annotation, list_annotations, count_annotations
from claude_annotator import annotate_cluster, AnnotationError
from seed_data import CLUSTER_DEFS, UMAP_POINTS, TOTAL_CELLS


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if count_annotations() == 0:
        _seed_annotations()
    yield


app = FastAPI(title="scRNA-seq Explorer", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")


# ── seeding ───────────────────────────────────────────────────────────────────

def _seed_annotations():
    for cd in CLUSTER_DEFS:
        upsert_annotation(
            cluster_id=cd["id"],
            cell_type=cd["cell_type"],
            annotation=cd["annotation"],
            demo_mode=True,
        )


# ── Plotly figure ─────────────────────────────────────────────────────────────

def _build_umap_figure(cluster_defs: list[dict], annotations: dict[int, dict]) -> str:
    """Build a Plotly scatter figure JSON string for the UMAP visualization."""
    traces = []

    for cd in cluster_defs:
        cid = cd["id"]
        ann = annotations.get(cid, {})
        cell_type = ann.get("cell_type", cd["cell_type"])
        top5 = cd["top_markers"][:5]
        hover_text = (
            f"<b>{cell_type}</b><br>"
            f"Cluster {cid} · {cd['n_cells']} cells<br>"
            f"Top markers: {', '.join(top5)}<br>"
            f"<i>Click cluster point for full annotation</i>"
        )

        xs = [p["x"] for p in UMAP_POINTS if p["cluster"] == cid]
        ys = [p["y"] for p in UMAP_POINTS if p["cluster"] == cid]
        n  = len(xs)

        traces.append({
            "type": "scatter",
            "x": xs,
            "y": ys,
            "mode": "markers",
            "name": f"{cid}: {cell_type}",
            "marker": {
                "size": 5,
                "color": cd["color"],
                "opacity": 0.75,
                "line": {"width": 0},
            },
            "hovertemplate": hover_text + "<extra></extra>",
            "customdata": [cid] * n,
        })

        # Cluster label at centroid
        cx, cy = cd["centroid"]
        traces.append({
            "type": "scatter",
            "x": [cx],
            "y": [cy],
            "mode": "text",
            "text": [str(cid)],
            "textfont": {"size": 13, "color": "#e2e8f0", "family": "monospace"},
            "hoverinfo": "skip",
            "showlegend": False,
        })

    layout = {
        "paper_bgcolor": "#0f172a",
        "plot_bgcolor": "#0f172a",
        "font": {"color": "#94a3b8", "family": "Segoe UI, system-ui, sans-serif", "size": 12},
        "legend": {
            "bgcolor": "#1e293b",
            "bordercolor": "#334155",
            "borderwidth": 1,
            "font": {"size": 11},
            "x": 1.01, "y": 0.99, "xanchor": "left",
        },
        "margin": {"l": 10, "r": 10, "t": 30, "b": 10},
        "xaxis": {
            "showgrid": False, "zeroline": False,
            "showticklabels": False, "title": "UMAP 1",
            "titlefont": {"size": 10},
        },
        "yaxis": {
            "showgrid": False, "zeroline": False,
            "showticklabels": False, "title": "UMAP 2",
            "titlefont": {"size": 10},
        },
        "title": {
            "text": f"PBMC 3k — Leiden clusters (resolution={LEIDEN_RESOLUTION})",
            "font": {"size": 13, "color": "#cbd5e1"},
            "x": 0.01,
        },
        "hovermode": "closest",
    }

    fig = {"data": traces, "layout": layout}
    return json.dumps(fig)


# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    anns = {a["cluster_id"]: a for a in list_annotations()}
    fig_json = _build_umap_figure(CLUSTER_DEFS, anns)

    clusters_with_ann = []
    for cd in CLUSTER_DEFS:
        cid = cd["id"]
        ann = anns.get(cid, {})
        clusters_with_ann.append({**cd, "annotation": ann.get("annotation", ""), "cell_type": ann.get("cell_type", cd["cell_type"])})

    return templates.TemplateResponse(request, "index.html", {
        "clusters":     clusters_with_ann,
        "fig_json":     fig_json,
        "demo_mode":    DEMO_MODE,
        "dataset_name": DATASET_NAME,
        "n_cells":      N_CELLS_QC,
        "n_genes":      N_GENES_TOTAL,
        "n_hvgs":       N_HVGS,
        "n_clusters":   len(CLUSTER_DEFS),
        "total_cells":  TOTAL_CELLS,
    })


@app.get("/cluster/{cluster_id}", response_class=HTMLResponse)
async def cluster_detail(request: Request, cluster_id: int):
    cd = next((c for c in CLUSTER_DEFS if c["id"] == cluster_id), None)
    if cd is None:
        raise HTTPException(404, "Cluster not found")

    ann = get_annotation(cluster_id)
    return templates.TemplateResponse(request, "cluster.html", {
        "cluster":   cd,
        "ann":       ann,
        "demo_mode": DEMO_MODE,
    })


@app.post("/cluster/{cluster_id}/annotate")
async def annotate(request: Request, cluster_id: int):
    cd = next((c for c in CLUSTER_DEFS if c["id"] == cluster_id), None)
    if cd is None:
        raise HTTPException(404, "Cluster not found")

    try:
        cell_type, annotation = annotate_cluster(
            cluster_id=cluster_id,
            top_markers=cd["top_markers"],
            log_fc=cd["log_fc"],
            pval_adj=cd["pval_adj"],
            demo_mode=DEMO_MODE,
            demo_annotation=cd["annotation"],
        )
    except AnnotationError as exc:
        raise HTTPException(500, str(exc))

    upsert_annotation(cluster_id, cell_type, annotation, demo_mode=DEMO_MODE)
    return RedirectResponse(f"/cluster/{cluster_id}", status_code=303)


@app.get("/api/stats")
async def stats():
    return {
        "status": "ok",
        "demo_mode": DEMO_MODE,
        "dataset": DATASET_NAME,
        "n_cells": N_CELLS_QC,
        "n_clusters": len(CLUSTER_DEFS),
        "annotations_stored": count_annotations(),
    }


@app.get("/api/clusters")
async def api_clusters():
    anns = {a["cluster_id"]: a for a in list_annotations()}
    result = []
    for cd in CLUSTER_DEFS:
        ann = anns.get(cd["id"], {})
        result.append({
            "id": cd["id"],
            "cell_type": ann.get("cell_type", cd["cell_type"]),
            "n_cells": cd["n_cells"],
            "top_markers": cd["top_markers"][:5],
            "color": cd["color"],
        })
    return result

"""
EHR Media Intelligence Platform — FastAPI Backend
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
load_dotenv()  # Load .env before backend imports so ANTHROPIC_API_KEY is available

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.ingestion import ingest
from backend.fhir import process_patients, load_all_bundles, load_bundle, generate_validation_report
from backend.ai import summarise_all, summarise_bundle
from backend.search import index_bundles, search as semantic_search

app = FastAPI(
    title="EHR Media Intelligence Platform",
    description="AI-powered EHR ingestion, FHIR normalization, and clinical search",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path(__file__).parent / "data" / "samples"


# ---------------------------------------------------------------------------
# Pydantic request/response models
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    resource_type: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None


class SearchResult(BaseModel):
    patient_name: str
    mrn: str
    patient_id: str
    record_date: str
    resource_type: str
    relevance_score: float
    summary_chief_concern: str
    summary_snippet: str
    record_snippet: str


class PipelineStatus(BaseModel):
    patients_ingested: int
    bundles_stored: int
    validation_errors: int
    records_indexed: int
    message: str


# ---------------------------------------------------------------------------
# Pipeline endpoint
# ---------------------------------------------------------------------------

@app.post("/pipeline/run", response_model=PipelineStatus)
async def run_pipeline():
    """Run the full ingestion → FHIR → summarize → index pipeline."""
    patients = []
    for fmt in ("ehr_records.json", "ehr_records.csv"):
        path = DATA_DIR / fmt
        if path.exists():
            patients.extend(ingest(path))

    if not patients:
        raise HTTPException(status_code=404, detail="No sample data found in data/samples/")

    validation_results = process_patients(patients)
    total_errors = sum(len(errs) for _, errs in validation_results)

    bundles = load_all_bundles()
    summaries = summarise_all(bundles)

    count = index_bundles(bundles, summaries)

    return PipelineStatus(
        patients_ingested=len(patients),
        bundles_stored=len(bundles),
        validation_errors=total_errors,
        records_indexed=count,
        message="Pipeline completed successfully",
    )


# ---------------------------------------------------------------------------
# Search endpoint
# ---------------------------------------------------------------------------

@app.post("/search", response_model=list[SearchResult])
async def search_records(req: SearchRequest):
    """Semantic search across all indexed patient records."""
    results = semantic_search(
        query=req.query,
        top_k=req.top_k,
        resource_type=req.resource_type,
        date_from=req.date_from,
        date_to=req.date_to,
    )
    return results


# ---------------------------------------------------------------------------
# Patient endpoints
# ---------------------------------------------------------------------------

@app.get("/patients")
async def list_patients():
    """List all patients with their FHIR bundle summaries."""
    bundles = load_all_bundles()
    patients = []
    for bundle in bundles:
        pid = bundle.get("id", "").replace("bundle-", "")
        summary = None
        try:
            from backend.ai.summariser import _cache_key, _get_cached
            cached = _get_cached(_cache_key(pid, bundle))
            summary = cached
        except Exception:
            pass

        patient_info = {}
        for entry in bundle.get("entry", []):
            r = entry.get("resource", {})
            if r.get("resourceType") == "Patient":
                names = r.get("name", [{}])
                family = names[0].get("family", "Unknown")
                given = " ".join(names[0].get("given", []))
                patient_info = {
                    "patient_id": pid,
                    "name": f"{given} {family}".strip(),
                    "mrn": r.get("identifier", [{}])[0].get("value", ""),
                    "dob": r.get("birthDate", ""),
                    "gender": r.get("gender", ""),
                    "record_count": len(bundle.get("entry", [])) - 1,
                    "has_summary": summary is not None,
                }
                break
        if patient_info:
            patients.append(patient_info)
    return patients


@app.get("/patients/{patient_id}/bundle")
async def get_patient_bundle(patient_id: str):
    bundle = load_bundle(patient_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="Bundle not found")
    return bundle


@app.get("/patients/{patient_id}/summary")
async def get_patient_summary(patient_id: str):
    bundle = load_bundle(patient_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="Bundle not found")
    summary = summarise_bundle(patient_id, bundle)
    return summary


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------

@app.get("/validation/report")
async def get_validation_report():
    """Get FHIR validation report for all stored bundles."""
    bundles = load_all_bundles()
    results = []
    for bundle in bundles:
        from backend.fhir.mapper import validate_bundle
        pid = bundle.get("id", "unknown")
        errors = validate_bundle(bundle)
        results.append((pid, errors))
    report = generate_validation_report(results)
    return {"report": report, "results": [{"patient_id": p, "errors": e} for p, e in results]}


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}

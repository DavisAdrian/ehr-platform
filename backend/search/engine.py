"""
Semantic Search
Embeds FHIR document text and AI summaries, stores in ChromaDB,
exposes search with filtering and relevance scoring.
"""
from __future__ import annotations

import base64
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

CHROMA_PATH = str(Path(__file__).parent.parent.parent / "data" / "chroma_store")
COLLECTION_NAME = "ehr_records"


def _get_collection():
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        from chromadb.utils import embedding_functions
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    except Exception:
        ef = None  # ChromaDB will use default

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def _extract_doc_text(resource: dict[str, Any]) -> str:
    rt = resource.get("resourceType", "")
    if rt == "DiagnosticReport":
        return resource.get("conclusion", "")
    if rt == "DocumentReference":
        for item in resource.get("content", []):
            data_b64 = item.get("attachment", {}).get("data", "")
            try:
                return base64.b64decode(data_b64).decode("utf-8", errors="ignore")
            except Exception:
                pass
    return ""


def _get_patient_info(bundle: dict[str, Any]) -> tuple[str, str, str]:
    """Returns (patient_id, patient_name, mrn)."""
    for entry in bundle.get("entry", []):
        r = entry.get("resource", {})
        if r.get("resourceType") == "Patient":
            names = r.get("name", [{}])
            family = names[0].get("family", "Unknown")
            given = " ".join(names[0].get("given", []))
            name = f"{given} {family}".strip()
            mrn = ""
            for ident in r.get("identifier", []):
                mrn = ident.get("value", "")
                break
            return r.get("id", ""), name, mrn
    return "", "Unknown", ""


def index_bundles(bundles: list[dict[str, Any]], summaries: list[dict[str, Any]]) -> int:
    """Index all FHIR records and summaries into ChromaDB. Returns count indexed."""
    collection = _get_collection()

    # Build summary lookup
    summary_map: dict[str, dict[str, Any]] = {}
    for s in summaries:
        pid = s.get("patient_id", "")
        if pid:
            summary_map[pid] = s

    docs: list[str] = []
    ids: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for bundle in bundles:
        patient_fhir_id, patient_name, mrn = _get_patient_info(bundle)

        for entry in bundle.get("entry", []):
            resource = entry.get("resource", {})
            rt = resource.get("resourceType", "")
            if rt == "Patient":
                continue

            text = _extract_doc_text(resource)
            if not text.strip():
                continue

            rec_id = resource.get("id", entry.get("fullUrl", "").replace("urn:uuid:", ""))
            doc_id = f"{patient_fhir_id}_{rec_id}"

            # Append AI summary snippet for richer embeddings
            summary = summary_map.get(patient_fhir_id, {})
            summary_text = ""
            if summary:
                cc = summary.get("chief_concern", "")
                kd_raw = summary.get("key_diagnoses", []) or []
                kd = ", ".join(kd_raw) if isinstance(kd_raw, list) else str(kd_raw)
                summary_text = f"\nSummary: {cc}. Diagnoses: {kd}"

            full_text = f"Patient: {patient_name} (MRN: {mrn})\n{text}{summary_text}"

            # Date extraction
            rec_date = (
                resource.get("effectiveDateTime", resource.get("date", ""))[:10]
                or date.today().isoformat()
            )

            docs.append(full_text)
            ids.append(doc_id)
            metadatas.append({
                "patient_id": patient_fhir_id,
                "patient_name": patient_name,
                "mrn": mrn,
                "resource_type": rt,
                "record_date": rec_date,
                "record_id": rec_id,
                "summary_chief_concern": summary.get("chief_concern", ""),
                "summary_snippet": str(summary.get("key_diagnoses", ""))[:200],
            })

    if docs:
        # ChromaDB upsert in batches
        batch_size = 50
        for i in range(0, len(docs), batch_size):
            collection.upsert(
                documents=docs[i : i + batch_size],
                ids=ids[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

    return len(docs)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(
    query: str,
    top_k: int = 5,
    resource_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    """Semantic search with optional filtering. Returns top-k results."""
    collection = _get_collection()

    where: dict[str, Any] = {}
    if resource_type:
        where["resource_type"] = resource_type

    # ChromaDB doesn't support range queries natively; we filter post-retrieval
    n_results = min(top_k * 4, max(collection.count(), 1))  # over-fetch for filtering

    query_kwargs: dict[str, Any] = {
        "query_texts": [query],
        "n_results": max(n_results, 1),
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        query_kwargs["where"] = where

    try:
        results = collection.query(**query_kwargs)
    except Exception:
        return []

    hits: list[dict[str, Any]] = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, distances):
        rec_date = meta.get("record_date", "")

        # Date range filter
        if date_from and rec_date and rec_date < date_from:
            continue
        if date_to and rec_date and rec_date > date_to:
            continue

        relevance = max(0.0, round(1 - dist, 4))  # cosine distance → similarity

        hits.append({
            "patient_name": meta.get("patient_name", "Unknown"),
            "mrn": meta.get("mrn", ""),
            "patient_id": meta.get("patient_id", ""),
            "record_date": rec_date,
            "resource_type": meta.get("resource_type", ""),
            "relevance_score": relevance,
            "summary_chief_concern": meta.get("summary_chief_concern", ""),
            "summary_snippet": meta.get("summary_snippet", ""),
            "record_snippet": doc[:300] if doc else "",
        })

        if len(hits) >= top_k:
            break

    return sorted(hits, key=lambda x: x["relevance_score"], reverse=True)

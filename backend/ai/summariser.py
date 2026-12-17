"""
AI-Powered Clinical Summarization
Uses Claude API to generate structured clinical summaries from FHIR Bundles.
Caches results to avoid redundant API calls.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

CLAUDE_MODEL = "claude-haiku-4-5-20251001"  # Cost-efficient for summaries
CACHE_DB = Path(__file__).parent.parent.parent / "data" / "summary_cache.db"

SUMMARY_SYSTEM_PROMPT = """You are a clinical documentation assistant. Generate concise, structured clinical summaries from FHIR patient records.

Your summary MUST:
- Be under 200 words
- Be written in clear clinical language
- Include exactly these sections: Chief Concern, Key Diagnoses, Recent Records, Flagged Anomalies
- Never fabricate clinical details not present in the source records
- Always end with the required AI disclaimer

Format as JSON with keys: chief_concern, key_diagnoses, recent_records, flagged_anomalies, disclaimer, word_count"""


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _init_cache() -> None:
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CACHE_DB))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS summary_cache (
            cache_key TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def _cache_key(patient_id: str, bundle: dict[str, Any]) -> str:
    # Exclude 'timestamp': build_bundle sets it to utcnow() on every call,
    # so including it would make every pipeline run produce a new cache miss.
    stable = {k: v for k, v in bundle.items() if k != "timestamp"}
    content = patient_id + json.dumps(stable, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


def _get_cached(cache_key: str) -> dict[str, Any] | None:
    conn = sqlite3.connect(str(CACHE_DB))
    row = conn.execute(
        "SELECT summary_json FROM summary_cache WHERE cache_key = ?", (cache_key,)
    ).fetchone()
    conn.close()
    return json.loads(row[0]) if row else None


def _set_cached(cache_key: str, patient_id: str, summary: dict[str, Any]) -> None:
    conn = sqlite3.connect(str(CACHE_DB))
    conn.execute(
        "INSERT OR REPLACE INTO summary_cache VALUES (?, ?, ?, ?)",
        (cache_key, patient_id, json.dumps(summary), datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Bundle → text extractor
# ---------------------------------------------------------------------------

def extract_bundle_text(bundle: dict[str, Any]) -> str:
    """Pull readable text from all resources in a FHIR Bundle."""
    parts: list[str] = []
    patient_name = "Unknown"

    for entry in bundle.get("entry", []):
        resource = entry.get("resource", {})
        rt = resource.get("resourceType", "")

        if rt == "Patient":
            names = resource.get("name", [{}])
            family = names[0].get("family", "")
            given = " ".join(names[0].get("given", []))
            patient_name = f"{given} {family}".strip()
            dob = resource.get("birthDate", "unknown")
            gender = resource.get("gender", "unknown")
            parts.append(f"PATIENT: {patient_name}, DOB: {dob}, Gender: {gender}")

        elif rt == "DiagnosticReport":
            date = resource.get("effectiveDateTime", "unknown date")
            conclusion = resource.get("conclusion", "")
            parts.append(f"DIAGNOSTIC REPORT ({date}): {conclusion}")

        elif rt == "DocumentReference":
            date = resource.get("date", "unknown date")[:10]
            for content_item in resource.get("content", []):
                attachment = content_item.get("attachment", {})
                data_b64 = attachment.get("data", "")
                try:
                    text = base64.b64decode(data_b64).decode("utf-8", errors="ignore")
                except Exception:
                    text = attachment.get("title", "")
                if text:
                    parts.append(f"DOCUMENT ({date}): {text}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------

def _call_claude(bundle_text: str, patient_id: str) -> dict[str, Any]:
    """Call Claude API; fall back to mock summary if key missing."""
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    if not ANTHROPIC_API_KEY:
        return _mock_summary(bundle_text, patient_id)

    user_prompt = f"""Generate a clinical summary for the following patient records. Respond ONLY with valid JSON — no markdown, no preamble.

{bundle_text}"""

    response = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": CLAUDE_MODEL,
            "max_tokens": 512,
            "system": SUMMARY_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        },
        timeout=30.0,
    )
    response.raise_for_status()
    content = response.json()["content"][0]["text"].strip()

    # Strip markdown fences if present
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    content = content.strip()

    try:
        summary = json.loads(content)
    except json.JSONDecodeError:
        summary = {"raw": content}

    # Ensure disclaimer always present
    summary.setdefault(
        "disclaimer",
        "⚠️ AI-generated summary. Not a clinical decision. Always verify with source records.",
    )
    return summary


def _mock_summary(bundle_text: str, patient_id: str) -> dict[str, Any]:
    """Return a structured mock summary when no API key is set."""
    lines = bundle_text.split("\n\n")
    doc_lines = [l for l in lines if "DIAGNOSTIC" in l or "DOCUMENT" in l]
    return {
        "chief_concern": "Clinical records reviewed (mock summary — API key not configured)",
        "key_diagnoses": ["See source records for diagnoses"],
        "recent_records": [l[:120] for l in doc_lines[:3]],
        "flagged_anomalies": ["Set ANTHROPIC_API_KEY to enable AI-generated summaries"],
        "disclaimer": "⚠️ MOCK SUMMARY — AI-generated summaries require a valid ANTHROPIC_API_KEY. Not a clinical decision.",
        "word_count": 0,
        "is_mock": True,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def summarise_bundle(patient_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Summarise a FHIR Bundle with caching."""
    _init_cache()
    key = _cache_key(patient_id, bundle)

    cached = _get_cached(key)
    if cached:
        cached["from_cache"] = True
        return cached

    bundle_text = extract_bundle_text(bundle)
    summary = _call_claude(bundle_text, patient_id)

    # Validate required keys before caching or returning
    required = {"chief_concern", "key_diagnoses", "recent_records", "flagged_anomalies", "disclaimer"}
    missing = required - summary.keys()
    if missing:
        return {
            "patient_id": patient_id,
            "error": f"Summary missing required keys: {sorted(missing)}",
            "disclaimer": "⚠️ Summary generation failed. Not a clinical decision.",
            "from_cache": False,
        }

    summary["patient_id"] = patient_id
    summary["from_cache"] = False
    # Don't cache mock summaries — they carry no real clinical content and
    # would suppress the real API call once a key is later configured.
    if not summary.get("is_mock"):
        _set_cached(key, patient_id, summary)
    return summary


def summarise_all(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for bundle in bundles:
        # Extract patient_id from identifier
        patient_id = bundle.get("id", "unknown").replace("bundle-", "")
        try:
            summary = summarise_bundle(patient_id, bundle)
        except Exception as e:
            summary = {
                "patient_id": patient_id,
                "error": str(e),
                "disclaimer": "⚠️ Summary generation failed. Not a clinical decision.",
            }
        summaries.append(summary)
    return summaries

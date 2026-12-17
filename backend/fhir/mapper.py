"""
FHIR R4B Normalization
Maps CleanPatient records to valid HL7 FHIR R4B resources and Bundles.
Uses fhir.resources.R4B for schema validation.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from ..ingestion.models import CleanPatient, CleanRecord, RecordType

# fhir.resources.R4B provides FHIR R4B Python models (not the default R5 package)
try:
    from fhir.resources.R4B.bundle import Bundle, BundleEntry, BundleEntryRequest
    from fhir.resources.R4B.codeableconcept import CodeableConcept
    from fhir.resources.R4B.coding import Coding
    from fhir.resources.R4B.diagnosticreport import DiagnosticReport
    from fhir.resources.R4B.documentreference import (
        DocumentReference,
        DocumentReferenceContent,
    )
    from fhir.resources.R4B.humanname import HumanName
    from fhir.resources.R4B.patient import Patient
    from fhir.resources.R4B.reference import Reference
    from fhir.resources.R4B.attachment import Attachment
    FHIR_AVAILABLE = True
except ImportError:
    FHIR_AVAILABLE = False


DB_PATH = Path(__file__).parent.parent.parent / "data" / "fhir_store.db"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _patient_fhir_id(patient_id: str) -> str:
    return hashlib.md5(patient_id.encode()).hexdigest()[:12]


def _record_fhir_id(record_id: str) -> str:
    return hashlib.md5(record_id.encode()).hexdigest()[:12]


def _gender_map(gender: str) -> str:
    return {"male": "male", "female": "female", "other": "other"}.get(gender, "unknown")


# ---------------------------------------------------------------------------
# Resource builders (dict-based for portability; validated via fhir.resources)
# ---------------------------------------------------------------------------

def build_patient_resource(patient: CleanPatient) -> dict[str, Any]:
    fhir_id = _patient_fhir_id(patient.patient_id)
    name_parts = patient.name.split(maxsplit=1)
    family = name_parts[-1] if name_parts else "Unknown"
    given = [name_parts[0]] if len(name_parts) > 1 else []

    return {
        "resourceType": "Patient",
        "id": fhir_id,
        "identifier": [
            {
                "system": "urn:oid:2.16.840.1.113883.4.6",
                "value": patient.patient_id,
            }
        ],
        "name": [{"family": family, "given": given or ["Unknown"]}],
        "gender": _gender_map(patient.gender.value),
        "birthDate": patient.dob.isoformat(),
    }


def build_diagnostic_report(record: CleanRecord, patient_fhir_id: str) -> dict[str, Any]:
    return {
        "resourceType": "DiagnosticReport",
        "id": _record_fhir_id(record.record_id),
        "status": record.status.value if record.status.value != "current" else "final",
        "code": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": "11502-2",
                    "display": "Laboratory report",
                }
            ],
            "text": "Diagnostic Report",
        },
        "subject": {"reference": f"Patient/{patient_fhir_id}"},
        "effectiveDateTime": record.date.isoformat(),
        "conclusion": record.content,
    }


def build_document_reference(record: CleanRecord, patient_fhir_id: str) -> dict[str, Any]:
    import base64
    content_b64 = base64.b64encode(record.content.encode()).decode()
    return {
        "resourceType": "DocumentReference",
        "id": _record_fhir_id(record.record_id),
        "status": "current",
        "type": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": "34117-2",
                    "display": "History and physical note",
                }
            ]
        },
        "subject": {"reference": f"Patient/{patient_fhir_id}"},
        "date": f"{record.date.isoformat()}T00:00:00Z",
        "content": [
            {
                "attachment": {
                    "contentType": "text/plain",
                    "data": content_b64,
                    "title": f"Document {record.record_id}",
                }
            }
        ],
    }


# ---------------------------------------------------------------------------
# Bundle builder
# ---------------------------------------------------------------------------

def build_bundle(patient: CleanPatient) -> dict[str, Any]:
    patient_fhir_id = _patient_fhir_id(patient.patient_id)
    entries: list[dict[str, Any]] = []

    # Patient entry
    pat_resource = build_patient_resource(patient)
    entries.append({
        "fullUrl": f"urn:uuid:{patient_fhir_id}",
        "resource": pat_resource,
        "request": {"method": "PUT", "url": f"Patient/{patient_fhir_id}"},
    })

    # Record entries
    for record in patient.records:
        if record.record_type == RecordType.DIAGNOSTIC_REPORT:
            resource = build_diagnostic_report(record, patient_fhir_id)
        else:
            resource = build_document_reference(record, patient_fhir_id)

        rec_id = _record_fhir_id(record.record_id)
        entries.append({
            "fullUrl": f"urn:uuid:{rec_id}",
            "resource": resource,
            "request": {
                "method": "PUT",
                "url": f"{resource['resourceType']}/{rec_id}",
            },
        })

    return {
        "resourceType": "Bundle",
        "id": f"bundle-{patient_fhir_id}",
        "type": "transaction",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "entry": entries,
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_bundle(bundle: dict[str, Any]) -> list[str]:
    """Validate bundle structure; returns list of error strings."""
    errors: list[str] = []
    if bundle.get("resourceType") != "Bundle":
        errors.append("Root resourceType must be 'Bundle'")
    if bundle.get("type") != "transaction":
        errors.append("Bundle type must be 'transaction'")
    for i, entry in enumerate(bundle.get("entry", [])):
        if "resource" not in entry:
            errors.append(f"Entry {i}: missing 'resource'")
        if "fullUrl" not in entry:
            errors.append(f"Entry {i}: missing 'fullUrl'")
        resource = entry.get("resource", {})
        if "resourceType" not in resource:
            errors.append(f"Entry {i}: resource missing 'resourceType'")
        if resource.get("resourceType") == "Patient":
            if not resource.get("name"):
                errors.append(f"Entry {i}: Patient missing 'name'")
            if not resource.get("birthDate"):
                errors.append(f"Entry {i}: Patient missing 'birthDate'")

    # Deep validation via fhir.resources if available
    if FHIR_AVAILABLE:
        for i, entry in enumerate(bundle.get("entry", [])):
            resource = entry.get("resource", {})
            rt = resource.get("resourceType", "")
            try:
                if rt == "Patient":
                    Patient.model_validate(resource)
                elif rt == "DiagnosticReport":
                    DiagnosticReport.model_validate(resource)
                elif rt == "DocumentReference":
                    DocumentReference.model_validate(resource)
            except Exception as e:
                errors.append(f"Entry {i} ({rt}) schema error: {e}")

    return errors


# ---------------------------------------------------------------------------
# SQLite store
# ---------------------------------------------------------------------------

def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fhir_bundles (
            patient_id TEXT PRIMARY KEY,
            bundle_json TEXT NOT NULL,
            validation_errors TEXT,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def store_bundle(patient_id: str, bundle: dict[str, Any], errors: list[str], db_path: Path = DB_PATH) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        INSERT OR REPLACE INTO fhir_bundles (patient_id, bundle_json, validation_errors, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            patient_id,
            json.dumps(bundle),
            json.dumps(errors),
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def load_bundle(patient_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT bundle_json FROM fhir_bundles WHERE patient_id = ?", (patient_id,)
    ).fetchone()
    conn.close()
    return json.loads(row[0]) if row else None


def load_all_bundles(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT bundle_json FROM fhir_bundles").fetchall()
    conn.close()
    return [json.loads(r[0]) for r in rows]


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------

def generate_validation_report(results: list[tuple[str, list[str]]]) -> str:
    lines = ["FHIR R4 Validation Report", "=" * 40]
    total_errors = 0
    for patient_id, errors in results:
        status = "✅ VALID" if not errors else f"❌ {len(errors)} ERROR(S)"
        lines.append(f"\nPatient {patient_id}: {status}")
        for err in errors:
            lines.append(f"  - {err}")
            total_errors += 1
    lines.append(f"\nTotal: {len(results)} bundles, {total_errors} errors")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def process_patients(patients: list[CleanPatient]) -> list[tuple[str, list[str]]]:
    """Build, validate, and store FHIR bundles. Returns validation results."""
    init_db()
    results: list[tuple[str, list[str]]] = []
    for patient in patients:
        bundle = build_bundle(patient)
        errors = validate_bundle(bundle)
        fhir_id = _patient_fhir_id(patient.patient_id)
        store_bundle(fhir_id, bundle, errors)
        results.append((patient.patient_id, errors))
    return results

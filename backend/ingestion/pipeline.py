"""
EHR Ingestion Pipeline
Handles JSON and CSV input, normalises messy data, produces CleanPatient records.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .models import (
    AuditEntry,
    CleanPatient,
    CleanRecord,
    GenderCode,
    RecordStatus,
    RecordType,
)

# ---------------------------------------------------------------------------
# Date normalisation
# ---------------------------------------------------------------------------

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d-%m-%Y",
    "%m-%d-%Y",
]


def parse_date(raw: str) -> date:
    """Try multiple date formats; raise ValueError if none match."""
    raw = raw.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Cannot parse date: {raw!r}")


# ---------------------------------------------------------------------------
# Field normalisers
# ---------------------------------------------------------------------------

_MRN_RE = re.compile(r"[^A-Z0-9]", re.IGNORECASE)


def normalise_mrn(raw: str) -> str:
    """Uppercase, strip non-alphanumeric, prefix MRN- if not present."""
    clean = _MRN_RE.sub("", raw).upper()
    if not clean.startswith("MRN"):
        clean = "MRN" + clean
    # Insert hyphen after MRN if absent
    if len(clean) > 3 and clean[3] != "-":
        clean = "MRN-" + clean[3:]
    return clean


def normalise_gender(raw: str) -> GenderCode:
    val = raw.strip().lower() if raw else ""
    if val in ("m", "male"):
        return GenderCode.MALE
    if val in ("f", "female"):
        return GenderCode.FEMALE
    if val in ("o", "other", "nb", "nonbinary", "non-binary"):
        return GenderCode.OTHER
    return GenderCode.UNKNOWN


def normalise_record_type(raw: str) -> RecordType:
    mapping = {
        "diagnosticreport": RecordType.DIAGNOSTIC_REPORT,
        "documentreference": RecordType.DOCUMENT_REFERENCE,
        "observation": RecordType.OBSERVATION,
    }
    return mapping.get(raw.strip().lower().replace(" ", ""), RecordType.DOCUMENT_REFERENCE)


def normalise_status(raw: str) -> RecordStatus:
    mapping = {
        "final": RecordStatus.FINAL,
        "current": RecordStatus.CURRENT,
        "preliminary": RecordStatus.PRELIMINARY,
    }
    return mapping.get(raw.strip().lower(), RecordStatus.UNKNOWN)


# ---------------------------------------------------------------------------
# Record builder
# ---------------------------------------------------------------------------

def build_record(raw: dict[str, Any]) -> CleanRecord:
    audit: list[AuditEntry] = []

    # record_id
    record_id = str(raw.get("record_id", "")).strip() or None

    # record_type
    raw_type = str(raw.get("type", raw.get("record_type", "DocumentReference")))
    rec_type = normalise_record_type(raw_type)
    if rec_type.value != raw_type:
        audit.append(AuditEntry(field="record_type", original=raw_type, normalized=rec_type.value, reason="Normalised record type"))

    # date
    raw_date = str(raw.get("date", raw.get("record_date", ""))).strip()
    try:
        rec_date = parse_date(raw_date)
    except ValueError:
        rec_date = date.today()
        audit.append(AuditEntry(field="date", original=raw_date, normalized=str(rec_date), reason="Unparseable date replaced with today"))

    if raw_date != str(rec_date):
        audit.append(AuditEntry(field="date", original=raw_date, normalized=str(rec_date), reason="Date format normalised to ISO-8601"))

    # content
    content = str(raw.get("content", "")).strip()
    if not content:
        content = "[No content provided]"
        audit.append(AuditEntry(field="content", original="", normalized=content, reason="Missing content replaced with placeholder"))

    # status
    raw_status = str(raw.get("status", "")).strip()
    status = normalise_status(raw_status)
    if status.value != raw_status:
        audit.append(AuditEntry(field="status", original=raw_status, normalized=status.value, reason="Status normalised"))

    return CleanRecord(
        record_id=record_id or f"GEN-{hash(content) & 0xFFFFFF:06X}",
        record_type=rec_type,
        date=rec_date,
        content=content,
        status=status,
        audit_log=audit,
    )


# ---------------------------------------------------------------------------
# Patient builder
# ---------------------------------------------------------------------------

def build_patient(raw: dict[str, Any], records: list[dict[str, Any]]) -> CleanPatient:
    audit: list[AuditEntry] = []

    # patient_id / MRN
    raw_id = str(raw.get("patient_id", "")).strip()
    pid = normalise_mrn(raw_id) if raw_id else f"MRN-UNK-{id(raw)}"
    if pid != raw_id:
        audit.append(AuditEntry(field="patient_id", original=raw_id, normalized=pid, reason="MRN normalised to canonical format"))

    # name
    name = str(raw.get("name", "")).strip() or "Unknown Patient"
    if not raw.get("name", "").strip():
        audit.append(AuditEntry(field="name", original="", normalized=name, reason="Missing name replaced with placeholder"))

    # DOB
    raw_dob = str(raw.get("dob", "")).strip()
    try:
        dob = parse_date(raw_dob)
    except ValueError:
        dob = date(1900, 1, 1)
        audit.append(AuditEntry(field="dob", original=raw_dob, normalized=str(dob), reason="Unparseable DOB replaced with sentinel"))
    if raw_dob != str(dob):
        audit.append(AuditEntry(field="dob", original=raw_dob, normalized=str(dob), reason="DOB format normalised"))

    # gender
    raw_gender = str(raw.get("gender", "")).strip()
    gender = normalise_gender(raw_gender)
    if gender.value != raw_gender.lower():
        audit.append(AuditEntry(field="gender", original=raw_gender, normalized=gender.value, reason="Gender code normalised"))

    clean_records = [build_record(r) for r in records]

    return CleanPatient(
        patient_id=pid,
        name=name,
        dob=dob,
        gender=gender,
        records=clean_records,
        audit_log=audit,
    )


# ---------------------------------------------------------------------------
# Ingestors
# ---------------------------------------------------------------------------

def ingest_json(path: Path) -> list[CleanPatient]:
    data = json.loads(path.read_text())
    patients: list[CleanPatient] = []
    for raw in data:
        records = raw.pop("records", [])
        patients.append(build_patient(raw, records))
    return patients


def ingest_csv(path: Path) -> list[CleanPatient]:
    """CSV format: one row per record, patient fields repeated per row."""
    groups: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid_raw = row.get("patient_id", "").strip()
            pid_key = normalise_mrn(pid_raw) if pid_raw else f"CSV-UNK-{len(groups)}"
            if pid_key not in groups:
                groups[pid_key] = (
                    {
                        "patient_id": pid_raw,
                        "name": row.get("name", ""),
                        "dob": row.get("dob", ""),
                        "gender": row.get("gender", ""),
                    },
                    [],
                )
            groups[pid_key][1].append(
                {
                    "record_id": row.get("record_id", ""),
                    "type": row.get("record_type", "DocumentReference"),
                    "date": row.get("record_date", ""),
                    "content": row.get("content", ""),
                    "status": row.get("status", ""),
                }
            )
    return [build_patient(demo, recs) for demo, recs in groups.values()]


def ingest(path: str | Path) -> list[CleanPatient]:
    """Auto-detect format and ingest."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        return ingest_json(p)
    if p.suffix.lower() in (".csv", ".txt"):
        return ingest_csv(p)
    raise ValueError(f"Unsupported file format: {p.suffix}")

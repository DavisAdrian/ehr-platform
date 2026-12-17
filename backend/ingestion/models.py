"""
Pydantic v2 models for clean, validated EHR intermediate representation.
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class GenderCode(str, Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"
    UNKNOWN = "unknown"


class RecordType(str, Enum):
    DIAGNOSTIC_REPORT = "DiagnosticReport"
    DOCUMENT_REFERENCE = "DocumentReference"
    OBSERVATION = "Observation"


class RecordStatus(str, Enum):
    FINAL = "final"
    CURRENT = "current"
    PRELIMINARY = "preliminary"
    UNKNOWN = "unknown"


class AuditEntry(BaseModel):
    field: str
    original: Any
    normalized: Any
    reason: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class CleanRecord(BaseModel):
    record_id: str
    record_type: RecordType
    date: date
    content: str
    status: RecordStatus
    audit_log: list[AuditEntry] = Field(default_factory=list)

    @field_validator("record_id", mode="before")
    @classmethod
    def ensure_record_id(cls, v: Any) -> str:
        if not v or str(v).strip() == "":
            return f"GEN-{uuid4().hex[:8].upper()}"
        return str(v).strip()


class CleanPatient(BaseModel):
    patient_id: str
    name: str
    dob: date
    gender: GenderCode
    records: list[CleanRecord] = Field(default_factory=list)
    audit_log: list[AuditEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def deduplicate_records(self) -> "CleanPatient":
        seen: set[str] = set()
        unique: list[CleanRecord] = []
        for rec in self.records:
            if rec.record_id not in seen:
                seen.add(rec.record_id)
                unique.append(rec)
            else:
                self.audit_log.append(
                    AuditEntry(
                        field="records",
                        original=rec.record_id,
                        normalized=None,
                        reason="Duplicate record_id removed",
                    )
                )
        self.records = unique
        return self

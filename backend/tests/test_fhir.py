"""
Unit tests for FHIR R4B normalization.
"""
import pytest
from datetime import date

from backend.ingestion.models import CleanPatient, CleanRecord, GenderCode, RecordType, RecordStatus
from backend.fhir.mapper import (
    build_patient_resource,
    build_diagnostic_report,
    build_document_reference,
    build_bundle,
    validate_bundle,
    _patient_fhir_id,
)


def make_patient(pid="MRN-00123", name="John Doe", dob=None, gender=GenderCode.MALE, records=None):
    return CleanPatient(
        patient_id=pid,
        name=name,
        dob=dob or date(1985, 3, 15),
        gender=gender,
        records=records or [],
    )


def make_record(record_id="REC-001", record_type=RecordType.DIAGNOSTIC_REPORT):
    return CleanRecord(
        record_id=record_id,
        record_type=record_type,
        date=date(2024, 1, 10),
        content="Test content for report",
        status=RecordStatus.FINAL,
    )


class TestPatientResource:
    def test_resource_type(self):
        patient = make_patient()
        r = build_patient_resource(patient)
        assert r["resourceType"] == "Patient"

    def test_gender_mapping(self):
        assert build_patient_resource(make_patient(gender=GenderCode.MALE))["gender"] == "male"
        assert build_patient_resource(make_patient(gender=GenderCode.FEMALE))["gender"] == "female"
        assert build_patient_resource(make_patient(gender=GenderCode.UNKNOWN))["gender"] == "unknown"

    def test_identifier_present(self):
        r = build_patient_resource(make_patient())
        assert any(i.get("value") == "MRN-00123" for i in r["identifier"])

    def test_birth_date_iso(self):
        r = build_patient_resource(make_patient(dob=date(1985, 3, 15)))
        assert r["birthDate"] == "1985-03-15"


class TestDiagnosticReport:
    def test_resource_type(self):
        patient = make_patient()
        rec = make_record()
        r = build_diagnostic_report(rec, _patient_fhir_id(patient.patient_id))
        assert r["resourceType"] == "DiagnosticReport"

    def test_subject_reference(self):
        pid = _patient_fhir_id("MRN-00123")
        r = build_diagnostic_report(make_record(), pid)
        assert r["subject"]["reference"] == f"Patient/{pid}"

    def test_conclusion_content(self):
        rec = make_record()
        r = build_diagnostic_report(rec, "abc")
        assert r["conclusion"] == rec.content


class TestBundleBuilder:
    def test_bundle_resource_type(self):
        patient = make_patient(records=[make_record()])
        bundle = build_bundle(patient)
        assert bundle["resourceType"] == "Bundle"
        assert bundle["type"] == "transaction"

    def test_bundle_has_patient_entry(self):
        patient = make_patient(records=[make_record()])
        bundle = build_bundle(patient)
        types = [e["resource"]["resourceType"] for e in bundle["entry"]]
        assert "Patient" in types

    def test_bundle_entry_count(self):
        records = [make_record(f"REC-{i}") for i in range(3)]
        patient = make_patient(records=records)
        bundle = build_bundle(patient)
        # 1 Patient + 3 records
        assert len(bundle["entry"]) == 4


class TestBundleValidation:
    def test_valid_bundle_no_errors(self):
        patient = make_patient(records=[make_record()])
        bundle = build_bundle(patient)
        errors = validate_bundle(bundle)
        assert errors == []

    def test_missing_resource_type(self):
        bundle = {"type": "transaction", "entry": []}
        errors = validate_bundle(bundle)
        assert any("resourceType" in e for e in errors)

    def test_missing_entry_resource(self):
        bundle = {"resourceType": "Bundle", "type": "transaction", "entry": [{"fullUrl": "urn:uuid:abc"}]}
        errors = validate_bundle(bundle)
        assert any("missing 'resource'" in e for e in errors)

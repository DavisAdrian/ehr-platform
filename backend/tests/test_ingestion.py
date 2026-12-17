"""
Unit tests for data ingestion and cleaning.
"""
import pytest
from datetime import date
from pathlib import Path
import json
import tempfile

from backend.ingestion.models import GenderCode, RecordStatus, RecordType
from backend.ingestion.pipeline import (
    parse_date,
    normalise_mrn,
    normalise_gender,
    normalise_status,
    build_patient,
    build_record,
    ingest_json,
    ingest_csv,
)


# ---------------------------------------------------------------------------
# Edge Case 1: Date format normalisation
# ---------------------------------------------------------------------------

class TestDateNormalisation:
    def test_iso_format(self):
        assert parse_date("1985-03-15") == date(1985, 3, 15)

    def test_us_slash_format(self):
        assert parse_date("03/22/1990") == date(1990, 3, 22)

    def test_slash_year_first(self):
        assert parse_date("1972/11/08") == date(1972, 11, 8)

    def test_long_month_name(self):
        assert parse_date("Jan 20, 2024") == date(2024, 1, 20)

    def test_invalid_date_raises(self):
        with pytest.raises(ValueError):
            parse_date("not-a-date")

    def test_record_with_bad_date_gets_today(self):
        raw = {"record_id": "R1", "type": "DiagnosticReport", "date": "baddate", "content": "test", "status": "final"}
        rec = build_record(raw)
        assert rec.date == date.today()
        assert any("Unparseable" in a.reason for a in rec.audit_log)


# ---------------------------------------------------------------------------
# Edge Case 2: MRN normalisation
# ---------------------------------------------------------------------------

class TestMRNNormalisation:
    def test_already_canonical(self):
        assert normalise_mrn("MRN-00123") == "MRN-00123"

    def test_lowercase_mrn(self):
        result = normalise_mrn("mrn00456")
        assert result == "MRN-00456"

    def test_no_prefix(self):
        result = normalise_mrn("00789")
        assert result.startswith("MRN-")

    def test_special_chars_stripped(self):
        result = normalise_mrn("MRN#001-23")
        assert "#" not in result

    def test_audit_log_records_change(self):
        raw = {"patient_id": "mrn00456", "name": "Jane Smith", "dob": "1990-03-22", "gender": "F"}
        patient = build_patient(raw, [])
        assert patient.patient_id == "MRN-00456"
        assert any("MRN" in a.reason for a in patient.audit_log)


# ---------------------------------------------------------------------------
# Edge Case 3: Duplicate record removal
# ---------------------------------------------------------------------------

class TestDuplicateRemoval:
    def test_duplicate_records_removed(self):
        raw_patient = {"patient_id": "MRN-00456", "name": "Jane Smith", "dob": "1990-03-22", "gender": "female"}
        records = [
            {"record_id": "REC-003", "type": "DiagnosticReport", "date": "2024-02-05", "content": "HbA1c: 7.8%", "status": "final"},
            {"record_id": "REC-003", "type": "DiagnosticReport", "date": "2024-02-05", "content": "Duplicate", "status": "final"},
        ]
        patient = build_patient(raw_patient, records)
        assert len(patient.records) == 1
        assert any("Duplicate" in a.reason for a in patient.audit_log)

    def test_unique_records_kept(self):
        raw_patient = {"patient_id": "MRN-00123", "name": "John Doe", "dob": "1985-03-15", "gender": "M"}
        records = [
            {"record_id": "REC-001", "type": "DiagnosticReport", "date": "2024-01-10", "content": "CBC results", "status": "final"},
            {"record_id": "REC-002", "type": "DocumentReference", "date": "2024-01-15", "content": "Chest X-Ray", "status": "current"},
        ]
        patient = build_patient(raw_patient, records)
        assert len(patient.records) == 2


# ---------------------------------------------------------------------------
# Edge Case 4: Gender normalisation
# ---------------------------------------------------------------------------

class TestGenderNormalisation:
    def test_male_variants(self):
        for v in ("M", "male", "Male", "MALE"):
            assert normalise_gender(v) == GenderCode.MALE

    def test_female_variants(self):
        for v in ("F", "female", "Female", "FEMALE"):
            assert normalise_gender(v) == GenderCode.FEMALE

    def test_empty_is_unknown(self):
        assert normalise_gender("") == GenderCode.UNKNOWN

    def test_missing_gender_in_patient(self):
        raw = {"patient_id": "MRN-01011", "name": "Maria Garcia", "dob": "1995-07-30", "gender": ""}
        patient = build_patient(raw, [])
        assert patient.gender == GenderCode.UNKNOWN
        assert any("gender" in a.field for a in patient.audit_log)


# ---------------------------------------------------------------------------
# Edge Case 5: Missing name handling
# ---------------------------------------------------------------------------

class TestMissingFields:
    def test_missing_name_replaced(self):
        raw = {"patient_id": "MRN-02003", "name": "", "dob": "1975-12-01", "gender": "F"}
        patient = build_patient(raw, [])
        assert patient.name == "Unknown Patient"
        assert any("name" in a.field for a in patient.audit_log)

    def test_missing_content_replaced(self):
        raw = {"record_id": "R1", "type": "DiagnosticReport", "date": "2024-01-01", "content": "", "status": "final"}
        rec = build_record(raw)
        assert rec.content == "[No content provided]"


# ---------------------------------------------------------------------------
# Edge Case 6: JSON ingestion end-to-end
# ---------------------------------------------------------------------------

class TestJSONIngestion:
    def test_ingest_sample_json(self, tmp_path):
        sample = [
            {
                "patient_id": "MRN-99001",
                "name": "Test Patient",
                "dob": "1990-01-01",
                "gender": "male",
                "records": [
                    {"record_id": "R1", "type": "DiagnosticReport", "date": "2024-01-01", "content": "Test", "status": "final"}
                ]
            }
        ]
        f = tmp_path / "test.json"
        f.write_text(json.dumps(sample))
        patients = ingest_json(f)
        assert len(patients) == 1
        assert patients[0].patient_id == "MRN-99001"
        assert len(patients[0].records) == 1

    def test_ingest_mixed_quality_json(self, tmp_path):
        sample = [
            {
                "patient_id": "mrn99002",       # lowercase MRN
                "name": "",                      # missing name
                "dob": "01/15/1985",            # non-ISO date
                "gender": "M",                   # short gender code
                "records": [
                    {"record_id": "R1", "type": "DiagnosticReport", "date": "2024-01-01", "content": "Lab", "status": "final"},
                    {"record_id": "R1", "type": "DiagnosticReport", "date": "2024-01-01", "content": "Duplicate lab", "status": "final"},
                ]
            }
        ]
        f = tmp_path / "messy.json"
        f.write_text(json.dumps(sample))
        patients = ingest_json(f)
        p = patients[0]
        assert p.patient_id == "MRN-99002"
        assert p.name == "Unknown Patient"
        assert p.dob == date(1985, 1, 15)
        assert p.gender == GenderCode.MALE
        assert len(p.records) == 1  # duplicate removed

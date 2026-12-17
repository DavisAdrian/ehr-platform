"""
Tests for the four fixes in summariser.py and mapper.py.
"""
import pytest
from unittest.mock import patch
from pathlib import Path


# ---------------------------------------------------------------------------
# Fix 1: fhir.resources.R4B is used for validation, not the default R5 package
# ---------------------------------------------------------------------------

class TestR4BValidation:
    def test_patient_class_is_r4b(self):
        """Patient imported in mapper must come from R4B, not the R5 default."""
        from backend.fhir import mapper
        assert mapper.FHIR_AVAILABLE, "fhir.resources.R4B must be installed"
        assert mapper.Patient.__module__ == "fhir.resources.R4B.patient"

    def test_diagnostic_report_class_is_r4b(self):
        from backend.fhir import mapper
        assert mapper.DiagnosticReport.__module__ == "fhir.resources.R4B.diagnosticreport"

    def test_document_reference_class_is_r4b(self):
        from backend.fhir import mapper
        assert mapper.DocumentReference.__module__ == "fhir.resources.R4B.documentreference"


# ---------------------------------------------------------------------------
# Fix 2a: Bundle timestamp is excluded from the cache key
# ---------------------------------------------------------------------------

class TestCacheKeyExcludesTimestamp:
    def test_different_timestamps_same_key(self):
        """Two bundles identical except for timestamp must hash to the same key."""
        from backend.ai.summariser import _cache_key

        bundle_a = {
            "resourceType": "Bundle",
            "type": "transaction",
            "timestamp": "2024-01-01T00:00:00Z",
            "entry": [{"resource": {"resourceType": "Patient", "id": "abc"}}],
        }
        bundle_b = {
            "resourceType": "Bundle",
            "type": "transaction",
            "timestamp": "2025-06-15T12:34:56.789Z",
            "entry": [{"resource": {"resourceType": "Patient", "id": "abc"}}],
        }
        assert _cache_key("P-001", bundle_a) == _cache_key("P-001", bundle_b)

    def test_changed_entry_produces_different_key(self):
        """A bundle with a different entry must produce a different key."""
        from backend.ai.summariser import _cache_key

        base = {
            "resourceType": "Bundle",
            "type": "transaction",
            "timestamp": "2024-01-01T00:00:00Z",
            "entry": [{"resource": {"resourceType": "Patient", "id": "abc"}}],
        }
        changed = {
            "resourceType": "Bundle",
            "type": "transaction",
            "timestamp": "2024-01-01T00:00:00Z",   # same timestamp
            "entry": [{"resource": {"resourceType": "Patient", "id": "xyz"}}],  # different
        }
        assert _cache_key("P-001", base) != _cache_key("P-001", changed)


# ---------------------------------------------------------------------------
# Fix 2b: Mock summaries are not written to the cache
# ---------------------------------------------------------------------------

class TestMockSummaryNotCached:
    def test_mock_not_stored(self, tmp_path, monkeypatch):
        """With no API key the mock summary must not be persisted to the cache."""
        from backend.ai import summariser

        monkeypatch.setattr(summariser, "CACHE_DB", tmp_path / "cache.db")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        bundle = {
            "resourceType": "Bundle",
            "type": "transaction",
            "timestamp": "2024-01-01T00:00:00Z",
            "entry": [],
        }
        result = summariser.summarise_bundle("P-mock", bundle)
        assert result.get("is_mock") is True

        # Cache must be empty
        summariser._init_cache()
        cached = summariser._get_cached(summariser._cache_key("P-mock", bundle))
        assert cached is None

    def test_real_summary_is_cached(self, tmp_path, monkeypatch):
        """A real (non-mock) summary must still be written to the cache."""
        from backend.ai import summariser

        monkeypatch.setattr(summariser, "CACHE_DB", tmp_path / "cache.db")

        fake_summary = {
            "chief_concern": "test",
            "key_diagnoses": [],
            "recent_records": [],
            "flagged_anomalies": [],
            "disclaimer": "⚠️ AI-generated",
            "word_count": 10,
        }
        monkeypatch.setattr(summariser, "_call_claude", lambda text, pid: dict(fake_summary))

        bundle = {
            "resourceType": "Bundle",
            "type": "transaction",
            "timestamp": "2024-01-01T00:00:00Z",
            "entry": [],
        }
        result = summariser.summarise_bundle("P-real", bundle)
        assert result.get("from_cache") is False

        cached = summariser._get_cached(summariser._cache_key("P-real", bundle))
        assert cached is not None


# ---------------------------------------------------------------------------
# Fix 3: Summary with missing required keys is treated as a failure
# ---------------------------------------------------------------------------

class TestMissingRequiredKeys:
    def _run(self, monkeypatch, tmp_path, partial_summary: dict) -> dict:
        from backend.ai import summariser
        monkeypatch.setattr(summariser, "CACHE_DB", tmp_path / "cache.db")
        monkeypatch.setattr(summariser, "_call_claude", lambda text, pid: dict(partial_summary))
        bundle = {
            "resourceType": "Bundle",
            "type": "transaction",
            "timestamp": "2024-01-01T00:00:00Z",
            "entry": [],
        }
        return summariser.summarise_bundle("P-bad", bundle)

    def test_missing_all_keys_returns_error(self, monkeypatch, tmp_path):
        result = self._run(monkeypatch, tmp_path, {"disclaimer": "ok"})
        assert "error" in result
        assert "chief_concern" in result["error"]

    def test_missing_one_key_returns_error(self, monkeypatch, tmp_path):
        """Even a single missing required key must produce an error."""
        partial = {
            "chief_concern": "chest pain",
            "key_diagnoses": ["ACS"],
            "recent_records": [],
            # flagged_anomalies missing
            "disclaimer": "⚠️ AI",
            "word_count": 5,
        }
        result = self._run(monkeypatch, tmp_path, partial)
        assert "error" in result
        assert "flagged_anomalies" in result["error"]

    def test_missing_key_result_not_cached(self, monkeypatch, tmp_path):
        """Error results must not be written to the cache."""
        from backend.ai import summariser
        result = self._run(monkeypatch, tmp_path, {"disclaimer": "only"})
        assert "error" in result
        summariser._init_cache()
        cached = summariser._get_cached(
            summariser._cache_key("P-bad", {
                "resourceType": "Bundle", "type": "transaction",
                "timestamp": "2024-01-01T00:00:00Z", "entry": [],
            })
        )
        assert cached is None

    def test_complete_summary_not_error(self, monkeypatch, tmp_path):
        """A fully populated summary must not be treated as a failure."""
        complete = {
            "chief_concern": "chest pain",
            "key_diagnoses": ["ACS"],
            "recent_records": ["ECG 2024-01-10"],
            "flagged_anomalies": [],
            "disclaimer": "⚠️ AI",
            "word_count": 10,
        }
        result = self._run(monkeypatch, tmp_path, complete)
        assert "error" not in result
        assert result["chief_concern"] == "chest pain"

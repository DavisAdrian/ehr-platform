# EHR Media Intelligence Platform — Write-Up

**Candidate:** Adrian

---

## Tradeoffs Made and Why

**ChromaDB over FAISS** — ChromaDB offers a simpler Python API, built-in persistence, and metadata filtering without requiring native compilation. FAISS is faster at scale but adds operational complexity unsuitable for a local prototype. ChromaDB's `PersistentClient` gave zero-configuration disk persistence.

**Claude Haiku over Sonnet/Opus for summarization** — Haiku is substantially cheaper per token while producing clinically adequate summaries for structured text extraction. The 200-word constraint further reduces cost. Sonnet would improve nuance in complex multi-morbidity cases but wasn't warranted for a demo pipeline.

**Dict-based FHIR resource construction with `fhir.resources.R4B` validation** — Building resources as plain dicts first and validating via `fhir.resources.R4B` model_validate() allows flexible construction while still catching schema violations. The explicit R4B subpackage is used rather than the default, which targets FHIR R5. A pure model-first approach would be cleaner but harder to adapt to heterogeneous input shapes.

**SQLite for both FHIR store and summary cache** — No external database dependency; works out of the box and is appropriate for 50-record demo scale. The summary cache is keyed by `sha256(patient_id + json(bundle_without_timestamp))` — the bundle's `timestamp` field is excluded because `build_bundle` sets it to `utcnow()` on every call, which would otherwise cause a cache miss on every pipeline run. Mock summaries (generated when no API key is set) are never written to the cache so that a real API call is made once a key is configured.

**Single-file React frontend** — No build toolchain (no Vite, no webpack). The CDN approach means the frontend opens in a browser without `npm install`. Tradeoff: no TypeScript, no code splitting.

---

## What I Would Improve With More Time

- **Auth layer** — HIPAA-compliant EHR tooling requires role-based access control. A JWT middleware with clinician roles would be the first addition.
- **Streaming summaries** — Use Claude's streaming API to render summaries token-by-token in the UI rather than blocking on the full response.
- **Proper FHIR server** — Replace SQLite with HAPI FHIR or Azure Health Data Services for real Bundle storage, search parameters, and conformance validation.
- **Async pipeline** — Run ingestion, FHIR mapping, summarization, and indexing as background tasks (Celery or FastAPI BackgroundTasks) with WebSocket progress updates.
- **Re-ranking** — Add a cross-encoder re-ranker (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) on top of bi-encoder retrieval for better precision.
- **Evaluation harness** — Sample 20 records, have a clinician rate summary accuracy, and compute agreement scores to track prompt engineering quality over time.

---

## FHIR and Clinical Concepts Researched

**HL7 FHIR R4B resource types:**
- `Patient` — demographics, identifiers (MRN via OID `2.16.840.1.113883.4.6`), name (HumanName), gender codes (male/female/other/unknown per FHIR spec)
- `DiagnosticReport` — status codes (registered/partial/preliminary/final), LOINC code `11502-2` for laboratory reports, `effectiveDateTime` vs `effectivePeriod`
- `DocumentReference` — status (current/superseded), content attachment with base64 data, LOINC `34117-2` for H&P notes

**Bundle types** — `transaction` type requires `entry.request` (method + url) for each resource; `collection` type does not. Chose `transaction` to allow server-side upserts.

**Clinical terminology encountered:**
- HbA1c, FEV1/FVC, CBC, TSH/Free T4 — lab panels and their normal ranges
- PCI (percutaneous coronary intervention), LAD (left anterior descending artery), EF (ejection fraction)
- Glomerulonephritis, hypothyroidism, Type 2 DM — ICD-10 diagnostic categories

---

## How I Validated AI Summary Quality

1. **Structural validation** — Summaries are prompted to return strict JSON with required keys (`chief_concern`, `key_diagnoses`, `recent_records`, `flagged_anomalies`, `disclaimer`). A response missing any of these keys is treated as a failure and returns an error dict rather than a partial result; it is not cached.
2. **Word count enforcement** — The system prompt explicitly constrains summaries to under 200 words; the `word_count` field in the response lets the application verify compliance.
3. **Grounding check** — Summaries are prompted to never fabricate details not in the source records. Spot-checking against the synthetic records confirmed the model stayed grounded (e.g., correctly reporting HbA1c of 7.8%, EF of 45%).
4. **Disclaimer enforcement** — Every summary path (live API, mock, error) appends the AI-generated disclaimer. This is verified in the response model and displayed prominently in the UI.
5. **Cache integrity** — The cache key hashes `patient_id + bundle_entries` (timestamp excluded), so any record change invalidates and regenerates the summary. Mock summaries are never cached.

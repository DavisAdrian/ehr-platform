# EHR Media Intelligence Platform

An AI-powered pipeline for ingesting, normalizing, summarizing, and searching unstructured EHR records.

## Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11+, FastAPI, Pydantic v2 |
| FHIR | fhir.resources.R4B (R4B validation) |
| AI | Claude API (`claude-haiku-4-5-20251001`) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB (persistent) |
| Database | SQLite (FHIR bundles + summary cache) |
| Frontend | React 18, Tailwind CSS (CDN), Vanilla Fetch |

---

## Setup

### 1. Clone & install

```bash
git clone <repo-url>
cd ehr-platform
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # Linux/Mac
set ANTHROPIC_API_KEY=sk-ant-...      # Windows
```

> Without a key the system still works — AI summaries are replaced with structured mock outputs flagged clearly as non-clinical.

### 3. Run the backend

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open the frontend

Open `frontend/index.html` in a browser (no build step needed — uses CDN React + Tailwind).

### 5. Run the pipeline

Click **▶ Run Pipeline** in the UI, or call the API directly:

```bash
curl -X POST http://localhost:8000/pipeline/run
```

### 6. Run tests

```bash
pytest
```

---

## Architecture

```
ehr-platform/
├── backend/
│   ├── ingestion/       # JSON + CSV ingestor, Pydantic models, audit log
│   ├── fhir/            # FHIR R4B mapper, Bundle builder, SQLite store
│   ├── ai/              # Claude API summariser, SQLite cache
│   ├── search/          # ChromaDB indexing, semantic search
│   └── tests/           # pytest unit tests
├── data/
│   ├── samples/         # Synthetic EHR data (JSON + CSV)
│   ├── fhir_store.db    # FHIR Bundles (auto-created)
│   ├── summary_cache.db # AI summary cache (auto-created)
│   └── chroma_store/    # ChromaDB embeddings (auto-created)
├── frontend/
│   └── index.html       # React + Tailwind SPA
├── main.py              # FastAPI application
├── requirements.txt
├── pyproject.toml
└── conftest.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/pipeline/run` | Run full ingestion → FHIR → summarize → index |
| POST | `/search` | Semantic search with filters |
| GET | `/patients` | List all patients |
| GET | `/patients/{id}/bundle` | Get FHIR Bundle |
| GET | `/patients/{id}/summary` | Get AI clinical summary |
| GET | `/validation/report` | FHIR validation report |
| GET | `/health` | Health check |

### Search Request

```json
{
  "query": "diabetes HbA1c",
  "top_k": 5,
  "resource_type": "DiagnosticReport",
  "date_from": "2024-01-01",
  "date_to": "2024-12-31"
}
```

---

## Sample Data

`data/samples/` contains **synthetic, non-real patient data** demonstrating:
- Inconsistent date formats (`03/22/1990`, `1972/11/08`, `Jan 20, 2024`)
- Non-canonical MRN formats (`mrn00456`, `00789`)
- Missing fields (empty name, gender)
- Duplicate records (same `record_id`)
- Mixed gender codes (`M`, `male`, `female`, `F`, `""`)

> ⚠️ No real patient data is included in this repository.

---

## Design Decisions

See `write-up.md` for full tradeoffs, research notes, and improvement ideas.

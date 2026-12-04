# MemoryMesh: Conflict-Aware Long-Term AI Memory

**MemoryMesh** is an intelligent, conflict-aware, bitemporal AI memory platform designed to move beyond naive `Store → Retrieve → Generate` pipelines.

It evaluates incoming information against existing knowledge using hybrid reasoning (LLM-assisted extraction, deterministic rules, and semantic embeddings). It preserves historical truth, isolates contexts, detects genuine contradictions, tracks source provenance, and identifies downstream dependency impacts.

## Live Demo

**Try MemoryMesh here:** [MemoryMesh – Live Application](https://memorymesh-ai.streamlit.app/)

Explore conflict-aware long-term AI memory, including memory updates, context-aware coexistence, contradiction detection, semantic search, temporal history, and provenance tracking.

---

## Key Capabilities

### 1. Core Memory Decision Engine (7 Decisions)

- `ADD`: Stores genuinely new information.
- `UPDATE`: Supersedes an outdated active fact while preserving its historical record.
- `COEXIST`: Retains claims valid in different contexts or historical periods.
- `DUPLICATE`: Detects exact and semantic duplicates and supports corroboration from independent sources.
- `CONFLICT`: Detects incompatible, temporally overlapping claims in the same context and queues them for resolution.
- `REJECT`: Rejects invalid inputs, impossible temporal intervals, or unreliable claims that contradict verified facts.
- `NEEDS_REVIEW`: Flags ambiguous, hedged, or low-confidence claims for human verification.

### 2. Bitemporal Reasoning System

Tracks two separate dimensions of time:

- **Valid Time:** `valid_from`, `valid_to`
- **Transaction Time:** `recorded_at`, `superseded_at`, `superseded_by`

The system supports current-state, historical (`previously`), and point-in-time (`as_of`) queries without inventing dates that were not provided.

### 3. Context-Aware Contradiction Engine

Distinguishes genuine contradictions from context-specific differences across:

- Environment
- Project
- Location
- Department
- Application
- User
- Organization
- Time period

### 4. Provenance and Confidence Tracker

Maintains information about:

- Original statement
- Source type and source ID
- Source timestamp and recorded timestamp
- Extraction confidence
- Source reliability
- Verification status
- Explicit versus inferred origin
- Supporting and challenging evidence

### 5. Memory Knowledge Graph (NetworkX)

Represents memory relationships through graph nodes and edges.

**Nodes:** Entity, Memory, Source, Event, Project, Context.

**Edges:** `HAS_ATTRIBUTE`, `SUPERSEDED_BY`, `CONTRADICTS`, `SUPPORTED_BY`, `DERIVED_FROM`, `DEPENDS_ON`, `COEXISTS_WITH`, `BELONGS_TO`.

Includes an interactive offline HTML5/Canvas graph explorer built from SQLite and NetworkX state.

### 6. Dependency Intelligence

Identifies downstream dependencies when foundational technologies or attributes change.

For example, when Project Alpha migrates from PostgreSQL to MongoDB, the system flags that a Reporting Service depends on PostgreSQL without silently modifying the dependent record.

### 7. Context-Aware Hybrid Retrieval

Combines:

- Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS cosine similarity search
- Entity matching
- Attribute matching
- Temporal filtering
- Context scoping
- Provenance weighting
- Uncertainty reporting

---

## Architecture

```text
memorymesh/
├── app.py
├── README.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── src/
│   └── memorymesh/
│       ├── __init__.py
│       ├── config.py
│       ├── logging_utils.py
│       ├── models.py
│       ├── database.py
│       ├── embeddings.py
│       ├── extractor.py
│       ├── temporal.py
│       ├── provenance.py
│       ├── contradiction.py
│       ├── decision_engine.py
│       ├── graph_engine.py
│       ├── dependency.py
│       ├── retrieval.py
│       ├── engine.py
│       ├── demo.py
│       ├── evaluation.py
│       └── ui/
│           ├── __init__.py
│           ├── components.py
│           └── views.py
└── tests/
    ├── conftest.py
    ├── test_ui_smoke.py
    ├── test_database_and_demo.py
    ├── test_temporal.py
    ├── test_delete_memory.py
    ├── test_provenance.py
    ├── test_graph_and_dependencies.py
    ├── test_extractor.py
    ├── test_retrieval.py
    ├── test_decision_engine.py
    └── test_benchmark_50_scenarios.py
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.10+ |
| Dashboard | Streamlit |
| Database | SQLite |
| Data Validation | Pydantic v2 |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS (`IndexFlatIP`) |
| Optional Local LLM | Ollama (`qwen2.5:1.5b`) |
| Knowledge Graph | NetworkX |
| Testing | Pytest |

**Extraction fallback:** If Ollama is unavailable, MemoryMesh automatically uses its deterministic NLP extraction fallback.

---

## Installation and Setup (Windows)

### 1. Download the Project

 download the project ZIP, then open PowerShell in the project directory containing `app.py`:

```powershell
cd "C:\path\to\MemoryMesh_final\memorymesh"
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```



### 5. Run Automated Tests

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pytest -v
```

### 6. Launch the Streamlit Dashboard

```powershell
python -m streamlit run app.py --server.port 8503
```

Open the local URL displayed in the terminal (typically `http://localhost:8503`).

---

## Optional: Enable Local Ollama

MemoryMesh can optionally use a local Ollama model for hybrid extraction:

```powershell
ollama pull qwen2.5:1.5b
ollama serve
```

The application falls back to deterministic NLP extraction when Ollama is unavailable.

---

## Hackathon Demo and Evaluation

MemoryMesh includes a 10-step live demonstration, **Quick-Fill Demo Presets** on the `Add Memory` page (*Migration Update*, *Testing Coexist*, *Conflicting Claim*), and a 57-scenario automated benchmark comparing MemoryMesh against an Append-Only memory baseline.

Run via CLI:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m memorymesh.demo
python -m memorymesh.evaluation
```

Or run directly in the Streamlit dashboard:

1. Open the **Hackathon Demo** page and click **Run Complete 10-Step Live Demo**.
2. Open **Add Memory** and try the **Quick-Fill Demo Presets** to preview decisions before committing.
3. Explore **Conflict Center**, **Memory Graph**, **Timeline Explorer**, and **Semantic Search**.
4. Open **Evaluation Dashboard** and click **Run Full 57-Scenario Benchmark Suite** to view live accuracy, F1, latency, and baseline comparison metrics.

---

## Dashboard Features

1. Overview Dashboard
2. Hackathon Demo
3. Add Memory *(with Quick-Fill Demo Presets & Preview-Before-Commit)*
4. Delete Memory *(Memory Management with soft-delete & audit trail)*
5. Decision Intelligence
6. Conflict Center
7. Memory Graph
8. Timeline Explorer
9. Semantic Search
10. Provenance Explorer
11. Evaluation Dashboard

---

## Testing

The automated Pytest suite covers:

- UI smoke tests
- Database and demo functionality
- Temporal reasoning
- Memory deletion
- Provenance tracking
- Graph and dependency intelligence
- Information extraction
- Semantic retrieval
- Decision engine behavior
- 57-scenario benchmark validation

Run the complete test suite:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pytest -v
```

---

## Project Objective

The goal of MemoryMesh is to build a more reliable long-term memory layer for AI applications. Instead of simply storing and retrieving information, MemoryMesh evaluates whether new information is genuinely new, an update, a duplicate, a contradiction, or something requiring human review—preserving historical knowledge, improving context-aware retrieval, maintaining source accountability, and making memory decisions transparent.

---

**MemoryMesh — Building reliable, context-aware, conflict-resilient memory for AI systems.**
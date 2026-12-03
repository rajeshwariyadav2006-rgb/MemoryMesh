# MemoryMesh: Conflict-Aware Long-Term AI Memory

**MemoryMesh** is an intelligent, conflict-aware, bitemporal AI memory platform designed to move beyond naive `Store â†’ Retrieve â†’ Generate` pipelines. It evaluates incoming information against existing knowledge using hybrid reasoning (LLM-assisted + deterministic rules + semantic embeddings), preserving historical truth, isolating contexts, detecting genuine contradictions, tracking full source provenance, and surfacing downstream dependency impacts.

---

## Key Capabilities

1. **Core Memory Decision Engine (7 Decisions)**
   - `ADD`: Store genuinely new information.
   - `UPDATE`: Supersede an outdated active fact while preserving its full historical record.
   - `COEXIST`: Retain claims valid in disjoint or specialized contexts (e.g., `production` vs `testing`) or earlier out-of-order historical windows.
   - `DUPLICATE`: Detect exact and semantic duplicates and corroborate existing memories when reported by independent sources.
   - `CONFLICT`: Detect incompatible, temporally overlapping claims in the same context and queue them for resolution.
   - `REJECT`: Reject invalid inputs, impossible temporal intervals, or unverified low-reliability rumors contradicting verified facts.
   - `NEEDS_REVIEW`: Flag ambiguous, hedged, or low-confidence claims for human verification.

2. **Bitemporal Reasoning System**
   - Tracks **Valid Time** (`valid_from`, `valid_to`) separately from **Transaction Time** (`recorded_at`, `superseded_at`, `superseded_by`).
   - Never invents `valid_from` or `valid_to` dates that were not provided.
   - Supports current-state, historical (`previously`), and point-in-time (`as_of`) queries.

3. **Context-Aware Contradiction Engine**
   - Distinguishes genuine contradictions from context-scoped differences across `environment`, `project`, `location`, `department`, `application`, `user`, `organization`, and `time_period`.

4. **Provenance & Confidence Tracker**
   - Retains original statement, source type, source ID, source timestamp, recorded timestamp, extraction confidence, source reliability, verification status, explicit vs. inferred origin, and supporting/challenging evidence.

5. **Memory Knowledge Graph (NetworkX)**
   - Nodes: `Entity`, `Memory`, `Source`, `Event`, `Project`, `Context`.
   - Edges: `HAS_ATTRIBUTE`, `SUPERSEDED_BY`, `CONTRADICTS`, `SUPPORTED_BY`, `DERIVED_FROM`, `DEPENDS_ON`, `COEXISTS_WITH`, `BELONGS_TO`.
   - Interactive offline HTML5/Canvas graph explorer built directly from SQLite + NetworkX state.

6. **Dependency Intelligence**
   - Detects downstream dependent memories when foundational technologies or attributes change (e.g., `Project Alpha` migrating `PostgreSQL â†’ MongoDB` flags `Reporting Service depends on PostgreSQL`) without silently altering dependent records.

7. **Context-Aware Hybrid Retrieval**
   - Combines SentenceTransformers (`all-MiniLM-L6-v2`) + FAISS cosine search with entity matching, attribute matching, temporal filtering, context scoping, provenance weighting, and uncertainty reporting.

---

## Architecture

```
memorymesh/
â”œâ”€â”€ app.py                              # Streamlit dashboard entrypoint
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ pyproject.toml
â”œâ”€â”€ .env.example
â”œâ”€â”€ src/memorymesh/
â”‚   â”œâ”€â”€ config.py                       # Environment & threshold configuration
â”‚   â”œâ”€â”€ models.py                       # Pydantic v2 domain models
â”‚   â”œâ”€â”€ database.py                     # Transactional SQLite persistence
â”‚   â”œâ”€â”€ embeddings.py                   # SentenceTransformers + FAISS IndexFlatIP
â”‚   â”œâ”€â”€ extractor.py                    # Hybrid Ollama (Qwen 2.5 1.5B) + deterministic NLP extractor
â”‚   â”œâ”€â”€ temporal.py                     # Bitemporal status & chronology engine
â”‚   â”œâ”€â”€ provenance.py                   # Source trust, corroboration & confidence breakdown
â”‚   â”œâ”€â”€ contradiction.py                # Context-aware pairwise claim comparison
â”‚   â”œâ”€â”€ decision_engine.py              # 7-way Core Memory Decision Engine
â”‚   â”œâ”€â”€ graph_engine.py                 # NetworkX Knowledge Graph builder
â”‚   â”œâ”€â”€ dependency.py                   # Downstream dependency cascade analyzer
â”‚   â”œâ”€â”€ retrieval.py                    # Context- & time-aware hybrid QA retriever
â”‚   â”œâ”€â”€ engine.py                       # MemoryMesh orchestrator facade
â”‚   â”œâ”€â”€ demo.py                         # 10-step live hackathon demonstration
â”‚   â”œâ”€â”€ evaluation.py                   # 57-scenario benchmark + AppendOnlyBaseline comparison
â”‚   â””â”€â”€ ui/
â”‚       â”œâ”€â”€ components.py               # Badges & interactive offline NetworkX graph canvas
â”‚       â””â”€â”€ views.py                    # Dashboard pages + Hackathon Demo view
â””â”€â”€ tests/                              # Automated Pytest unit, integration & benchmark tests
```

---

## Technology Stack

- **Language:** Python 3.10+
- **Dashboard:** Streamlit
- **Persistence:** SQLite (transactional)
- **Validation:** Pydantic v2
- **Embeddings & Vector Search:** Sentence Transformers (`all-MiniLM-L6-v2`) + FAISS (`IndexFlatIP`)
- **Local LLM (Optional Hybrid Extraction):** Ollama (`qwen2.5:1.5b`) with automatic deterministic NLP fallback
- **Knowledge Graph:** NetworkX
- **Testing:** Pytest

---

## Windows PowerShell Setup & Verification

### 1. Install Dependencies
```powershell
cd "C:\path\to\MemoryMesh_final\memorymesh"
Copy-Item .env.example .env
pip install -r requirements.txt
```

### 2. Optional: Enable Local Ollama (Qwen 2.5 1.5B)
If Ollama is installed locally:
```powershell
ollama pull qwen2.5:1.5b
ollama serve
```
*(MemoryMesh automatically falls back to its deterministic NLP extractor if Ollama is offline.)*

### 3. Run Automated Tests (Pytest)
```powershell
$env:PYTHONPATH = "$PWD\src"
pytest -v
```

### 4. Run CLI 10-Step Hackathon Demo & 57-Scenario Benchmark
```powershell
$env:PYTHONPATH = "$PWD\src"
python -m memorymesh.demo
python -m memorymesh.evaluation
```

### 5. Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```
Then open **Hackathon Demo** in the sidebar and click **Run Complete 10-Step Live Demo** to populate and inspect all dashboard sections live.


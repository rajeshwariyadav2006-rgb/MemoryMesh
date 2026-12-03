"""SQLite persistence layer with transactional integrity for MemoryMesh."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from memorymesh.models import (
    ContradictionRecord,
    DependencyImpact,
    GraphEdge,
    IngestionDecision,
    MemoryNode,
    MemoryStatus,
    utc_now,
)


class MemoryDatabase:
    """Transactional SQLite store for memories, decisions, conflicts, edges, and impacts."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    attribute TEXT NOT NULL,
                    value TEXT NOT NULL,
                    status TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    recorded_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_subject_attr
                    ON memories (subject, attribute);
                CREATE INDEX IF NOT EXISTS idx_memories_status
                    ON memories (status);

                CREATE TABLE IF NOT EXISTS decisions (
                    id TEXT PRIMARY KEY,
                    decision TEXT NOT NULL,
                    requires_human_review INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS contradictions (
                    id TEXT PRIMARY KEY,
                    incoming_memory_id TEXT NOT NULL,
                    existing_memory_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detected_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS graph_edges (
                    id TEXT PRIMARY KEY,
                    source_node_id TEXT NOT NULL,
                    target_node_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dependency_impacts (
                    id TEXT PRIMARY KEY,
                    source_memory_id TEXT NOT NULL,
                    dependent_memory_id TEXT NOT NULL,
                    impact_status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    action TEXT NOT NULL,
                    memory_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    detail TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    def reset(self) -> None:
        """Clear all tables atomically inside a transaction."""
        with self._conn:
            self._conn.executescript(
                """
                DELETE FROM audit_events;
                DELETE FROM dependency_impacts;
                DELETE FROM graph_edges;
                DELETE FROM contradictions;
                DELETE FROM decisions;
                DELETE FROM memories;
                """
            )

    def transaction(self) -> sqlite3.Connection:
        """Return connection context manager for explicit atomic transactions."""
        return self._conn

    def upsert_memory(self, memory: MemoryNode, commit: bool = True) -> None:
        sql = """
            INSERT INTO memories (
                id, subject, attribute, value, status, source_id, source_type,
                confidence, recorded_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                subject = excluded.subject,
                attribute = excluded.attribute,
                value = excluded.value,
                status = excluded.status,
                source_id = excluded.source_id,
                source_type = excluded.source_type,
                confidence = excluded.confidence,
                recorded_at = excluded.recorded_at,
                payload_json = excluded.payload_json
        """
        params = (
            memory.id,
            memory.claim.subject.lower(),
            memory.claim.attribute.lower(),
            memory.claim.value,
            memory.status.value,
            memory.provenance.source_id,
            memory.provenance.source_type.value,
            memory.confidence,
            memory.temporal.recorded_at.isoformat(),
            memory.model_dump_json(),
        )
        if commit:
            with self._conn:
                self._conn.execute(sql, params)
        else:
            self._conn.execute(sql, params)

    def get_memory(self, memory_id: str) -> Optional[MemoryNode]:
        row = self._conn.execute(
            "SELECT payload_json FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return MemoryNode.model_validate_json(row["payload_json"])

    def soft_delete_memory(self, memory_id: str, source_id: str = "user:dashboard") -> Optional[MemoryNode]:
        """Mark a memory as deleted while preserving its record and audit history."""
        memory = self.get_memory(memory_id)
        if memory is None or memory.status == MemoryStatus.DELETED:
            return None
        memory.status = MemoryStatus.DELETED
        memory.metadata = {**memory.metadata, "deleted_at": utc_now().isoformat()}
        with self._conn:
            self.upsert_memory(memory, commit=False)
            self.log_audit(
                action="SOFT_DELETE",
                memory_id=memory_id,
                source_id=source_id,
                detail="Memory soft-deleted from the dashboard; original record and provenance retained.",
                commit=False,
            )
        return memory

    def list_memories(self, status: Optional[str] = None) -> list[MemoryNode]:
        if status is not None:
            rows = self._conn.execute(
                "SELECT payload_json FROM memories WHERE status = ? ORDER BY recorded_at ASC",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT payload_json FROM memories ORDER BY recorded_at ASC"
            ).fetchall()
        return [MemoryNode.model_validate_json(r["payload_json"]) for r in rows]

    def save_decision(self, decision: IngestionDecision, commit: bool = True) -> None:
        sql = """
            INSERT OR REPLACE INTO decisions (
                id, decision, requires_human_review, created_at, payload_json
            ) VALUES (?, ?, ?, ?, ?)
        """
        params = (
            decision.decision_id,
            decision.decision.value,
            1 if decision.requires_human_review else 0,
            decision.created_at.isoformat(),
            decision.model_dump_json(),
        )
        if commit:
            with self._conn:
                self._conn.execute(sql, params)
        else:
            self._conn.execute(sql, params)

    def list_decisions(self, limit: int = 200) -> list[IngestionDecision]:
        rows = self._conn.execute(
            "SELECT payload_json FROM decisions ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [IngestionDecision.model_validate_json(r["payload_json"]) for r in rows]

    def upsert_contradiction(self, record: ContradictionRecord, commit: bool = True) -> None:
        sql = """
            INSERT INTO contradictions (
                id, incoming_memory_id, existing_memory_id, status, detected_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status = excluded.status,
                payload_json = excluded.payload_json
        """
        params = (
            record.id,
            record.incoming_memory_id,
            record.existing_memory_id,
            record.status,
            record.detected_at.isoformat(),
            record.model_dump_json(),
        )
        if commit:
            with self._conn:
                self._conn.execute(sql, params)
        else:
            self._conn.execute(sql, params)

    def list_contradictions(self, only_unresolved: bool = False) -> list[ContradictionRecord]:
        if only_unresolved:
            rows = self._conn.execute(
                "SELECT payload_json FROM contradictions WHERE status = 'unresolved' ORDER BY detected_at DESC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT payload_json FROM contradictions ORDER BY detected_at DESC"
            ).fetchall()
        return [ContradictionRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_edge(self, edge: GraphEdge, commit: bool = True) -> None:
        sql = """
            INSERT OR REPLACE INTO graph_edges (
                id, source_node_id, target_node_id, edge_type, created_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
        """
        params = (
            edge.id,
            edge.source_node_id,
            edge.target_node_id,
            edge.edge_type.value,
            edge.created_at.isoformat(),
            edge.model_dump_json(),
        )
        if commit:
            with self._conn:
                self._conn.execute(sql, params)
        else:
            self._conn.execute(sql, params)

    def list_edges(self) -> list[GraphEdge]:
        rows = self._conn.execute(
            "SELECT payload_json FROM graph_edges ORDER BY created_at ASC"
        ).fetchall()
        return [GraphEdge.model_validate_json(r["payload_json"]) for r in rows]

    def upsert_dependency_impact(self, impact: DependencyImpact, commit: bool = True) -> None:
        sql = """
            INSERT INTO dependency_impacts (
                id, source_memory_id, dependent_memory_id, impact_status, created_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                impact_status = excluded.impact_status,
                payload_json = excluded.payload_json
        """
        params = (
            impact.id,
            impact.source_memory_id,
            impact.dependent_memory_id,
            impact.impact_status,
            impact.created_at.isoformat(),
            impact.model_dump_json(),
        )
        if commit:
            with self._conn:
                self._conn.execute(sql, params)
        else:
            self._conn.execute(sql, params)

    def list_dependency_impacts(self) -> list[DependencyImpact]:
        rows = self._conn.execute(
            "SELECT payload_json FROM dependency_impacts ORDER BY created_at DESC"
        ).fetchall()
        return [DependencyImpact.model_validate_json(r["payload_json"]) for r in rows]

    def log_audit(
        self, action: str, memory_id: str, source_id: str, detail: str, commit: bool = True
    ) -> None:
        sql = """
            INSERT INTO audit_events (timestamp, action, memory_id, source_id, detail)
            VALUES (?, ?, ?, ?, ?)
        """
        params = (utc_now().isoformat(), action, memory_id, source_id, detail)
        if commit:
            with self._conn:
                self._conn.execute(sql, params)
        else:
            self._conn.execute(sql, params)

    def list_audit_events(self, limit: int = 200) -> list[dict[str, str]]:
        rows = self._conn.execute(
            "SELECT timestamp, action, memory_id, source_id, detail FROM audit_events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def export_snapshot(self) -> str:
        """Export full database state as JSON."""
        data = {
            "memories": [m.model_dump(mode="json") for m in self.list_memories()],
            "contradictions": [c.model_dump(mode="json") for c in self.list_contradictions()],
            "edges": [e.model_dump(mode="json") for e in self.list_edges()],
            "dependency_impacts": [d.model_dump(mode="json") for d in self.list_dependency_impacts()],
        }
        return json.dumps(data, indent=2)

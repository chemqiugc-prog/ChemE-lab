"""SQLite WAL-backed Artifact & Lineage Registry for ProAct Lab.

Tracks every Dataset, Split, Model, EvalReport, and AppBundle with SHA-256 fingerprints
and directed parent->child provenance edges so every experiment is 100% reproducible.
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

from .artifacts import ArtifactKind, ArtifactRecord, DomainKind, utc_now_iso

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    domain TEXT NOT NULL,
    name TEXT NOT NULL,
    uri TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    producer_plugin TEXT NOT NULL,
    parent_ids_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    domain TEXT NOT NULL,
    status TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_kind_domain ON artifacts(kind, domain, created_at DESC);
"""


class ArtifactRegistry:
    """Thread-safe SQLite registry storing versioned scientific artifacts and lineage."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "ArtifactRegistry":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def register(self, artifact: ArtifactRecord) -> ArtifactRecord:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO artifacts
                    (artifact_id, kind, domain, name, uri, sha256, producer_plugin, parent_ids_json, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    artifact.artifact_id,
                    artifact.kind,
                    artifact.domain,
                    artifact.name,
                    artifact.uri,
                    artifact.sha256,
                    artifact.producer_plugin,
                    json.dumps(list(artifact.parent_ids), ensure_ascii=False),
                    json.dumps(artifact.metadata, ensure_ascii=False),
                    artifact.created_at,
                ),
            )
            self._conn.commit()
        return artifact

    def get(self, artifact_id: str) -> ArtifactRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        return self._row_to_artifact(row) if row is not None else None

    def list_artifacts(
        self,
        *,
        kind: ArtifactKind | None = None,
        domain: DomainKind | None = None,
        limit: int = 50,
    ) -> list[ArtifactRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM artifacts {where} ORDER BY created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._row_to_artifact(r) for r in rows]

    def get_lineage(self, artifact_id: str) -> list[ArtifactRecord]:
        """Trace full ancestor provenance chain from root Dataset down to target artifact."""
        visited: set[str] = set()
        chain: list[ArtifactRecord] = []

        def _walk(aid: str) -> None:
            if aid in visited:
                return
            visited.add(aid)
            rec = self.get(aid)
            if rec is None:
                return
            for pid in rec.parent_ids:
                _walk(pid)
            chain.append(rec)

        _walk(artifact_id)
        return chain

    def record_run(self, run_id: str, name: str, domain: str, status: str, spec: dict[str, Any], result: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO pipeline_runs
                    (run_id, name, domain, status, spec_json, result_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    name,
                    domain,
                    status,
                    json.dumps(spec, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )
            self._conn.commit()

    def list_runs(self, *, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM pipeline_runs ORDER BY created_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {
                "runId": r["run_id"],
                "name": r["name"],
                "domain": r["domain"],
                "status": r["status"],
                "createdAt": r["created_at"],
                "result": json.loads(r["result_json"]),
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_artifact(row: sqlite3.Row) -> ArtifactRecord:
        return ArtifactRecord(
            artifact_id=row["artifact_id"],
            kind=row["kind"],
            domain=row["domain"],
            name=row["name"],
            uri=row["uri"],
            sha256=row["sha256"],
            producer_plugin=row["producer_plugin"],
            parent_ids=tuple(json.loads(row["parent_ids_json"])),
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

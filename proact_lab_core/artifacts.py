"""Typed, SHA-256-fingerprinted artifacts for ProAct Lab's 5-stage Data-to-Application pipeline.

Every stage produces an immutable Artifact registered in the SQLite ArtifactRegistry:
    DatasetArtifact -> SplitArtifact -> ModelArtifact -> EvalReport -> AppBundle
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

DomainKind = Literal["molecular", "reaction", "process", "time_series", "generic"]
ArtifactKind = Literal["dataset", "split", "model", "eval_report", "app_bundle"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_artifact_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk (or directory manifest if dir)."""
    p = Path(path)
    h = hashlib.sha256()
    if p.is_file():
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    if p.is_dir():
        for child in sorted(p.rglob("*")):
            if child.is_file():
                h.update(str(child.relative_to(p)).encode("utf-8"))
                h.update(sha256_file(child).encode("utf-8"))
        return h.hexdigest()
    return hashlib.sha256(str(p).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ArtifactRecord:
    """Generic envelope persisted in ArtifactRegistry for lineage & reproducibility."""

    artifact_id: str
    kind: ArtifactKind
    domain: DomainKind
    name: str
    uri: str
    sha256: str
    producer_plugin: str
    parent_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifactId": self.artifact_id,
            "kind": self.kind,
            "domain": self.domain,
            "name": self.name,
            "uri": self.uri,
            "sha256": self.sha256,
            "producerPlugin": self.producer_plugin,
            "parentIds": list(self.parent_ids),
            "metadata": dict(self.metadata),
            "createdAt": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ArtifactRecord":
        return cls(
            artifact_id=str(raw["artifactId"]),
            kind=raw["kind"],
            domain=raw["domain"],
            name=str(raw["name"]),
            uri=str(raw["uri"]),
            sha256=str(raw["sha256"]),
            producer_plugin=str(raw["producerPlugin"]),
            parent_ids=tuple(raw.get("parentIds") or ()),
            metadata=dict(raw.get("metadata") or {}),
            created_at=str(raw.get("createdAt") or utc_now_iso()),
        )


@dataclass(frozen=True)
class PipelineSpec:
    """Declarative specification for a 5-stage Data-to-Application pipeline run.

    Designed so both humans (CLI/JSON) and AI orchestrators fill the exact same schema
    regardless of domain (molecular, reaction, process, or industrial time-series).
    """

    name: str
    domain: DomainKind
    data_plugin: str
    prep_plugin: str
    train_plugin: str
    eval_plugin: str
    app_plugin: str | None = None
    engine_plugin: str | None = None  # Strictly OPTIONAL; omitted when using existing data!
    data_config: dict[str, Any] = field(default_factory=dict)
    prep_config: dict[str, Any] = field(default_factory=dict)
    train_config: dict[str, Any] = field(default_factory=dict)
    eval_config: dict[str, Any] = field(default_factory=dict)
    app_config: dict[str, Any] = field(default_factory=dict)
    strict_guardrails: bool = True
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineRunResult:
    """Auditable outcome of a complete 5-stage pipeline execution."""

    run_id: str
    name: str
    domain: DomainKind
    status: Literal["completed", "gate_blocked", "failed"]
    dataset: ArtifactRecord | None = None
    split: ArtifactRecord | None = None
    model: ArtifactRecord | None = None
    eval_report: ArtifactRecord | None = None
    app_bundle: ArtifactRecord | None = None
    eval_passed: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)
    guardrail_notes: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "runId": self.run_id,
            "name": self.name,
            "domain": self.domain,
            "status": self.status,
            "evalPassed": self.eval_passed,
            "metrics": dict(self.metrics),
            "guardrailNotes": list(self.guardrail_notes),
            "error": self.error,
            "artifacts": {
                "dataset": self.dataset.to_dict() if self.dataset else None,
                "split": self.split.to_dict() if self.split else None,
                "model": self.model.to_dict() if self.model else None,
                "evalReport": self.eval_report.to_dict() if self.eval_report else None,
                "appBundle": self.app_bundle.to_dict() if self.app_bundle else None,
            },
        }

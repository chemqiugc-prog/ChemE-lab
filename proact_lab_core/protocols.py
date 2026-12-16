"""Thin plugin protocols for ProAct Lab's universal AI4ChemE microkernel.

Every domain (molecular, reaction, process, industrial time-series) plugs into the exact
same 5 pipeline stage protocols + 1 optional DomainEngineProtocol:
1. DataPlugin         (data_collection OR data_generation)
2. PrepPlugin         (feature engineering + anti-leakage domain split)
3. TrainPlugin        (thin wrapper around ANY model architecture / ML library)
4. EvalPlugin         (statistical + domain-specific physical/engineering gate)
5. AppPlugin          (package & serve verified model as CLI/API/hot-swap bundle)
6. DomainEnginePlugin (OPTIONAL compute engine: process simulator, chem toolkit, etc.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from .artifacts import ArtifactRecord, DomainKind

PluginStage = Literal[
    "data_collection",
    "data_generation",
    "prep",
    "train",
    "eval",
    "app",
    "engine",
]


@dataclass(frozen=True)
class PluginManifest:
    """Self-describing metadata so both humans and AI orchestrators can discover plugins."""

    plugin_id: str
    stage: PluginStage
    domains: tuple[DomainKind, ...]
    version: str = "0.1.0"
    description: str = ""
    requires_engine: bool = False
    default_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pluginId": self.plugin_id,
            "stage": self.stage,
            "domains": list(self.domains),
            "version": self.version,
            "description": self.description,
            "requiresEngine": self.requires_engine,
            "defaultConfig": dict(self.default_config),
        }


@runtime_checkable
class DomainEnginePlugin(Protocol):
    """Optional domain compute engine (e.g., process simulator, quantum/chem calculator)."""

    manifest: PluginManifest

    def info(self) -> dict[str, Any]:
        ...


@runtime_checkable
class DataPlugin(Protocol):
    """Stage 1: Collect external data OR generate synthetic data (optionally via engine)."""

    manifest: PluginManifest

    def run(
        self,
        *,
        work_dir: Path,
        config: dict[str, Any],
        seed: int,
        engine: DomainEnginePlugin | None = None,
    ) -> ArtifactRecord:
        ...


@runtime_checkable
class PrepPlugin(Protocol):
    """Stage 2: Domain-aware feature preparation and anti-leakage train/test splitting."""

    manifest: PluginManifest

    def run(
        self,
        *,
        dataset: ArtifactRecord,
        work_dir: Path,
        config: dict[str, Any],
        seed: int,
    ) -> ArtifactRecord:
        ...


@runtime_checkable
class TrainPlugin(Protocol):
    """Stage 3: Thin adapter around any model architecture (NumPy, Sklearn, PyTorch, RL...)."""

    manifest: PluginManifest

    def run(
        self,
        *,
        split: ArtifactRecord,
        work_dir: Path,
        config: dict[str, Any],
        seed: int,
    ) -> ArtifactRecord:
        ...


@runtime_checkable
class EvalPlugin(Protocol):
    """Stage 4: Evaluate frozen model on held-out split + enforce domain verification gate."""

    manifest: PluginManifest

    def run(
        self,
        *,
        model: ArtifactRecord,
        split: ArtifactRecord,
        work_dir: Path,
        config: dict[str, Any],
        engine: DomainEnginePlugin | None = None,
    ) -> ArtifactRecord:
        ...


@runtime_checkable
class AppPlugin(Protocol):
    """Stage 5: Package a gate-approved model into a runnable application bundle."""

    manifest: PluginManifest

    def build_app(
        self,
        *,
        model: ArtifactRecord,
        eval_report: ArtifactRecord,
        work_dir: Path,
        config: dict[str, Any],
    ) -> ArtifactRecord:
        ...

    def predict(self, app_bundle: ArtifactRecord, payload: dict[str, Any]) -> dict[str, Any]:
        ...

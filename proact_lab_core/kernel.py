"""Thin Universal Microkernel (`LabKernel`) for ProAct Lab.

Manages plugin mounting, discovery, optional domain engines, guardrail enforcement,
and generic 5-stage Data-to-Application execution across ANY chemical engineering domain:
    Data (Collect/Generate) -> Prep/Split -> Train -> Eval/Gate -> Application
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from .artifacts import ArtifactRecord, PipelineRunResult, PipelineSpec
from .guardrails import GuardrailViolationError, validate_eval_gate, validate_split_guardrail
from .protocols import (
    AppPlugin,
    DataPlugin,
    DomainEnginePlugin,
    EvalPlugin,
    PluginManifest,
    PrepPlugin,
    TrainPlugin,
)
from .registry import ArtifactRegistry


class LabKernel:
    """Domain-agnostic microkernel orchestrating plugins, optional engines, and lineage."""

    def __init__(self, registry: ArtifactRegistry | None = None) -> None:
        self.registry = registry if registry is not None else ArtifactRegistry(":memory:")
        self._plugins: dict[str, Any] = {}

    def mount(self, plugin: Any) -> PluginManifest:
        manifest: PluginManifest = plugin.manifest
        self._plugins[manifest.plugin_id] = plugin
        return manifest

    def unmount(self, plugin_id: str) -> None:
        self._plugins.pop(plugin_id, None)

    def get_plugin(self, plugin_id: str) -> Any:
        if plugin_id not in self._plugins:
            raise KeyError(f"Plugin not mounted: '{plugin_id}'. Mounted: {sorted(self._plugins)}")
        return self._plugins[plugin_id]

    def list_plugins(self, *, stage: str | None = None, domain: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for plugin in self._plugins.values():
            m: PluginManifest = plugin.manifest
            if stage is not None and m.stage != stage:
                continue
            if domain is not None and domain not in m.domains and "generic" not in m.domains:
                continue
            out.append(m.to_dict())
        out.sort(key=lambda d: (d["stage"], d["pluginId"]))
        return out

    def run_pipeline(self, spec: PipelineSpec, *, work_dir: str | Path) -> PipelineRunResult:
        """Execute a complete 5-stage Data-to-Application pipeline with full lineage & guardrails."""
        run_id = f"run_{uuid4().hex[:12]}"
        run_root = Path(work_dir) / run_id
        run_root.mkdir(parents=True, exist_ok=True)
        notes: list[str] = []

        dataset_art: ArtifactRecord | None = None
        split_art: ArtifactRecord | None = None
        model_art: ArtifactRecord | None = None
        eval_art: ArtifactRecord | None = None
        app_art: ArtifactRecord | None = None

        try:
            # Optional domain engine (omitted for pure data-driven domains like time-series / molecular!)
            engine: DomainEnginePlugin | None = None
            if spec.engine_plugin:
                engine = self.get_plugin(spec.engine_plugin)
                notes.append(f"Mounted optional domain engine: {spec.engine_plugin}")
            else:
                notes.append("Running in engine-free data-driven mode (no domain engine required).")

            # ---- Stage 1: Data (Collection or Generation) ----
            data_plg: DataPlugin = self.get_plugin(spec.data_plugin)
            if data_plg.manifest.requires_engine and engine is None:
                raise ValueError(f"Data plugin '{spec.data_plugin}' requires an engine_plugin.")
            cfg_data = {**data_plg.manifest.default_config, **spec.data_config}
            dataset_art = data_plg.run(
                work_dir=run_root / "01_data",
                config=cfg_data,
                seed=spec.seed,
                engine=engine,
            )
            self.registry.register(dataset_art)

            # ---- Stage 2: Prep & Anti-Leakage Split ----
            prep_plg: PrepPlugin = self.get_plugin(spec.prep_plugin)
            cfg_prep = {**prep_plg.manifest.default_config, **spec.prep_config}
            split_art = prep_plg.run(
                dataset=dataset_art,
                work_dir=run_root / "02_prep",
                config=cfg_prep,
                seed=spec.seed,
            )
            notes.extend(validate_split_guardrail(split_art, domain=spec.domain, strict=spec.strict_guardrails))
            self.registry.register(split_art)

            # ---- Stage 3: Model Training ----
            train_plg: TrainPlugin = self.get_plugin(spec.train_plugin)
            cfg_train = {**train_plg.manifest.default_config, **spec.train_config}
            model_art = train_plg.run(
                split=split_art,
                work_dir=run_root / "03_train",
                config=cfg_train,
                seed=spec.seed,
            )
            self.registry.register(model_art)

            # ---- Stage 4: Evaluation & Domain Gate ----
            eval_plg: EvalPlugin = self.get_plugin(spec.eval_plugin)
            cfg_eval = {**eval_plg.manifest.default_config, **spec.eval_config}
            eval_art = eval_plg.run(
                model=model_art,
                split=split_art,
                work_dir=run_root / "04_eval",
                config=cfg_eval,
                engine=engine,
            )
            self.registry.register(eval_art)
            eval_passed, gate_reason = validate_eval_gate(eval_art)
            notes.append(f"Eval gate: {'PASS' if eval_passed else 'BLOCKED'} ({gate_reason})")
            metrics = dict(eval_art.metadata.get("metrics") or {})

            # ---- Stage 5: Application Packaging (gated by Eval!) ----
            status: Any = "completed"
            if spec.app_plugin:
                if not eval_passed and spec.strict_guardrails:
                    status = "gate_blocked"
                    notes.append("Application packaging blocked because Eval gate did not pass.")
                else:
                    app_plg: AppPlugin = self.get_plugin(spec.app_plugin)
                    cfg_app = {**app_plg.manifest.default_config, **spec.app_config}
                    app_art = app_plg.build_app(
                        model=model_art,
                        eval_report=eval_art,
                        work_dir=run_root / "05_app",
                        config=cfg_app,
                    )
                    self.registry.register(app_art)

            result = PipelineRunResult(
                run_id=run_id,
                name=spec.name,
                domain=spec.domain,
                status=status,
                dataset=dataset_art,
                split=split_art,
                model=model_art,
                eval_report=eval_art,
                app_bundle=app_art,
                eval_passed=eval_passed,
                metrics=metrics,
                guardrail_notes=notes,
            )
            self.registry.record_run(run_id, spec.name, spec.domain, status, spec.to_dict(), result.to_dict())
            return result

        except (Exception, GuardrailViolationError) as exc:
            result = PipelineRunResult(
                run_id=run_id,
                name=spec.name,
                domain=spec.domain,
                status="failed",
                dataset=dataset_art,
                split=split_art,
                model=model_art,
                eval_report=eval_art,
                app_bundle=app_art,
                eval_passed=False,
                guardrail_notes=notes,
                error=f"{type(exc).__name__}: {exc}",
            )
            self.registry.record_run(run_id, spec.name, spec.domain, "failed", spec.to_dict(), result.to_dict())
            return result

    def predict(self, app_artifact_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run inference through a registered AppBundle artifact."""
        art = self.registry.get(app_artifact_id)
        if art is None or art.kind != "app_bundle":
            raise KeyError(f"AppBundle artifact not found: '{app_artifact_id}'")
        app_plg: AppPlugin = self.get_plugin(art.producer_plugin)
        return app_plg.predict(art, payload)

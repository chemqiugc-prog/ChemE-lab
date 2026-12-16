"""Headless CLI for ProAct Lab (Universal AI4ChemE Microkernel & Pipeline Runner)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from plugins import mount_builtin_plugins
from proact_lab_core import ArtifactRegistry, LabKernel, PipelineSpec

BUILTIN_TEMPLATES: dict[str, PipelineSpec] = {
    "molecular_tb": PipelineSpec(
        name="Molecular Normal Boiling Point Prediction",
        domain="molecular",
        data_plugin="data.molecular_tb_collection",
        prep_plugin="prep.molecular_family_split",
        train_plugin="train.ridge_regressor",
        eval_plugin="eval.regression_gate",
        app_plugin="app.tabular_predictor",
        engine_plugin=None,  # Engine-free!
        train_config={"l2_alpha": 0.05},
        eval_config={"min_r2": 0.75, "physical_min": 50.0, "physical_max": 900.0},
    ),
    "industrial_soft_sensor": PipelineSpec(
        name="Industrial Distillation Overhead Soft-Sensor",
        domain="time_series",
        data_plugin="data.industrial_soft_sensor",
        prep_plugin="prep.timeseries_chronological",
        train_plugin="train.ridge_regressor",
        eval_plugin="eval.regression_gate",
        app_plugin="app.tabular_predictor",
        engine_plugin=None,  # Engine-free!
        eval_config={"min_r2": 0.80, "physical_min": 0.0, "physical_max": 1.05},
    ),
}


def build_default_kernel(db_path: str | Path) -> LabKernel:
    reg = ArtifactRegistry(db_path)
    kernel = LabKernel(registry=reg)
    return mount_builtin_plugins(kernel)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="proact-lab",
        description="ProAct Lab: Universal AI4ChemE Microkernel, Artifact Registry & Data-to-App CLI.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(".proact_lab/registry.sqlite3"),
        help="SQLite Artifact Registry path (default: .proact_lab/registry.sqlite3).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Show ProAct Lab architecture summary, templates, and mounted plugin counts.")

    p_plg = sub.add_parser("plugins", help="List mounted plugins (optionally filtered by stage or domain).")
    p_plg.add_argument("--stage", type=str, default=None, help="Filter by stage (data_collection, prep, train, eval, app, engine).")
    p_plg.add_argument("--domain", type=str, default=None, help="Filter by domain (molecular, reaction, process, time_series).")

    p_run = sub.add_parser("run", help="Run a complete 5-stage Data-to-Application pipeline.")
    p_run.add_argument("--template", type=str, required=True, choices=sorted(BUILTIN_TEMPLATES), help="Built-in cross-domain template.")
    p_run.add_argument("--work-dir", type=Path, default=Path(".proact_lab/runs"), help="Directory for run artifacts.")
    p_run.add_argument("--csv", type=Path, default=None, help="Optional custom CSV dataset path.")
    p_run.add_argument("--seed", type=int, default=42, help="Random seed.")

    p_reg = sub.add_parser("registry", help="List registered artifacts in the SQLite Artifact Registry.")
    p_reg.add_argument("--kind", type=str, default=None, help="Filter by artifact kind (dataset, split, model, eval_report, app_bundle).")
    p_reg.add_argument("--domain", type=str, default=None, help="Filter by domain.")
    p_reg.add_argument("--limit", type=int, default=20, help="Maximum rows to display.")

    p_lin = sub.add_parser("lineage", help="Trace full SHA-256 provenance chain for an artifact ID.")
    p_lin.add_argument("artifact_id", type=str, help="Artifact ID (e.g. app_xxxxxxxxxxxx).")

    p_pred = sub.add_parser("predict", help="Run inference through a verified AppBundle artifact.")
    p_pred.add_argument("--app-id", type=str, required=True, help="Registered AppBundle artifact ID.")
    p_pred.add_argument("--input", dest="input_json", type=str, required=True, help="JSON object of input feature values.")

    args = parser.parse_args(argv)
    kernel = build_default_kernel(args.db)
    try:
        if args.command == "info":
            plugins = kernel.list_plugins()
            payload = {
                "ok": True,
                "product": "ProAct Lab",
                "version": "0.1.0",
                "registryPath": str(args.db),
                "templates": sorted(BUILTIN_TEMPLATES),
                "mountedPluginCount": len(plugins),
                "stages": ["data_collection/generation", "prep(anti-leakage)", "train", "eval(gate)", "app"],
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if args.command == "plugins":
            plugins = kernel.list_plugins(stage=args.stage, domain=args.domain)
            print(json.dumps({"ok": True, "count": len(plugins), "plugins": plugins}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "run":
            base = BUILTIN_TEMPLATES[args.template]
            data_cfg = dict(base.data_config)
            if args.csv is not None:
                data_cfg["csv_path"] = str(args.csv)
            spec = PipelineSpec(
                name=base.name,
                domain=base.domain,
                data_plugin=base.data_plugin,
                prep_plugin=base.prep_plugin,
                train_plugin=base.train_plugin,
                eval_plugin=base.eval_plugin,
                app_plugin=base.app_plugin,
                engine_plugin=base.engine_plugin,
                data_config=data_cfg,
                prep_config=dict(base.prep_config),
                train_config=dict(base.train_config),
                eval_config=dict(base.eval_config),
                app_config=dict(base.app_config),
                strict_guardrails=base.strict_guardrails,
                seed=args.seed,
            )
            res = kernel.run_pipeline(spec, work_dir=args.work_dir)
            print(json.dumps({"ok": res.status == "completed", "result": res.to_dict()}, ensure_ascii=False, indent=2))
            return 0 if res.status == "completed" else 2

        if args.command == "registry":
            items = kernel.registry.list_artifacts(kind=args.kind, domain=args.domain, limit=args.limit)
            print(
                json.dumps(
                    {"ok": True, "count": len(items), "artifacts": [a.to_dict() for a in items]},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "lineage":
            chain = kernel.registry.get_lineage(args.artifact_id)
            if not chain:
                print(json.dumps({"ok": False, "error": f"Artifact not found: {args.artifact_id}"}, ensure_ascii=False, indent=2))
                return 2
            print(
                json.dumps(
                    {
                        "ok": True,
                        "target": args.artifact_id,
                        "depth": len(chain),
                        "lineage": [
                            {
                                "artifactId": a.artifact_id,
                                "kind": a.kind,
                                "domain": a.domain,
                                "producer": a.producer_plugin,
                                "sha256": a.sha256[:16],
                                "parentIds": list(a.parent_ids),
                            }
                            for a in chain
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "predict":
            payload_dict: dict[str, Any] = json.loads(args.input_json)
            out = kernel.predict(args.app_id, payload_dict)
            print(json.dumps({"ok": True, "prediction": out}, ensure_ascii=False, indent=2))
            return 0

        return 1
    finally:
        kernel.registry.close()


if __name__ == "__main__":
    raise SystemExit(main())

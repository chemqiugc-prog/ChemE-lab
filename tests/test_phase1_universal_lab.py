"""Phase 1 tests: Universal AI4ChemE Microkernel, Anti-Leakage Guardrails, Lineage & Cross-Domain Templates."""
from __future__ import annotations

import json
from pathlib import Path

from cli.main import BUILTIN_TEMPLATES, main as cli_main
from plugins import mount_builtin_plugins
from proact_lab_core import ArtifactRegistry, LabKernel, PipelineSpec


def test_molecular_boiling_point_end_to_end_engine_free(tmp_path: Path):
    """Template 1: Molecular property prediction runs Data -> App with NO process engine."""
    reg = ArtifactRegistry(tmp_path / "reg.sqlite3")
    kernel = mount_builtin_plugins(LabKernel(registry=reg))

    res = kernel.run_pipeline(BUILTIN_TEMPLATES["molecular_tb"], work_dir=tmp_path / "runs")
    assert res.status == "completed", res.error
    assert res.eval_passed is True
    assert res.metrics["r2"] >= 0.85
    assert res.metrics["physicalViolations"] == 0
    assert res.app_bundle is not None

    # Trace complete 5-node SHA-256 lineage chain: Dataset -> Split -> Model -> Eval -> App
    lineage = reg.get_lineage(res.app_bundle.artifact_id)
    assert [a.kind for a in lineage] == ["dataset", "split", "model", "eval_report", "app_bundle"]

    # Live inference on ethanol-like descriptors (MW=46.07, nC=2, nO=1, hasOH=1)
    pred = kernel.predict(
        res.app_bundle.artifact_id,
        {"MW": 46.07, "sqrtMW": 6.7875, "logMW": 3.8516, "nC": 2, "nO": 1, "isAromatic": 0, "hasCarbonyl": 0, "hasOH": 1, "hasCOOH": 0, "hasEster": 0},
    )
    assert 300.0 <= pred["prediction"] <= 410.0
    reg.close()


def test_industrial_timeseries_soft_sensor_end_to_end_same_kernel(tmp_path: Path):
    """Template 2: Industrial time-series soft-sensor runs on the EXACT same untouched LabKernel."""
    reg = ArtifactRegistry(tmp_path / "reg.sqlite3")
    kernel = mount_builtin_plugins(LabKernel(registry=reg))

    res = kernel.run_pipeline(BUILTIN_TEMPLATES["industrial_soft_sensor"], work_dir=tmp_path / "runs")
    assert res.status == "completed", res.error
    assert res.eval_passed is True
    assert res.metrics["r2"] >= 0.90
    assert res.metrics["mae"] <= 0.005
    assert res.app_bundle is not None

    lineage = reg.get_lineage(res.app_bundle.artifact_id)
    assert [a.kind for a in lineage] == ["dataset", "split", "model", "eval_report", "app_bundle"]

    pred = kernel.predict(
        res.app_bundle.artifact_id,
        {
            "T_top_C": 65.0, "T_tray5_C": 69.5, "T_bot_C": 99.0, "P_bar": 1.013, "R_reflux": 1.5, "F_feed": 100.0,
            "T_top_C_lag1": 65.0, "T_tray5_C_lag1": 69.5, "T_bot_C_lag1": 99.0, "P_bar_lag1": 1.013, "R_reflux_lag1": 1.5, "F_feed_lag1": 100.0,
        },
    )
    assert 0.95 <= pred["prediction"] <= 0.995
    reg.close()


def test_anti_leakage_guardrail_blocks_random_split_on_timeseries_and_molecular(tmp_path: Path):
    """Strict guardrails MUST block random split on time_series and molecular domains."""
    kernel = mount_builtin_plugins(LabKernel(registry=ArtifactRegistry(":memory:")))

    bad_ts = PipelineSpec(
        name="Bad Random Split TS",
        domain="time_series",
        data_plugin="data.industrial_soft_sensor",
        prep_plugin="prep.timeseries_chronological",
        train_plugin="train.ridge_regressor",
        eval_plugin="eval.regression_gate",
        app_plugin="app.tabular_predictor",
        prep_config={"split_strategy": "random"},
        strict_guardrails=True,
    )
    res_ts = kernel.run_pipeline(bad_ts, work_dir=tmp_path / "runs")
    assert res_ts.status == "failed"
    assert "GuardrailViolationError" in (res_ts.error or "")

    bad_mol = PipelineSpec(
        name="Bad Random Split Mol",
        domain="molecular",
        data_plugin="data.molecular_tb_collection",
        prep_plugin="prep.molecular_family_split",
        train_plugin="train.ridge_regressor",
        eval_plugin="eval.regression_gate",
        app_plugin="app.tabular_predictor",
        prep_config={"split_strategy": "random"},
        strict_guardrails=True,
    )
    res_mol = kernel.run_pipeline(bad_mol, work_dir=tmp_path / "runs")
    assert res_mol.status == "failed"
    assert "GuardrailViolationError" in (res_mol.error or "")


def test_eval_gate_blocks_app_packaging_when_threshold_not_met(tmp_path: Path):
    """If Eval gate fails, AppBundle must NOT be built when strict_guardrails=True."""
    kernel = mount_builtin_plugins(LabKernel(registry=ArtifactRegistry(":memory:")))
    impossible = PipelineSpec(
        name="Impossible Gate",
        domain="molecular",
        data_plugin="data.molecular_tb_collection",
        prep_plugin="prep.molecular_family_split",
        train_plugin="train.ridge_regressor",
        eval_plugin="eval.regression_gate",
        app_plugin="app.tabular_predictor",
        eval_config={"min_r2": 0.99999},
        strict_guardrails=True,
    )
    res = kernel.run_pipeline(impossible, work_dir=tmp_path / "runs")
    assert res.status == "gate_blocked"
    assert res.eval_passed is False
    assert res.app_bundle is None


def test_cli_end_to_end_commands(tmp_path: Path, capsys):
    db = tmp_path / "cli_reg.sqlite3"
    runs = tmp_path / "cli_runs"

    assert cli_main(["--db", str(db), "info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["ok"] is True
    assert info["mountedPluginCount"] == 7

    assert cli_main(["--db", str(db), "plugins", "--domain", "time_series"]) == 0
    plgs = json.loads(capsys.readouterr().out)
    assert plgs["count"] >= 5

    assert cli_main(["--db", str(db), "run", "--template", "molecular_tb", "--work-dir", str(runs)]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["ok"] is True
    app_id = run_out["result"]["artifacts"]["appBundle"]["artifactId"]

    assert cli_main(["--db", str(db), "lineage", app_id]) == 0
    lin_out = json.loads(capsys.readouterr().out)
    assert lin_out["depth"] == 5

    assert cli_main([
        "--db", str(db), "predict",
        "--app-id", app_id,
        "--input", '{"MW": 78.11, "sqrtMW": 8.838, "logMW": 4.371, "nC": 6, "nO": 0, "isAromatic": 1, "hasCarbonyl": 0, "hasOH": 0, "hasCOOH": 0, "hasEster": 0}',
    ]) == 0
    pred_out = json.loads(capsys.readouterr().out)
    assert pred_out["ok"] is True
    assert 320.0 <= pred_out["prediction"]["prediction"] <= 400.0

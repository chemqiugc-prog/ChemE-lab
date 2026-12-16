"""Shared domain-agnostic ML plugins (Train, Eval, App) reusable across molecular, reaction & time-series."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from proact_lab_core import (
    ArtifactRecord,
    DomainEnginePlugin,
    PluginManifest,
    new_artifact_id,
    sha256_file,
)


class RidgeRegressorTrainPlugin:
    """Thin pure-NumPy standardized Ridge regression trainer (works for ANY tabular split)."""

    manifest = PluginManifest(
        plugin_id="train.ridge_regressor",
        stage="train",
        domains=("molecular", "reaction", "time_series", "generic"),
        version="0.1.0",
        description="Standardized pure-NumPy Ridge regression trainer with zero heavy ML dependencies.",
        requires_engine=False,
        default_config={"l2_alpha": 1.0},
    )

    def run(
        self,
        *,
        split: ArtifactRecord,
        work_dir: Path,
        config: dict[str, Any],
        seed: int,
    ) -> ArtifactRecord:
        work_dir.mkdir(parents=True, exist_ok=True)
        data = np.load(Path(split.uri), allow_pickle=False)
        X_tr = np.asarray(data["X_train"], dtype=np.float64)
        y_tr = np.asarray(data["y_train"], dtype=np.float64)

        mu = np.mean(X_tr, axis=0)
        sd = np.where(np.std(X_tr, axis=0) > 1e-12, np.std(X_tr, axis=0), 1.0)
        Xn = (X_tr - mu) / sd
        y_mu = float(np.mean(y_tr))
        yc = y_tr - y_mu

        alpha = float(config.get("l2_alpha", 1.0))
        d = Xn.shape[1]
        A = Xn.T @ Xn + alpha * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(A, Xn.T @ yc)

        pred_tr = Xn @ w + y_mu
        tr_mae = float(np.mean(np.abs(pred_tr - y_tr)))

        model_path = work_dir / "ridge_model.npz"
        np.savez(
            model_path,
            w=w,
            mu=mu,
            sd=sd,
            y_mu=np.asarray(y_mu, dtype=np.float64),
            feature_names=data["feature_names"],
            target_name=data["target_name"],
        )
        return ArtifactRecord(
            artifact_id=new_artifact_id("mdl"),
            kind="model",
            domain=split.domain,
            name=f"ridge_{split.domain}",
            uri=str(model_path),
            sha256=sha256_file(model_path),
            producer_plugin=self.manifest.plugin_id,
            parent_ids=(split.artifact_id,),
            metadata={
                "algorithm": "standardized_ridge",
                "l2Alpha": alpha,
                "nFeatures": int(d),
                "trainMAE": round(tr_mae, 5),
                "seed": int(seed),
            },
        )


class RegressionEvalPlugin:
    """Evaluates frozen tabular regression model on held-out split + physical range gate."""

    manifest = PluginManifest(
        plugin_id="eval.regression_gate",
        stage="eval",
        domains=("molecular", "reaction", "time_series", "generic"),
        version="0.1.0",
        description="Held-out MAE/RMSE/R2 evaluation + physical domain bounds gate.",
        requires_engine=False,
        default_config={
            "min_r2": 0.70,
            "max_mae": None,
            "physical_min": None,
            "physical_max": None,
        },
    )

    def run(
        self,
        *,
        model: ArtifactRecord,
        split: ArtifactRecord,
        work_dir: Path,
        config: dict[str, Any],
        engine: DomainEnginePlugin | None = None,
    ) -> ArtifactRecord:
        work_dir.mkdir(parents=True, exist_ok=True)
        m = np.load(Path(model.uri), allow_pickle=False)
        s = np.load(Path(split.uri), allow_pickle=False)

        X_te = np.asarray(s["X_test"], dtype=np.float64)
        y_te = np.asarray(s["y_test"], dtype=np.float64)
        w = np.asarray(m["w"], dtype=np.float64)
        mu = np.asarray(m["mu"], dtype=np.float64)
        sd = np.asarray(m["sd"], dtype=np.float64)
        y_mu = float(m["y_mu"].item())

        y_pred = ((X_te - mu) / sd) @ w + y_mu
        err = y_pred - y_te
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err * err)))
        ss_res = float(np.sum(err * err))
        ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

        phys_min = config.get("physical_min")
        phys_max = config.get("physical_max")
        phys_violations = 0
        if phys_min is not None:
            phys_violations += int(np.sum(y_pred < float(phys_min)))
        if phys_max is not None:
            phys_violations += int(np.sum(y_pred > float(phys_max)))

        min_r2 = float(config.get("min_r2", 0.70))
        max_mae = config.get("max_mae")
        passed = (r2 >= min_r2) and (phys_violations == 0)
        if max_mae is not None:
            passed = passed and (mae <= float(max_mae))

        summary = (
            f"R2={r2:.4f} (min {min_r2}), MAE={mae:.4f}, RMSE={rmse:.4f}, "
            f"physicalViolations={phys_violations}"
        )
        report_payload = {
            "passed": bool(passed),
            "gateSummary": summary,
            "metrics": {
                "r2": round(r2, 5),
                "mae": round(mae, 5),
                "rmse": round(rmse, 5),
                "testCount": int(y_te.size),
                "physicalViolations": phys_violations,
            },
        }
        report_path = work_dir / "eval_report.json"
        report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return ArtifactRecord(
            artifact_id=new_artifact_id("evl"),
            kind="eval_report",
            domain=model.domain,
            name=f"eval_{model.domain}",
            uri=str(report_path),
            sha256=sha256_file(report_path),
            producer_plugin=self.manifest.plugin_id,
            parent_ids=(model.artifact_id, split.artifact_id),
            metadata=report_payload,
        )


class TabularAppPlugin:
    """Packages a verified tabular model into a self-contained JSON+NPZ inference AppBundle."""

    manifest = PluginManifest(
        plugin_id="app.tabular_predictor",
        stage="app",
        domains=("molecular", "reaction", "time_series", "generic"),
        version="0.1.0",
        description="Packages gate-verified regression model into a runnable local inference bundle.",
        requires_engine=False,
        default_config={},
    )

    def build_app(
        self,
        *,
        model: ArtifactRecord,
        eval_report: ArtifactRecord,
        work_dir: Path,
        config: dict[str, Any],
    ) -> ArtifactRecord:
        work_dir.mkdir(parents=True, exist_ok=True)
        m = np.load(Path(model.uri), allow_pickle=False)
        feature_names = [str(x) for x in m["feature_names"].tolist()]
        target_name = str(m["target_name"].item())

        bundle = {
            "domain": model.domain,
            "modelArtifactId": model.artifact_id,
            "evalArtifactId": eval_report.artifact_id,
            "modelPath": model.uri,
            "featureNames": feature_names,
            "targetName": target_name,
            "evalMetrics": eval_report.metadata.get("metrics", {}),
        }
        bundle_path = work_dir / "app_bundle.json"
        bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
        return ArtifactRecord(
            artifact_id=new_artifact_id("app"),
            kind="app_bundle",
            domain=model.domain,
            name=f"app_{model.domain}",
            uri=str(bundle_path),
            sha256=sha256_file(bundle_path),
            producer_plugin=self.manifest.plugin_id,
            parent_ids=(model.artifact_id, eval_report.artifact_id),
            metadata={
                "featureNames": feature_names,
                "targetName": target_name,
                "evalMetrics": bundle["evalMetrics"],
            },
        )

    def predict(self, app_bundle: ArtifactRecord, payload: dict[str, Any]) -> dict[str, Any]:
        bundle = json.loads(Path(app_bundle.uri).read_text(encoding="utf-8"))
        m = np.load(Path(bundle["modelPath"]), allow_pickle=False)
        feature_names = bundle["featureNames"]
        x = np.array([float(payload[f]) for f in feature_names], dtype=np.float64)
        w = np.asarray(m["w"], dtype=np.float64)
        mu = np.asarray(m["mu"], dtype=np.float64)
        sd = np.asarray(m["sd"], dtype=np.float64)
        y_mu = float(m["y_mu"].item())
        y_hat = float(((x - mu) / sd) @ w + y_mu)
        return {
            "appArtifactId": app_bundle.artifact_id,
            "domain": bundle["domain"],
            "target": bundle["targetName"],
            "prediction": round(y_hat, 5),
            "inputs": {f: float(payload[f]) for f in feature_names},
        }

"""Template 2: Industrial Time-Series Soft-Sensor (Distillation Column Overhead Purity).

Runs 100% WITHOUT any process simulation engine, demonstrating:
- Plant sensor time-series ingestion (CSV or realistic autocorrelated plant simulator)
- Causal lag features + STRICT chronological split (blocks future-data leakage!)
- Seamless reuse of the exact same Train / Eval / App plugins on LabKernel.
"""
from __future__ import annotations

import csv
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

SENSOR_COLS = ("T_top_C", "T_tray5_C", "T_bot_C", "P_bar", "R_reflux", "F_feed")


class PlantSoftSensorDataPlugin:
    """Data Collection plugin loading plant CSV or generating realistic sensor time-series."""

    manifest = PluginManifest(
        plugin_id="data.industrial_soft_sensor",
        stage="data_collection",
        domains=("time_series",),
        version="0.1.0",
        description="Loads industrial column sensor time-series CSV (or synthesizes autocorrelated plant telemetry).",
        requires_engine=False,
        default_config={"csv_path": None, "n_steps": 600},
    )

    def run(
        self,
        *,
        work_dir: Path,
        config: dict[str, Any],
        seed: int,
        engine: DomainEnginePlugin | None = None,
    ) -> ArtifactRecord:
        work_dir.mkdir(parents=True, exist_ok=True)
        out_csv = work_dir / "plant_sensors.csv"
        custom_csv = config.get("csv_path")
        if custom_csv:
            out_csv.write_text(Path(custom_csv).read_text(encoding="utf-8"), encoding="utf-8")
            n_rows = sum(1 for _ in out_csv.open("r", encoding="utf-8")) - 1
            source = f"csv:{custom_csv}"
        else:
            n_steps = int(config.get("n_steps", 600))
            rng = np.random.default_rng(seed)
            # Autocorrelated AR(1) industrial disturbances (feed flow, reflux, pressure)
            f_feed = np.zeros(n_steps)
            r_reflux = np.zeros(n_steps)
            p_bar = np.zeros(n_steps)
            f_feed[0], r_reflux[0], p_bar[0] = 100.0, 1.5, 1.013
            for t in range(1, n_steps):
                f_feed[t] = 0.96 * f_feed[t - 1] + 0.04 * 100.0 + rng.normal(0.0, 1.2)
                r_reflux[t] = 0.94 * r_reflux[t - 1] + 0.06 * 1.5 + rng.normal(0.0, 0.04)
                p_bar[t] = 0.92 * p_bar[t - 1] + 0.08 * 1.013 + rng.normal(0.0, 0.005)

            # Delayed thermal response & true overhead purity y_top (0.92 .. 0.995)
            t_top = np.zeros(n_steps)
            t_tray5 = np.zeros(n_steps)
            t_bot = np.zeros(n_steps)
            y_top = np.zeros(n_steps)
            for t in range(n_steps):
                t_prev = max(0, t - 1)
                t_top[t] = 65.0 + 18.0 * (p_bar[t] - 1.013) - 1.8 * (r_reflux[t_prev] - 1.5) + 0.04 * (f_feed[t] - 100.0) + rng.normal(0.0, 0.08)
                t_tray5[t] = 69.5 + 16.0 * (p_bar[t] - 1.013) - 2.6 * (r_reflux[t_prev] - 1.5) + 0.07 * (f_feed[t] - 100.0) + rng.normal(0.0, 0.10)
                t_bot[t] = 99.0 + 22.0 * (p_bar[t] - 1.013) + 0.6 * (r_reflux[t] - 1.5) + rng.normal(0.0, 0.12)
                # Overhead methanol purity inversely tracks T_top and T_tray5 with 1-step holdup lag
                y_raw = 0.975 - 0.011 * (t_top[t] - 65.0) - 0.006 * (t_tray5[t_prev] - 69.5) + 0.012 * (r_reflux[t_prev] - 1.5) + rng.normal(0.0, 0.0012)
                y_top[t] = float(np.clip(y_raw, 0.85, 0.999))

            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["timestamp", *SENSOR_COLS, "y_top_purity"])
                for t in range(n_steps):
                    w.writerow([
                        t,
                        round(float(t_top[t]), 4),
                        round(float(t_tray5[t]), 4),
                        round(float(t_bot[t]), 4),
                        round(float(p_bar[t]), 5),
                        round(float(r_reflux[t]), 4),
                        round(float(f_feed[t]), 3),
                        round(float(y_top[t]), 5),
                    ])
            n_rows = n_steps
            source = f"synthetic_plant_ar1({n_steps})"

        return ArtifactRecord(
            artifact_id=new_artifact_id("ds"),
            kind="dataset",
            domain="time_series",
            name="distillation_soft_sensor_ts",
            uri=str(out_csv),
            sha256=sha256_file(out_csv),
            producer_plugin=self.manifest.plugin_id,
            metadata={"rowCount": n_rows, "source": source, "target": "y_top_purity"},
        )


class TimeSeriesLagPrepPlugin:
    """Prep plugin building causal lag features + strict chronological train/test split."""

    manifest = PluginManifest(
        plugin_id="prep.timeseries_chronological",
        stage="prep",
        domains=("time_series",),
        version="0.1.0",
        description="Builds causal lag-1 sensor features and enforces strict chronological train/test split.",
        requires_engine=False,
        default_config={"split_strategy": "chronological", "train_ratio": 0.75},
    )

    def run(
        self,
        *,
        dataset: ArtifactRecord,
        work_dir: Path,
        config: dict[str, Any],
        seed: int,
    ) -> ArtifactRecord:
        work_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str]] = []
        with Path(dataset.uri).open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append(r)

        feature_names = [*SENSOR_COLS, *[f"{c}_lag1" for c in SENSOR_COLS]]
        X_all, y_all = [], []
        for t in range(1, len(rows)):
            cur = [float(rows[t][c]) for c in SENSOR_COLS]
            lag1 = [float(rows[t - 1][c]) for c in SENSOR_COLS]
            X_all.append(cur + lag1)
            y_all.append(float(rows[t]["y_top_purity"]))

        X_arr = np.asarray(X_all, dtype=np.float64)
        y_arr = np.asarray(y_all, dtype=np.float64)
        strategy = str(config.get("split_strategy", "chronological")).strip().lower()
        cut = int(len(y_arr) * float(config.get("train_ratio", 0.75)))

        if strategy == "random":
            # Only here so tests can verify strict guardrails reject random split on time_series!
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(y_arr))
            X_tr, y_tr = X_arr[perm[:cut]], y_arr[perm[:cut]]
            X_te, y_te = X_arr[perm[cut:]], y_arr[perm[cut:]]
        else:
            X_tr, y_tr = X_arr[:cut], y_arr[:cut]
            X_te, y_te = X_arr[cut:], y_arr[cut:]

        split_path = work_dir / "timeseries_split.npz"
        np.savez(
            split_path,
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            feature_names=np.asarray(feature_names),
            target_name=np.asarray("y_top_purity"),
        )
        return ArtifactRecord(
            artifact_id=new_artifact_id("spl"),
            kind="split",
            domain="time_series",
            name="soft_sensor_chronological_split",
            uri=str(split_path),
            sha256=sha256_file(split_path),
            producer_plugin=self.manifest.plugin_id,
            parent_ids=(dataset.artifact_id,),
            metadata={
                "splitStrategy": strategy,
                "trainCount": int(len(y_tr)),
                "testCount": int(len(y_te)),
                "featureNames": feature_names,
            },
        )

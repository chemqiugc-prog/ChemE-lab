"""Template 1: Molecular Property Prediction (Normal Boiling Point from SMILES/Descriptors).

Runs 100% WITHOUT any process simulation engine, demonstrating:
- Data Collection from real curated organic compounds (or user CSV)
- Pure-Python SMILES descriptor extraction + Chemical-Family anti-leakage split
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

# Real industrial organic compounds: (name, family, smiles, MW, Tb_K)
_CURATED_MOLECULES: tuple[tuple[str, str, str, float, float], ...] = (
    # Alkanes
    ("methane", "alkane", "C", 16.04, 111.7),
    ("ethane", "alkane", "CC", 30.07, 184.6),
    ("propane", "alkane", "CCC", 44.10, 231.1),
    ("n_butane", "alkane", "CCCC", 58.12, 272.7),
    ("n_pentane", "alkane", "CCCCC", 72.15, 309.2),
    ("n_hexane", "alkane", "CCCCCC", 86.18, 341.9),
    ("n_heptane", "alkane", "CCCCCCC", 100.20, 371.6),
    ("n_octane", "alkane", "CCCCCCCC", 114.23, 398.8),
    ("n_nonane", "alkane", "CCCCCCCCC", 128.26, 424.0),
    ("n_decane", "alkane", "CCCCCCCCCC", 142.28, 447.3),
    # Alcohols
    ("methanol", "alcohol", "CO", 32.04, 337.8),
    ("ethanol", "alcohol", "CCO", 46.07, 351.4),
    ("1_propanol", "alcohol", "CCCO", 60.10, 370.3),
    ("1_butanol", "alcohol", "CCCCO", 74.12, 390.9),
    ("1_pentanol", "alcohol", "CCCCCO", 88.15, 411.1),
    ("1_hexanol", "alcohol", "CCCCCCO", 102.17, 430.2),
    ("1_heptanol", "alcohol", "CCCCCCCO", 116.20, 449.5),
    ("1_octanol", "alcohol", "CCCCCCCCO", 130.23, 468.3),
    # Aromatics
    ("benzene", "aromatic", "c1ccccc1", 78.11, 353.2),
    ("toluene", "aromatic", "Cc1ccccc1", 92.14, 383.8),
    ("ethylbenzene", "aromatic", "CCc1ccccc1", 106.17, 409.3),
    ("p_xylene", "aromatic", "Cc1ccc(C)cc1", 106.17, 411.5),
    ("propylbenzene", "aromatic", "CCCc1ccccc1", 120.19, 432.4),
    ("butylbenzene", "aromatic", "CCCCc1ccccc1", 134.22, 456.4),
    # Ketones
    ("acetone", "ketone", "CC(=O)C", 58.08, 329.2),
    ("2_butanone", "ketone", "CCC(=O)C", 72.11, 352.8),
    ("2_pentanone", "ketone", "CCCC(=O)C", 86.13, 375.4),
    ("2_hexanone", "ketone", "CCCCC(=O)C", 100.16, 400.7),
    ("2_heptanone", "ketone", "CCCCCC(=O)C", 114.19, 424.2),
    # Esters
    ("methyl_acetate", "ester", "CC(=O)OC", 74.08, 330.0),
    ("ethyl_acetate", "ester", "CC(=O)OCC", 88.11, 350.2),
    ("propyl_acetate", "ester", "CC(=O)OCCC", 102.13, 374.7),
    ("butyl_acetate", "ester", "CC(=O)OCCCC", 116.16, 399.2),
    ("pentyl_acetate", "ester", "CC(=O)OCCCCC", 130.18, 422.2),
    # Carboxylic acids
    ("formic_acid", "acid", "O=CO", 46.03, 373.9),
    ("acetic_acid", "acid", "CC(=O)O", 60.05, 391.0),
    ("propionic_acid", "acid", "CCC(=O)O", 74.08, 414.3),
    ("butyric_acid", "acid", "CCCC(=O)O", 88.11, 436.9),
    ("valeric_acid", "acid", "CCCCC(=O)O", 102.13, 459.5),
    ("hexanoic_acid", "acid", "CCCCCC(=O)O", 116.16, 478.9),
)


def _featurize_smiles(smiles: str, mw: float) -> list[float]:
    s = smiles.strip()
    n_c = s.count("C") + s.count("c")
    n_o = s.count("O") + s.count("o")
    is_aromatic = 1.0 if "c1" in s else 0.0
    has_carbonyl = 1.0 if "=O" in s or "O=" in s else 0.0
    has_cooh = 1.0 if ("(=O)O" in s and not s.endswith("OC") and "(=O)OC" not in s) or s == "O=CO" else 0.0
    has_oh = 1.0 if (n_o >= 1 and not has_carbonyl) else 0.0
    has_ester = 1.0 if "(=O)OC" in s else 0.0
    return [
        float(mw),
        float(np.sqrt(max(mw, 0.0))),
        float(np.log1p(mw)),
        float(n_c),
        float(n_o),
        is_aromatic,
        has_carbonyl,
        has_oh,
        has_cooh,
        has_ester,
    ]


FEATURE_NAMES = ["MW", "sqrtMW", "logMW", "nC", "nO", "isAromatic", "hasCarbonyl", "hasOH", "hasCOOH", "hasEster"]


class MolBoilingPointDataPlugin:
    """Data Collection plugin for curated (or CSV-imported) molecular boiling points."""

    manifest = PluginManifest(
        plugin_id="data.molecular_tb_collection",
        stage="data_collection",
        domains=("molecular",),
        version="0.1.0",
        description="Collects curated 40-compound organic boiling point dataset (or loads custom CSV).",
        requires_engine=False,
        default_config={"csv_path": None},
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
        out_csv = work_dir / "molecules_tb.csv"
        custom_csv = config.get("csv_path")
        if custom_csv:
            out_csv.write_text(Path(custom_csv).read_text(encoding="utf-8"), encoding="utf-8")
            n_rows = sum(1 for _ in out_csv.open("r", encoding="utf-8")) - 1
            source = f"csv:{custom_csv}"
        else:
            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["name", "family", "smiles", "MW", "Tb_K"])
                for row in _CURATED_MOLECULES:
                    w.writerow(row)
            n_rows = len(_CURATED_MOLECULES)
            source = "curated_40_organics"

        return ArtifactRecord(
            artifact_id=new_artifact_id("ds"),
            kind="dataset",
            domain="molecular",
            name="molecular_boiling_points",
            uri=str(out_csv),
            sha256=sha256_file(out_csv),
            producer_plugin=self.manifest.plugin_id,
            metadata={"rowCount": n_rows, "source": source, "target": "Tb_K"},
        )


class MolFamilySplitPrepPlugin:
    """Prep plugin extracting SMILES descriptors + chemical-family anti-leakage split."""

    manifest = PluginManifest(
        plugin_id="prep.molecular_family_split",
        stage="prep",
        domains=("molecular",),
        version="0.1.0",
        description="Extracts SMILES descriptors and splits by homolog-pair scaffold groups to prevent leakage.",
        requires_engine=False,
        default_config={"split_strategy": "group", "test_fraction": 0.25},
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

        strategy = str(config.get("split_strategy", "group")).strip().lower()
        X_tr, y_tr, X_te, y_te = [], [], [], []

        if strategy == "random":
            # Deliberately supported only to test that strict guardrails block random splits!
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(rows))
            cut = int(len(rows) * (1.0 - float(config.get("test_fraction", 0.25))))
            tr_set = set(idx[:cut].tolist())
            for i, r in enumerate(rows):
                feat = _featurize_smiles(r["smiles"], float(r["MW"]))
                y = float(r["Tb_K"])
                (X_tr if i in tr_set else X_te).append(feat)
                (y_tr if i in tr_set else y_te).append(y)
        else:
            # Deterministic homolog-pair group split: groups consecutive homolog pairs within
            # each chemical family and holds out whole groups spanning the full boiling-point range.
            by_fam: dict[str, list[dict[str, str]]] = {}
            for r in rows:
                by_fam.setdefault(r["family"], []).append(r)
            for fam_idx, (_, members) in enumerate(sorted(by_fam.items())):
                members.sort(key=lambda item: float(item["MW"]))
                # Group into pairs (0-1, 2-3, 4-5, ...) and hold out one pair per family
                n_groups = max(1, (len(members) + 1) // 2)
                held_group = (fam_idx + 1) % n_groups
                for i, r in enumerate(members):
                    grp = i // 2
                    feat = _featurize_smiles(r["smiles"], float(r["MW"]))
                    y = float(r["Tb_K"])
                    if grp == held_group:
                        X_te.append(feat)
                        y_te.append(y)
                    else:
                        X_tr.append(feat)
                        y_tr.append(y)

        split_path = work_dir / "molecular_split.npz"
        np.savez(
            split_path,
            X_train=np.asarray(X_tr, dtype=np.float64),
            y_train=np.asarray(y_tr, dtype=np.float64),
            X_test=np.asarray(X_te, dtype=np.float64),
            y_test=np.asarray(y_te, dtype=np.float64),
            feature_names=np.asarray(FEATURE_NAMES),
            target_name=np.asarray("Tb_K"),
        )
        return ArtifactRecord(
            artifact_id=new_artifact_id("spl"),
            kind="split",
            domain="molecular",
            name="molecular_tb_split",
            uri=str(split_path),
            sha256=sha256_file(split_path),
            producer_plugin=self.manifest.plugin_id,
            parent_ids=(dataset.artifact_id,),
            metadata={
                "splitStrategy": strategy,
                "trainCount": len(y_tr),
                "testCount": len(y_te),
                "featureNames": FEATURE_NAMES,
            },
        )

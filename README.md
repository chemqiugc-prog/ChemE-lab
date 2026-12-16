# ProAct Lab

**Universal AI4ChemE Microkernel, Artifact Lineage Registry & Plugin-Based Data-to-Application Lab** — covering **molecular property prediction, reaction modeling, process systems, and industrial time-series** under one unified, AI-orchestrable framework.

## Architecture Overview

```text
                ┌──────────────────────────────────────────────────────────┐
                │   Microkernel + Artifact & Lineage Registry (SQLite)     │
                │   proact_lab_core/ (Protocols · Guardrails · SHA-256)    │
                └────────────────────────────┬─────────────────────────────┘
                                             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │                  Universal 5-Stage Data-to-Application Pipeline                  │
  │                                                                                  │
  │  ① DataPlugin       ② PrepPlugin          ③ TrainPlugin   ④ EvalPlugin   ⑤ App   │
  │  (Collect / Gen) -> (Anti-Leakage Split) -> (Any Arch) -> (Metric+Gate) -> Serve │
  └──────────────────────────────────────────────────────────────────────────────────┘
        ▲ Optional Domain Engine Plugins (ONLY mounted when needed, e.g. Process Engine)
```

### Repository Layout

```text
proact-lab/
├── proact_lab_core/   # Thin Universal Microkernel, SQLite ArtifactRegistry, 5 Protocols & Anti-Leakage Guardrails
├── plugins/           # Cross-domain vertical plugins (Phase 1: Molecular Boiling Point & Industrial Time-Series Soft-Sensor)
├── cli/               # Headless CLI (`proact-lab info | plugins | run | registry | lineage | predict`)
├── docs/              # Beginner-friendly GETTING_STARTED.md
├── tests/             # Automated verification suite (5/5 passing)
├── PROGRESS.md        # Live phase-by-phase development progress ledger
└── pyproject.toml     # Editable package config exposing `proact-lab` CLI
```

## Quick Start

```bash
git clone https://github.com/chemqiugc-prog/proact-lab.git
cd proact-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Inspect mounted plugins & templates
proact-lab info
proact-lab plugins

# 2. Run Template 1: Molecular Boiling Point Prediction (engine-free)
proact-lab run --template molecular_tb

# 3. Run Template 2: Industrial Distillation Soft-Sensor (same kernel, engine-free)
proact-lab run --template industrial_soft_sensor

# 4. Inspect registered artifacts & trace SHA-256 lineage
proact-lab registry
proact-lab lineage <app_artifact_id>

# 5. Run automated tests
pytest -v
```

## Documentation

- 📗 **[零基础上手手册](docs/GETTING_STARTED.md)** — 面向无编程基础读者，从终端、虚拟环境、安装，到跑通分子性质预测与工业时序软测量全流程及血缘溯源的逐步教程。
- 📋 **[项目进度台账](PROGRESS.md)** — 每个阶段的开发进度、已验收成果与下一步路线。

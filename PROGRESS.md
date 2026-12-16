# ProAct Lab 开发进度台账（Progress Ledger）

本文件随每个阶段同步更新，客观记录已完成内容、自动化验收结果与下一步计划。

| 阶段 | 状态 | 完成内容 | 核心模块 | 自动化测试 |
| :--- | :---: | :--- | :--- | :---: |
| **Phase 1** | ✅ 已完成 | 搭建跨场景通用微内核 `LabKernel`、SQLite WAL 资产与 SHA-256 血缘档案室 `ArtifactRegistry`、5 阶段标准插件契约（`Data → Prep → Train → Eval → App` + 可选 `DomainEngine`）、领域防泄露门禁（时序禁随机切分、分子禁随机切分、Eval 未过阻断 App 发布）；零修改内核跑通 **分子沸点预测** 与 **工业精馏软测量时序** 两个跨领域无引擎样板，提供 `proact-lab` CLI 与零基础手册 | `proact_lab_core/`、`plugins/{molecular_property,industrial_timeseries,tabular_shared}.py`、`cli/main.py`、`docs/GETTING_STARTED.md` | `5 passed` (0.62s) |
| **Phase 2** | ⏳ 待开始 | 接入可选领域引擎插件（`ProcessEnginePlugin` 桥接 `proact-studio` 高速仿真与 `ProSpec-Net` 流程恢复），验证“带引擎”与“无引擎”场景在同一微内核下无缝共存 | `plugins/process_systems/` | — |
| **Phase 3** | ⏳ 待开始 | 增加反应预测样板（反应家族切分）与高级训练器插件（PyTorch / Sklearn MLP / GNN 适配器）及多模型对比报告 | `plugins/reaction_prediction/` | — |
| **Phase 4** | ⏳ 待开始 | 接入 ProAct AI 编排层（自然语言目标 → 自动生成 `PipelineSpec` → 在防泄露与物理门禁内自主试错迭代 Data → App） | `proact_lab_core/orchestrator.py` | — |

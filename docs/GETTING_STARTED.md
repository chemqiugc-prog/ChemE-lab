# ProAct Lab 零基础上手手册

> **这份手册写给谁**
> 写给没有系统学过计算机、但希望自己在电脑上运行 **ProAct Lab**（通用化工 AI 实验台）的工程师和研究者。
> 你不需要提前懂编程。本手册按 **“基础概念 → 安装准备 → 逐条命令讲解 → 双场景完整实战 → 常见报错排查”** 的顺序，一步一步带你跑通。

---

## 目录

- [第 1 章 先认识 5 个核心概念](#第-1-章-先认识-5-个核心概念)
- [第 2 章 第一次安装 ProAct Lab](#第-2-章-第一次安装-proact-lab)
- [第 3 章 每次使用前的固定准备动作](#第-3-章-每次使用前的固定准备动作)
- [第 4 章 ProAct Lab 全部命令逐个讲解](#第-4-章-proact-lab-全部命令逐个讲解)
- [第 5 章 实战一：零引擎跑通「分子沸点预测」全流程](#第-5-章-实战一零引擎跑通分子沸点预测全流程)
- [第 6 章 实战二：零改内核跑通「工业精馏软测量时序」全流程](#第-6-章-实战二零改内核跑通工业精馏软测量时序全流程)
- [第 7 章 怎么查看数据与模型的“血缘身份证”](#第-7-章-怎么查看数据与模型的血缘身份证)
- [第 8 章 常见报错与排查](#第-8-章-常见报错与排查)
- [第 9 章 术语速查表](#第-9-章-术语速查表)

---

## 第 1 章 先认识 5 个核心概念

### 1.1 ProAct Lab 是什么？
**ProAct Lab** 是一个面向化工全场景的 AI 科研与落地实验台，统一支持 **分子性质预测、反应预测、工艺流程优化、工业时序软测量** 等不同方向。
它的核心特点是：**无论做什么化工 AI 任务，都走同一套 5 步流水线（Pipeline）**：

```text
① 数据接入 (Data)  ──▶  ② 特征与防泄露切分 (Prep)  ──▶  ③ 模型训练 (Train)
                                                              │
⑤ 打包成可调用应用 (App)  ◀──  ④ 质检与物理门禁 (Eval)  ◀──────┘
```

### 1.2 微内核（Microkernel）与插件（Plugin）
- **微内核（`proact_lab_core/`）**：就像一块“标准主板”，自己不管具体是分子、时序还是精馏塔，只负责按顺序调度上面 5 个步骤，并检查有没有违规（例如数据泄露）。
- **插件（`plugins/`）**：就像插在主板上的“功能卡”。做分子预测时插上分子数据插件；做工业时序时换成时序插件；需要流程模拟时再额外插上可选的**领域计算引擎插件（Engine）**。**主板本身一行代码都不用改。**

### 1.3 资产档案室（Artifact Registry）与血缘（Lineage）
- 以前做科研，文件夹里很容易堆满 `model_v1.npz`、`model_final_2.npz`，过两周就忘了哪个模型是用哪批数据训的。
- ProAct Lab 内置了一个 **SQLite 档案室**（默认保存在 `.proact_lab/registry.sqlite3`）。每一步产生的数据集、切分结果、模型权重、评测报告、应用包，都会自动贴上唯一编号（如 `ds_...`、`mdl_...`、`app_...`）和 **SHA-256 指纹**，并记录“谁生成了谁”。
- 这条从原始数据一路追溯到最终应用的链条，就叫 **血缘（Lineage）**。

### 1.4 防泄露门禁（Anti-Leakage Guardrails）
- 在化工 AI 里，最容易犯的错误是“切分数据集时把不该看的信息漏给了训练集”：
  - **工业时序** 如果随机打乱切分，等于让模型偷看了未来时刻的传感器读数，测试分数虚高但上线必崩；
  - **分子性质** 如果随机切分，相似同系物会同时出现在训练集和测试集。
- ProAct Lab 在微内核里内置了**强制防泄露门禁**：时序任务必须按时间顺序切分（`chronological`），分子任务必须按基团/同系物分组切分（`group` / `scaffold`），否则系统会直接拦截报错。
- 同样，如果第 ④ 步质检门禁没通过（例如 $R^2$ 低于阈值或预测值违反物理范围），第 ⑤ 步打包应用也会被自动阻断（`gate_blocked`）。

### 1.5 终端、虚拟环境与 CLI
- **终端（Terminal）**：在 macOS 按 `Command + 空格` 输入 `Terminal` 打开的命令窗口。
- **虚拟环境（`.venv`）**：只属于本项目的独立 Python 运行环境，避免不同项目依赖包冲突。
- **CLI（命令行界面）**：在终端里输入 `proact-lab ...` 并按回车即可操作整个实验台，所有输出都是整齐的 JSON，既方便人看，也方便未来让 AI 自动读取编排。

---

## 第 2 章 第一次安装 ProAct Lab

按顺序把下面每一行复制到终端里回车执行（只需做一次）：

```bash
# 1. 下载代码到本地电脑
git clone https://github.com/chemqiugc-prog/proact-lab.git

# 2. 进入项目文件夹
cd proact-lab

# 3. 创建并激活专属 Python 虚拟环境（要求 Python 3.11+）
python3 -m venv .venv
source .venv/bin/activate

# 4. 以可编辑模式安装 ProAct Lab 及测试工具
pip install -e ".[dev]"

# 5. 验证安装成功（看到 5 passed 即完全正常）
pytest -v
```

**预期结果**：终端最后一行显示 `5 passed in 0.xx s`，并且命令行左侧出现 `(.venv)` 标记。

---

## 第 3 章 每次使用前的固定准备动作

以后每次重新打开终端，只需要做两步：

```bash
cd ~/你的路径/proact-lab
source .venv/bin/activate
```

如果要同步远程仓库最新进度：

```bash
git pull origin main
```

---

## 第 4 章 ProAct Lab 全部命令逐个讲解

所有命令都以 `proact-lab` 开头。你可以随时加 `--help` 查看帮助（如 `proact-lab run --help`）。

| 命令 | 作用 | 示例 |
| :--- | :--- | :--- |
| `proact-lab info` | 查看实验台版本、内置模板列表与已挂载插件数量 | `proact-lab info` |
| `proact-lab plugins` | 列出所有已挂载插件（可按 `--stage` 或 `--domain` 筛选） | `proact-lab plugins --domain molecular` |
| `proact-lab run` | 一键跑完 5 步 Data → App 全流程并自动登记档案室 | `proact-lab run --template molecular_tb` |
| `proact-lab registry` | 查看档案室里登记过的所有数据集、模型与应用包 | `proact-lab registry --kind app_bundle` |
| `proact-lab lineage` | 追溯某个资产从源数据到应用的完整血缘链条 | `proact-lab lineage app_xxxxxxxxxxxx` |
| `proact-lab predict` | 用通过质检门禁的应用包做实时推理预测 | `proact-lab predict --app-id app_... --input '{...}'` |

> **小提示**：所有命令默认使用 `.proact_lab/registry.sqlite3` 作为档案室。如果你想单独开一个临时档案室做实验，在 `proact-lab` 后面加上 `--db /tmp/my_lab.sqlite3` 即可（注意 `--db` 放在子命令前面，例如 `proact-lab --db /tmp/my_lab.sqlite3 run --template molecular_tb`）。

---

## 第 5 章 实战一：零引擎跑通「分子沸点预测」全流程

这个场景展示：**手里有分子数据时，完全不需要启动流程模拟引擎**，直接从 40 种真实有机物的 SMILES 结构出发，训练一个沸点预测模型并上线预测。

### 第 1 步：一键运行 5 步流水线
```bash
proact-lab run --template molecular_tb
```

你会看到一段 JSON 输出，重点关注这几行：
- `"status": "completed"` → 5 步全部成功，且通过了物理范围与精度门禁；
- `"evalPassed": true` → 质检通过；
- `"metrics"` → 显示测试集上的 `r2`、`mae`（平均绝对误差，单位 K）和 `physicalViolations: 0`；
- `"artifacts" → "appBundle" → "artifactId"` → 记下这一串以 `app_` 开头的编号（例如 `app_3f8a1b2c4d5e`）。

### 第 2 步：用刚训好的应用包做实时沸点预测
把下面的 `app_替换成你的编号` 换成第 1 步输出的真实 `artifactId`（以苯为例，分子量 `78.11`，6 个碳，芳香环 `1`）：

```bash
proact-lab predict \
  --app-id app_替换成你的编号 \
  --input '{"MW": 78.11, "sqrtMW": 8.838, "logMW": 4.371, "nC": 6, "nO": 0, "isAromatic": 1, "hasCarbonyl": 0, "hasOH": 0, "hasCOOH": 0, "hasEster": 0}'
```

**预期结果**：返回 `"target": "Tb_K"` 和接近真实沸点（353.2 K）的预测值。

---

## 第 6 章 实战二：零改内核跑通「工业精馏软测量时序」全流程

这个场景展示：**同一个微内核一行代码都不改，换一组插件就能直接做工业传感器时序建模**（根据塔顶/塔板温度、压力、回流比、进料流量及其 1 步滞后历史，在线软测量塔顶产品纯度）。

```bash
proact-lab run --template industrial_soft_sensor
```

**观察输出里的 `guardrailNotes`**：
1. `"Running in engine-free data-driven mode"` → 无需流程模拟引擎；
2. `"PASS split guardrail: domain='time_series' uses 'chronological'."` → 自动确认按严格时间先后切分（前 75% 训练，后 25% 未来盲测，杜绝未来信息泄露）；
3. `"Eval gate: PASS"` → 软测量纯度测试集 $R^2 > 0.90$、误差 `< 0.005` 且无越界值，自动打包成 `app_...` 应用包。

如果你手里有自己的工厂传感器 CSV 文件（包含 `T_top_C, T_tray5_C, T_bot_C, P_bar, R_reflux, F_feed, y_top_purity` 列），只需加一个 `--csv` 参数就能直接跑自己的数据：

```bash
proact-lab run --template industrial_soft_sensor --csv /你的路径/plant_data.csv
```

---

## 第 7 章 怎么查看数据与模型的“血缘身份证”

```bash
# 查看档案室里所有已通过质检的应用包
proact-lab registry --kind app_bundle

# 追溯某个应用包的完整血缘（Dataset -> Split -> Model -> Eval -> App）
proact-lab lineage app_替换成你的编号
```

终端会按先后顺序列出全部 5 个环节的 `artifactId`、`producer`（由哪个插件生成）、以及前 16 位 `sha256` 文件指纹。以后不管过多久，你都能 100% 说清楚任意一个模型的来龙去脉。

---

## 第 8 章 常见报错与排查

| 报错现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| `command not found: proact-lab` | 没有激活虚拟环境，或未执行安装 | 先跑 `source .venv/bin/activate`，若还报错再跑 `pip install -e ".[dev]"` |
| `GuardrailViolationError: splitStrategy='random' is not allowed` | 触发了领域防泄露保护（例如在时序或分子任务中误用了随机切分） | 这是系统在帮你防呆：时序请用 `chronological`，分子请用 `group` / `scaffold` |
| `status: "gate_blocked"` | 模型虽然训完了，但测试集指标未达到质检门禁（`min_r2` / 物理范围） | 系统自动拦截了不合格模型上线；请检查特征、数据质量或调整模型超参数后重训 |
| `Artifact not found: app_...` | 查错档案室路径，或编号复制不完整 | 先用 `proact-lab registry --kind app_bundle` 复制完整 `artifactId`，并确认 `--db` 路径一致 |
| `git pull` 提示本地文件冲突被中止 | 本地修改过文档或配置文件 | 先执行 `git stash`，再执行 `git pull origin main` |

---

## 第 9 章 术语速查表

- **Pipeline（流水线）**：把“数据 → 切分 → 训练 → 评测 → 应用”串成一条自动化流程。
- **Artifact（资产）**：流水线每一步产出的文件记录（数据集、模型权重、评测报告等），带唯一编号和指纹。
- **Registry（档案室）**：存放所有资产记录和血缘关系的 SQLite 数据库。
- **SHA-256 指纹**：根据文件内容算出的唯一加密摘要，文件内容哪怕改了一个小数点，指纹都会彻底改变。
- **Guardrail（防呆门禁）**：微内核强制执行的科学底线检查，防止数据泄露或不合格模型上线。

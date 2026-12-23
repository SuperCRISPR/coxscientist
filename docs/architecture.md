> 这是竞赛期间的系统设计方案。实际可运行的功能及其范围请参阅[项目首页](../README.md)。

# 基于 OpenAI Agents SDK + Codex + Temporal 的多 Agent 科研系统方案

> 面向 `MutiAgentTask_description.md` 中的蛋白质动态构象系综预测比赛任务。本文档给出可落地的多 Agent 架构、管道式文件通信、文献数据库与知识图谱设计、Temporal 长流程编排、GROMACS 外部程序融合，以及 Codex/skills/MCP 的部署方式。

## 1. 目标与设计原则

### 1.1 比赛目标拆解

系统需要完成从「文献调研 → 模型方案 → 代码实现 → 训练/推理 → 构象 ensemble 生成 → 物理与结构评估 → 报告撰写 → 自迭代优化」的闭环。

核心约束：

- 输入通常只有单链蛋白质序列、链数量、参考构象数。
- 不使用本赛题原始 MD 轨迹、晶体结构或 NMR ensemble 作为输入。
- 可使用公开预训练模型、公开数据库、通用力场和公开 benchmark。
- 最终需产出 Agent 系统、训练/微调模型、构象 ensemble、自动撰写技术报告。

### 1.2 架构原则

- **Temporal 负责编排**：长流程、重试、定时等待、心跳、取消、恢复、跨机器任务队列。
- **OpenAI Agents SDK 负责智能体运行时**：Agent 定义、工具调用、结构化输出、handoff/agent-as-tool、tracing、MCP 集成。
- **Codex 负责编码型执行**：仓库内代码修改、实验脚本生成、测试修复、评审；可由人交互使用，也可作为受限工具由 Agent 调用。
- **文件管道作为 Agent 间标准通信**：所有跨阶段依赖均落到本地文件、manifest、SQLite 数据库和知识图谱快照，避免只依赖对话上下文。
- **外部科学程序通过专用 Agent + Temporal Activity 调用**：GROMACS、结构分析脚本、训练脚本等不直接在 Workflow 中执行，而在 Activity/worker 中执行。
- **可追溯与可复现**：每个结论、实验、模型变更、评估结果都记录来源、参数、代码版本和 artifact hash。

## 2. 总体架构

```text
┌────────────────────────────────────────────────────────────────┐
│                         User / Team                             │
│   任务输入、审批、人工评审、最终提交                              │
└───────────────┬────────────────────────────────────────────────┘
                │
┌───────────────▼────────────────────────────────────────────────┐
│                    Temporal Orchestrator                         │
│  ResearchWorkflow / ExperimentWorkflow / MDWorkflow / ReportFlow │
│  timers · retries · signals · queries · heartbeats · task queues │
└───────┬────────────┬───────────────┬───────────────┬───────────┘
        │            │               │               │
┌───────▼──────┐ ┌───▼─────────┐ ┌───▼─────────┐ ┌───▼──────────┐
│ Agents SDK   │ │ Codex CLI/  │ │ GROMACS/MD  │ │ Data/KG       │
│ Agent Runtime│ │ Codex Tool  │ │ Workers     │ │ Workers       │
│              │ │             │ │             │ │               │
│ literature   │ │ code patch  │ │ grompp      │ │ SQLite/FTS    │
│ planner      │ │ tests       │ │ mdrun       │ │ vector index  │
│ model design │ │ scripts     │ │ analysis    │ │ graph export  │
│ report       │ │ reviews     │ │ log monitor │ │ provenance    │
└───────┬──────┘ └─────┬───────┘ └─────┬───────┘ └─────┬────────┘
        │              │               │               │
┌───────▼──────────────▼───────────────▼───────────────▼────────┐
│                    Artifact & Pipeline Bus                     │
│  runs/{run_id}/db/project.sqlite                               │
│  runs/{run_id}/kg/knowledge_graph.graphml                       │
│  runs/{run_id}/artifacts/**                                    │
│  runs/{run_id}/messages/*.jsonl                                │
│  runs/{run_id}/logs/**                                         │
│  runs/{run_id}/decisions/*.md                                  │
└────────────────────────────────────────────────────────────────┘
```

### 2.1 推荐组件

| 层级 | 推荐实现 | 作用 |
|---|---|---|
| Agent Runtime | OpenAI Agents SDK | 定义不同功能 Agent、工具、handoff、结构化输出、tracing |
| Coding Worker | Codex CLI / Agents SDK Codex tool | 代码实现、脚本生成、测试、review、repo 内迭代 |
| Orchestration | Temporal Python SDK | 长任务状态、重试、定时器、Activity 心跳、跨 worker 调度 |
| Local DB | SQLite + FTS5 + SQLAlchemy | 文献摘要、实验、消息、决策、artifact 元数据 |
| Vector Index | sqlite-vec / LanceDB / FAISS | 文献 chunk、代码片段、实验记录检索 |
| Knowledge Graph | SQLite graph tables + NetworkX export；可升级 Neo4j | 实体关系、方法依赖、证据链、假设追踪 |
| MD Engine | GROMACS | 对生成构象做短程弛豫/稳定性/能量评估 |
| Metrics | MDAnalysis / MDTraj / BioPython / PyTorch | RMSD、RMSF、pairwise RMSD、PCA、clash、Ramachandran、能量趋势 |
| Experiment Tracking | SQLite + artifacts；可升级 MLflow/W&B | 训练、推理、MD、评估版本管理 |

## 3. Agent 角色与职责

### 3.1 Agent 列表

| Agent | 主要职责 | 输入 | 输出 | 关键工具 |
|---|---|---|---|---|
| `DirectorAgent` | 总控、阶段推进、冲突仲裁、向 Temporal 发起子流程 | 任务 JSON、当前 run 状态 | 阶段计划、任务分配、最终决策 | Temporal client、DB、artifact reader |
| `RequirementAgent` | 解读比赛约束、生成合规清单、维护禁用数据规则 | `MutiAgentTask_description.md`、比赛规则 | `constraints.md`、`submission_checklist.md` | 文件读写、规则校验 |
| `LiteratureScoutAgent` | 检索论文、代码库、benchmark、已有模型 | 研究问题、反馈文档 | paper list、repo list、检索记录 | Web/PubMed/arXiv/PDB MCP、DB |
| `PaperReaderAgent` | 精读论文并结构化总结 | PDF、代码 README、论文链接 | 摘要 Markdown、结构化 JSON、claims | PDF parser、structured output、DB |
| `KGCuratorAgent` | 从摘要中抽取实体关系，维护知识图谱 | paper summaries、claims | KG upsert、graph snapshot、证据链 | SQLite/Neo4j MCP、NetworkX |
| `PlannerAgent` | 将文献与需求转化为技术路线和实验计划 | DB、KG、summary docs、feedback | `model_plan_vN.md`、实验矩阵 | DB/KG query、artifact reader |
| `ModelArchitectAgent` | 设计生成模型改造方案、损失、采样策略 | plan、文献证据、已有代码 | model spec、ablation plan | DB、代码搜索、数学推导工具 |
| `CodexCodingAgent` | 实现模型、训练、评估、提交脚本 | model spec、issue doc | repo patch、tests、run scripts | Codex CLI、shell、apply_patch、MCP |
| `ExperimentAgent` | 发起训练/推理实验，解析日志，生成中间结论 | run config、代码版本 | metrics、failure report、next actions | Temporal、GPU worker、log parser |
| `GromacsScriptAgent` | 编写 GROMACS `.mdp`、shell/python wrapper、输入转换 | predicted PDB ensemble | GROMACS job bundle | force field docs、file writer |
| `GromacsMonitorAgent` | 运行/恢复 GROMACS，tail log，心跳上报 | job bundle | status.json、md.log tail、checkpoint | Temporal Activity、subprocess、GROMACS |
| `MDAnalysisAgent` | 读取 MD/结构分析结果，评价物理合理性 | `.xtc/.trr/.edr/.gro/.pdb` | stability report、metric JSON | MDAnalysis/MDTraj/GROMACS tools |
| `EvaluatorAgent` | 汇总比赛指标代理评估与隐式评分 proxy | generated ensemble、MD report | `evaluation_report.md` | RMSD/RMSF/PCA/clash/Rama scripts |
| `ReportWriterAgent` | 自动撰写论文式技术报告与最终说明 | decisions、results、figures | `final_report.md` | DB/KG、figure reader、citation manager |
| `ReviewerAgent` | 合规、复现、代码质量、数据污染检查 | 全部 artifacts | review comments、blockers | DB、git diff、rule checker |

### 3.2 Agent 协作模式

使用三种协作方式组合：

1. **标准文件管道**：跨阶段、可复现、需要留痕的通信都走文件和数据库。
2. **Agents SDK handoff / agents-as-tools**：适合短链路实时协作，例如 `PlannerAgent` 调用 `KGCuratorAgent` 查询证据，或 `DirectorAgent` 将一个问题交给 `ModelArchitectAgent`。
3. **Temporal Workflow / Activity**：适合长耗时、可失败、可重试的任务，例如训练、GROMACS、批量文献解析、批量推理。

## 4. 文件管道与本地数据库

### 4.1 目录约定

```text
runs/
  {run_id}/
    config/
      task.json
      constraints.md
      run_config.yaml
    db/
      project.sqlite
    kg/
      knowledge_graph.graphml
      knowledge_graph.json
    messages/
      literature_to_planner.jsonl
      planner_to_literature.jsonl
      experiment_to_planner.jsonl
      md_to_evaluator.jsonl
    artifacts/
      literature/
        papers/{paper_id}.pdf
        summaries/{paper_id}.md
        summaries/{paper_id}.json
        synthesis/literature_synthesis_v1.md
      planning/
        research_questions.md
        model_plan_v1.md
        model_plan_v2.md
        decision_records/
      coding/
        issues/
        patches/
        reviews/
      experiments/
        train/{experiment_id}/
        inference/{experiment_id}/
      md/
        {md_job_id}/
          inputs/
          scripts/
          gromacs/
          logs/
          status.json
          analysis/
      evaluation/
      reports/
    logs/
      temporal_worker.log
      agent_traces/
```

### 4.2 Agent 消息 envelope

所有文件级消息用 JSON Lines，便于 append、tail、恢复。

```json
{
  "schema_version": "agent-msg-v1",
  "run_id": "2026-04-27-protein-ensemble-001",
  "message_id": "msg_000123",
  "from_agent": "LiteratureScoutAgent",
  "to_agent": "PlannerAgent",
  "artifact_type": "literature_synthesis",
  "paths": [
    "artifacts/literature/synthesis/literature_synthesis_v1.md"
  ],
  "db_refs": [
    "papers:bioemu_2025",
    "claims:claim_438"
  ],
  "kg_refs": [
    "Method:flow_matching",
    "Metric:pairwise_rmsd"
  ],
  "requires_feedback": true,
  "status": "ready_for_planning",
  "created_at": "2026-04-27T00:00:00Z",
  "checksum_sha256": "..."
}
```

### 4.3 文献调研 Agent 与计划撰写 Agent 的管道

```text
PlannerAgent 写入：
  artifacts/planning/research_questions.md
  messages/planner_to_literature.jsonl

LiteratureScoutAgent / PaperReaderAgent 读取：
  research_questions.md
  planner_to_literature.jsonl

LiteratureScoutAgent / PaperReaderAgent 写入：
  db/project.sqlite: papers, summaries, claims, entities, relations
  artifacts/literature/summaries/*.md
  artifacts/literature/synthesis/literature_synthesis_vN.md
  messages/literature_to_planner.jsonl

PlannerAgent 再读取：
  DB + KG + summaries + synthesis + literature_to_planner messages

PlannerAgent 输出：
  artifacts/planning/model_plan_vN.md
  artifacts/planning/decision_records/DR-*.md
```

### 4.4 SQLite schema 建议

```sql
CREATE TABLE papers (
  paper_id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  authors TEXT,
  venue TEXT,
  year INTEGER,
  url TEXT,
  doi TEXT,
  local_path TEXT,
  source_type TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE paper_summaries (
  summary_id TEXT PRIMARY KEY,
  paper_id TEXT NOT NULL REFERENCES papers(paper_id),
  agent_name TEXT NOT NULL,
  summary_md_path TEXT NOT NULL,
  structured_json_path TEXT NOT NULL,
  key_contributions TEXT,
  limitations TEXT,
  relevance_score REAL,
  created_at TEXT NOT NULL
);

CREATE TABLE claims (
  claim_id TEXT PRIMARY KEY,
  paper_id TEXT NOT NULL REFERENCES papers(paper_id),
  claim_text TEXT NOT NULL,
  evidence_span TEXT,
  claim_type TEXT,
  confidence REAL,
  created_at TEXT NOT NULL
);

CREATE TABLE kg_nodes (
  node_id TEXT PRIMARY KEY,
  node_type TEXT NOT NULL,
  name TEXT NOT NULL,
  aliases TEXT,
  description TEXT,
  provenance TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE kg_edges (
  edge_id TEXT PRIMARY KEY,
  source_node_id TEXT NOT NULL REFERENCES kg_nodes(node_id),
  target_node_id TEXT NOT NULL REFERENCES kg_nodes(node_id),
  relation_type TEXT NOT NULL,
  evidence_claim_id TEXT REFERENCES claims(claim_id),
  confidence REAL,
  created_at TEXT NOT NULL
);

CREATE TABLE agent_messages (
  message_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  from_agent TEXT NOT NULL,
  to_agent TEXT NOT NULL,
  artifact_type TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE experiments (
  experiment_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  experiment_type TEXT NOT NULL,
  code_version TEXT,
  config_path TEXT,
  status TEXT,
  metrics_json_path TEXT,
  report_path TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE artifacts (
  artifact_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  artifact_type TEXT NOT NULL,
  path TEXT NOT NULL,
  sha256 TEXT,
  producer_agent TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE decisions (
  decision_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  title TEXT NOT NULL,
  decision_md_path TEXT NOT NULL,
  based_on_claims TEXT,
  based_on_experiments TEXT,
  created_at TEXT NOT NULL
);
```

### 4.5 知识图谱设计

节点类型：

- `Paper`：论文、preprint、技术报告。
- `Method`：diffusion、flow matching、RFdiffusion 改造、AF3/structure prior、energy-based refinement。
- `Model`：具体模型或代码库。
- `Dataset`：PDB、AlphaFold DB、UniRef、MD benchmark。
- `Metric`：Coverage RMSD、Precision RMSD、RMSF correlation、PCA coverage、clash score、Ramachandran。
- `Loss`：FAPE、RMSD loss、energy regularization、torsion loss、diversity loss。
- `Tool`：GROMACS、MDAnalysis、OpenMM、PyMOL、DSSP。
- `Experiment`：训练、推理、MD、ablation。
- `Finding`：实验结论或文献结论。

边类型：

- `PROPOSES`：论文提出方法。
- `USES`：模型使用数据、loss、工具。
- `IMPROVES`：方法改进指标或效率。
- `EVALUATED_BY`：方法由指标或实验评估。
- `SUPPORTS` / `CONTRADICTS`：claim 支持或反驳 hypothesis。
- `DERIVED_FROM`：当前方案来源于某文献/代码库。
- `FAILED_DUE_TO`：实验失败原因。

维护策略：

- PaperReaderAgent 每读完一篇论文必须产出 `entities`、`relations`、`claims`。
- KGCuratorAgent 只接受带 provenance 的 upsert，不允许无来源节点。
- 每次 PlannerAgent 产出模型计划时，必须列出引用的 `claim_id` 和 `edge_id`。
- 每次实验完成后，ExperimentAgent 将实验结论写成 `Finding` 节点，并连到对应 `Experiment`、`Model`、`Metric`。

## 5. 工作流程

### 5.1 主流程

```text
0. Bootstrap
   ├─ 创建 run_id、目录、SQLite、KG 初始 schema
   ├─ 写入 constraints.md 与 forbidden_data_policy.md
   └─ 启动 Temporal workflows 与 workers

1. Literature Sprint
   ├─ PlannerAgent 写 research_questions.md
   ├─ LiteratureScoutAgent 检索论文/代码/benchmark
   ├─ PaperReaderAgent 结构化阅读与总结
   ├─ KGCuratorAgent 更新知识图谱
   └─ 产出 literature_synthesis_vN.md

2. Model Planning Sprint
   ├─ PlannerAgent 读取 DB/KG/summary/feedback
   ├─ ModelArchitectAgent 设计候选路线
   ├─ ReviewerAgent 检查合规和风险
   └─ 产出 model_plan_vN.md + decision records

3. Coding Sprint
   ├─ CodexCodingAgent 拆分 issue
   ├─ Codex 修改模型、数据、训练、推理、评估代码
   ├─ 单元测试/小样本 smoke test
   └─ 产出 patch、review、可运行脚本

4. Training / Inference Sprint
   ├─ ExperimentAgent 提交训练任务
   ├─ Temporal 定期记录日志和 metrics
   ├─ 推理生成多构象 ensemble
   └─ 产出 experiment_report.md

5. Physics / MD Validation Sprint
   ├─ GromacsScriptAgent 生成 mdp、topology、run scripts
   ├─ GromacsMonitorAgent 运行 grompp/mdrun，tail md.log，心跳上报
   ├─ MDAnalysisAgent 解析能量、RMSD、Rg、clash、Rama、稳定性
   └─ 产出 md_validation_report.md

6. Self-Iteration Sprint
   ├─ EvaluatorAgent 汇总 proxy score 与失败模式
   ├─ PlannerAgent 更新研究问题和模型计划
   ├─ CodexCodingAgent 实现下一轮改动
   └─ 直到预算/截止时间/指标收敛

7. Finalization
   ├─ ReportWriterAgent 生成最终技术报告
   ├─ ReviewerAgent 检查提交格式和禁用数据合规
   └─ 打包模型、ensemble、报告、Agent 系统
```

### 5.2 阶段准入/退出标准

| 阶段 | 进入条件 | 退出条件 |
|---|---|---|
| Literature | `research_questions.md` 已生成 | 至少 N 篇核心论文摘要入库，KG 有可查询方法链 |
| Planning | synthesis、KG、constraints 可用 | `model_plan_vN.md` 通过 ReviewerAgent |
| Coding | model plan 已批准 | smoke test 通过，训练/推理脚本可运行 |
| Training | config、数据、代码版本固定 | metrics 与日志入库，失败也要有诊断报告 |
| MD Validation | ensemble 可用且格式正确 | GROMACS 状态、日志、分析报告入库 |
| Iteration | 评估报告存在 | 新 decision record 指明继续/停止/回滚 |
| Finalization | 候选模型和 ensemble 固定 | 提交包与报告通过 checklist |

## 6. OpenAI Agents SDK 实现方式

### 6.1 Agent 定义模板

```python
from pydantic import BaseModel
from agents import Agent, function_tool


class LiteratureSummary(BaseModel):
    paper_id: str
    title: str
    key_contributions: list[str]
    methods: list[str]
    datasets: list[str]
    metrics: list[str]
    limitations: list[str]
    relevance_to_competition: str
    claims: list[str]


@function_tool
async def write_literature_summary(summary: LiteratureSummary, run_id: str) -> str:
    """Write a structured literature summary to SQLite and Markdown artifacts."""
    # 生产实现：
    # 1. 写 runs/{run_id}/artifacts/literature/summaries/{paper_id}.json
    # 2. 写同名 .md
    # 3. upsert papers / paper_summaries / claims
    # 4. append messages/literature_to_planner.jsonl
    return f"summary stored for {summary.paper_id}"


paper_reader_agent = Agent(
    name="PaperReaderAgent",
    instructions=(
        "你是蛋白质构象生成方向的文献精读 Agent。"
        "阅读论文后必须抽取方法、数据、指标、限制、可复用代码线索和可验证 claim。"
        "输出必须可写入本地数据库与知识图谱。"
    ),
    tools=[write_literature_summary],
    output_type=LiteratureSummary,
)
```

### 6.2 Orchestrator Agent 模式

`DirectorAgent` 可以把专门 Agent 暴露为 tools，由它按阶段调用；对于需要保留完整职责边界的任务，使用 handoff。

```python
literature_tool = paper_reader_agent.as_tool(
    tool_name="read_paper",
    tool_description="Read one paper and write structured summary artifacts."
)

planner_agent = Agent(
    name="PlannerAgent",
    instructions="基于 DB/KG/summary 生成下一轮模型与实验计划。",
    tools=[literature_tool],
)
```

推荐规则：

- **agents-as-tools**：用于 Director/Planner 调用专门能力，结果回到同一上下文。
- **handoffs**：用于把任务所有权转交给另一个 Agent，例如从 Planner 转交给 Reviewer。
- **文件管道**：用于跨阶段硬依赖，尤其是文献总结、模型计划、实验报告和反馈文档。

### 6.3 MCP 集成

Agents SDK 可接入 MCP server，用于文献检索、PDB/UniProt 查询、SQLite/KG 读写、GROMACS job 管理等。

```python
from agents import Agent
from agents.mcp import MCPServerStreamableHttp


async with MCPServerStreamableHttp(
    params={"url": "https://developers.openai.com/mcp"}
) as openai_docs_mcp:
    docs_agent = Agent(
        name="OpenAIDocsAgent",
        instructions="回答 OpenAI SDK/Codex 相关实现问题时优先查询官方文档。",
        mcp_servers=[openai_docs_mcp],
    )
```

本项目可自建 MCP server：

- `project_fs_mcp`：受限读写 `runs/{run_id}` artifacts。
- `literature_mcp`：PubMed/arXiv/Semantic Scholar 检索和 PDF 缓存。
- `bio_db_mcp`：PDB、UniProt、AlphaFold DB 元数据查询。
- `project_db_mcp`：SQLite query/upsert，限制 SQL 模板。
- `kg_mcp`：图谱 upsert、邻居查询、路径查询、证据查询。
- `gromacs_job_mcp`：提交、取消、查询 MD job；实际执行仍交给 Temporal Activity。

## 7. Codex 的定位与使用

### 7.1 Codex 在系统中的两种角色

1. **交互式研发队友**：人类在终端运行 `codex`，让 Codex 修改仓库代码、补测试、review、调试。
2. **受控 Coding Worker**：由 `DirectorAgent` 或 Temporal Activity 调用 Codex CLI/Agents SDK Codex tool，执行边界清晰的 repo 内任务。

适合交给 Codex 的任务：

- 实现 `datasets/`、`models/`、`training/`、`inference/`、`evaluation/` 模块。
- 编写 GROMACS wrapper、MDAnalysis 解析脚本、submission packer。
- 根据 ExperimentAgent 的失败日志修复代码。
- 做仓库内 code review 和小范围 refactor。

不建议直接交给 Codex 的任务：

- 无边界地运行长时间训练或 MD；应交给 Temporal Activity。
- 无审批地删除大量数据或访问非项目路径。
- 直接使用比赛禁用数据源。

### 7.2 Codex CLI 配置

```bash
npm i -g @openai/codex
codex
codex mcp add openaiDeveloperDocs --url https://developers.openai.com/mcp
codex mcp list
```

建议在仓库根目录添加 `AGENTS.md`：

```md
# Project Rules

- Always use the OpenAI developer documentation MCP server for OpenAI SDK/Codex/API questions.
- Never use competition-provided raw MD trajectories, crystal structures, or NMR ensembles as model input.
- All agent-to-agent stage outputs must be written under `runs/{run_id}/`.
- Before changing training or evaluation code, read `artifacts/planning/model_plan_latest.md`.
- For long-running jobs, generate Temporal Activities instead of shelling out directly from an Agent.
```

### 7.3 Codex 作为 Agent 工具

Agents SDK 的工具体系包含用于运行 workspace-scoped Codex 任务的 Codex tool。因为该接口仍处在实验阶段，生产部署建议同时保留 CLI Activity fallback。

```python
# 伪代码：以当前 Agents SDK codex_tool API 为准调整参数。
from agents import Agent
from agents.tool import codex_tool

coding_agent = Agent(
    name="CodexCodingAgent",
    instructions=(
        "你负责在仓库内实现 PlannerAgent 批准的 bounded coding task。"
        "只修改任务指定文件，运行相关测试，输出变更摘要和失败日志。"
    ),
    tools=[
        codex_tool(
            name="codex_model_patch",
            description="Run a bounded Codex coding task in the current repository."
        )
    ],
)
```

CLI Activity fallback：

```python
@activity.defn
async def run_codex_exec(task_file: str, workdir: str) -> dict:
    # 示例：codex exec "$(cat task_file)"
    # 生产中应固定 workdir、限制环境变量、记录 stdout/stderr、设置超时。
    ...
```

## 8. Temporal 部署与长流程管理

### 8.1 为什么使用 Temporal

Temporal 适合本任务的原因：

- 训练、推理、MD 可能运行数小时到数天，需要持久化状态。
- GROMACS/训练脚本可能失败，需要重试、恢复、读取 checkpoint。
- Agent 需要在等待期间继续做其他任务，不能阻塞一个进程上下文。
- 需要查询当前状态、tail log、人工取消或审批。
- Workflow 可记录完整事件历史，方便复现实验流程。

关键约束：

- Workflow 代码必须保持确定性；不要在 Workflow 内直接做网络请求、shell、数据库写入、随机数、系统时间读取。
- 外部 I/O、LLM 调用、Codex 调用、GROMACS 调用、DB 写入都应放在 Activity 中。
- Activity 要尽量幂等；重试后不能重复污染数据库或覆盖不该覆盖的结果。

### 8.2 本地开发部署

```bash
# Python 环境
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install openai-agents temporalio pydantic sqlalchemy aiosqlite networkx mdanalysis mdtraj biopython

# Codex CLI
npm i -g @openai/codex
codex mcp add openaiDeveloperDocs --url https://developers.openai.com/mcp

# Temporal dev server
temporal server start-dev

# Agent/Temporal workers
python -m apps.workers.agent_worker
python -m apps.workers.experiment_worker
python -m apps.workers.md_worker

# 启动一次完整科研流程
python -m apps.client start-research --task MutiAgentTask_description.md --run-id dev001
```

Windows 建议：

- Codex 可在 PowerShell 原生运行。
- GROMACS 若依赖 Linux/HPC 环境，可把 `md_worker` 部署在 WSL2、Linux GPU 节点或集群登录节点。
- `runs/` 使用共享目录或对象存储挂载，保证 agent worker 与 md worker 都能访问 artifact。

### 8.3 生产部署拓扑

```text
temporal-frontend / Temporal Cloud
  ├─ agent-task-queue       : LLM/Agents SDK workers
  ├─ coding-task-queue      : Codex workers with repo checkout
  ├─ train-task-queue       : GPU training workers
  ├─ md-task-queue          : GROMACS workers
  └─ analysis-task-queue    : CPU analysis workers

Shared services:
  ├─ PostgreSQL/SQLite volume for project metadata
  ├─ object storage or NFS for runs/{run_id}/artifacts
  ├─ secrets manager for OPENAI_API_KEY, DB credentials, cluster credentials
  └─ observability: Temporal UI + OpenTelemetry + structured logs
```

### 8.4 Workflow skeleton

```python
from datetime import timedelta
from dataclasses import dataclass
from temporalio import workflow
from temporalio.common import RetryPolicy


@dataclass
class ResearchInput:
    run_id: str
    task_path: str
    max_iterations: int = 5


@workflow.defn(name="ProteinEnsembleResearchWorkflow")
class ProteinEnsembleResearchWorkflow:
    @workflow.run
    async def run(self, inp: ResearchInput) -> str:
        await workflow.execute_activity(
            "bootstrap_run",
            inp,
            start_to_close_timeout=timedelta(minutes=5),
        )

        await workflow.execute_activity(
            "run_literature_sprint",
            inp.run_id,
            start_to_close_timeout=timedelta(hours=2),
            retry_policy=RetryPolicy(maximum_attempts=3),
            task_queue="agent-task-queue",
        )

        for iteration in range(inp.max_iterations):
            plan_path = await workflow.execute_activity(
                "run_planning_sprint",
                {"run_id": inp.run_id, "iteration": iteration},
                start_to_close_timeout=timedelta(minutes=45),
                task_queue="agent-task-queue",
            )

            patch_report = await workflow.execute_activity(
                "run_codex_coding_sprint",
                {"run_id": inp.run_id, "plan_path": plan_path},
                start_to_close_timeout=timedelta(hours=3),
                task_queue="coding-task-queue",
            )

            experiment_report = await workflow.execute_activity(
                "run_training_and_inference",
                {"run_id": inp.run_id, "patch_report": patch_report},
                schedule_to_close_timeout=timedelta(days=2),
                start_to_close_timeout=timedelta(days=2),
                heartbeat_timeout=timedelta(minutes=5),
                task_queue="train-task-queue",
            )

            md_report = await workflow.execute_activity(
                "run_md_validation",
                {"run_id": inp.run_id, "experiment_report": experiment_report},
                schedule_to_close_timeout=timedelta(days=3),
                start_to_close_timeout=timedelta(days=3),
                heartbeat_timeout=timedelta(minutes=5),
                task_queue="md-task-queue",
            )

            decision = await workflow.execute_activity(
                "run_iteration_review",
                {"run_id": inp.run_id, "md_report": md_report},
                start_to_close_timeout=timedelta(minutes=30),
                task_queue="agent-task-queue",
            )
            if decision["action"] in {"stop", "finalize"}:
                break

        return await workflow.execute_activity(
            "run_final_report_and_packaging",
            inp.run_id,
            start_to_close_timeout=timedelta(hours=2),
            task_queue="agent-task-queue",
        )
```

### 8.5 Signals 与 Queries

建议实现：

- `signal_update_requirements(feedback_path)`：人工追加需求或修正规则。
- `signal_approve_plan(plan_id)`：人工批准进入 Coding Sprint。
- `signal_cancel_experiment(experiment_id)`：取消训练或 MD。
- `query_status()`：返回当前阶段、最新 artifact、关键 metrics。
- `query_log_tail(job_id)`：返回 `status.json` 中缓存的最新 log tail。
- `query_decisions()`：返回当前迭代的 decision records。

## 9. GROMACS 外部程序 Agent 与长任务 tail log

### 9.1 MD 验证目标

GROMACS 在本系统中不一定用于长时间生产级 MD，而是作为生成构象的物理合理性评估器：

- 对每个候选构象做 energy minimization 和短程 NVT/NPT 或短 NVE/NVT 稳定性测试。
- 检查是否快速崩溃、能量异常、严重 clash、构象不稳定。
- 输出 proxy metrics：能量漂移、RMSD/Rg 曲线、二级结构保持、Ramachandran 合法率、局部柔性。
- 将失败模式反馈给 Planner/ModelArchitect：例如「过多局部 clash」「loop 区域不稳定」「多样性不足」。

### 9.2 GROMACS job bundle

```text
artifacts/md/{md_job_id}/
  inputs/
    conf_0001.pdb
    conf_0002.pdb
  scripts/
    prepare_system.py
    run_gromacs.sh
    analyze_md.py
  gromacs/
    em.mdp
    nvt.mdp
    md.mdp
    topol.top
    index.ndx
    topol.tpr
    state.cpt
    md.log
    md.xtc
    md.edr
  logs/
    prepare.log
    mdrun.stdout.log
    mdrun.stderr.log
  status.json
  analysis/
    md_metrics.json
    md_validation_report.md
```

### 9.3 推荐命令链

```bash
# 1. 结构准备，具体 force field/water model 由 GromacsScriptAgent 写入配置
gmx pdb2gmx -f inputs/conf_0001.pdb -o gromacs/processed.gro -p gromacs/topol.top -ff amber99sb-ildn -water tip3p
gmx editconf -f gromacs/processed.gro -o gromacs/box.gro -c -d 1.0 -bt dodecahedron
gmx solvate -cp gromacs/box.gro -cs spc216.gro -o gromacs/solv.gro -p gromacs/topol.top
gmx grompp -f gromacs/em.mdp -c gromacs/solv.gro -p gromacs/topol.top -o gromacs/em.tpr

# 2. 能量最小化/短模拟，使用 checkpoint 支持恢复
gmx mdrun -deffnm gromacs/em -cpt 5 -cpo gromacs/em_state.cpt -g gromacs/em.log
gmx grompp -f gromacs/md.mdp -c gromacs/em.gro -p gromacs/topol.top -o gromacs/md.tpr
gmx mdrun -deffnm gromacs/md -cpi gromacs/state.cpt -cpo gromacs/state.cpt -cpt 5 -g gromacs/md.log -maxh 12
```

说明：

- `-cpt` 设置 checkpoint 写入间隔，`-cpo` 指定 checkpoint 输出文件。
- `-cpi` 可从 checkpoint 继续运行；没有 checkpoint 时可从 `.tpr` 正常开始。
- `-g` 指定 log 文件，监控 Agent 定期 tail 该文件。
- `-maxh` 可让长模拟接近时间限制时写 checkpoint 后退出，便于下一次恢复。

### 9.4 Temporal Activity：运行并 tail log

```python
import asyncio
import json
import os
import signal
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from temporalio import activity


@dataclass
class GromacsRunInput:
    run_id: str
    md_job_id: str
    workdir: str
    deffnm: str = "gromacs/md"
    poll_seconds: int = 30
    maxh: float = 12.0


def read_tail(path: Path, max_bytes: int = 12000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes), os.SEEK_SET)
        return f.read().decode("utf-8", errors="replace")


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


@activity.defn(name="run_gromacs_with_log_monitor")
async def run_gromacs_with_log_monitor(inp: GromacsRunInput) -> dict:
    workdir = Path(inp.workdir)
    log_path = workdir / f"{inp.deffnm}.log"
    status_path = workdir / "status.json"
    cpt_path = workdir / f"{inp.deffnm}_state.cpt"

    cmd = [
        "gmx", "mdrun",
        "-deffnm", inp.deffnm,
        "-cpi", str(cpt_path),
        "-cpo", str(cpt_path),
        "-cpt", "5",
        "-g", str(log_path),
        "-maxh", str(inp.maxh),
    ]

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(workdir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        while True:
            try:
                await asyncio.wait_for(proc.wait(), timeout=inp.poll_seconds)
                break
            except asyncio.TimeoutError:
                tail = read_tail(log_path)
                payload = {
                    "run_id": inp.run_id,
                    "md_job_id": inp.md_job_id,
                    "status": "running",
                    "pid": proc.pid,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "log_tail": tail[-4000:],
                    "checkpoint_exists": cpt_path.exists(),
                }
                write_json_atomic(status_path, payload)
                activity.heartbeat(payload)

        stdout, stderr = await proc.communicate()
        final_payload = {
            "run_id": inp.run_id,
            "md_job_id": inp.md_job_id,
            "status": "succeeded" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "stdout_tail": stdout.decode("utf-8", errors="replace")[-4000:],
            "stderr_tail": stderr.decode("utf-8", errors="replace")[-4000:],
            "log_tail": read_tail(log_path)[-4000:],
            "checkpoint_exists": cpt_path.exists(),
        }
        write_json_atomic(status_path, final_payload)
        if proc.returncode != 0:
            raise RuntimeError(f"gmx mdrun failed: {proc.returncode}")
        return final_payload
    except asyncio.CancelledError:
        proc.send_signal(signal.SIGINT)
        await proc.wait()
        tail = read_tail(log_path)
        cancelled_payload = {
            "run_id": inp.run_id,
            "md_job_id": inp.md_job_id,
            "status": "cancelled",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "log_tail": tail[-4000:],
            "checkpoint_exists": cpt_path.exists(),
        }
        write_json_atomic(status_path, cancelled_payload)
        raise
```

### 9.5 等待与查询模式

推荐模式：

1. `run_gromacs_with_log_monitor` 是长 Activity，内部每 30 秒 tail `md.log` 并写 `status.json`。
2. Activity 每次循环发送 heartbeat，Temporal 可检测 worker 崩溃并重试。
3. Workflow 或前端通过 `query_log_tail(md_job_id)` 读取 `status.json`，不直接读 Activity 内存。
4. 如果 Activity 重试，使用 `-cpi state.cpt` 从 checkpoint 继续。
5. 取消时给 GROMACS 发送 `SIGINT`，让其正常写出最后 checkpoint。

## 10. Skills 与 MCP 设计

### 10.1 Skill 与 MCP 的边界

- **Skill**：告诉 Agent/Codex「如何做某类任务」。适合封装 SOP、提示模板、质量标准、脚本路径和参考资料。
- **MCP**：给 Agent/Codex「可以调用的外部能力和上下文」。适合数据库、文件系统、PubMed、PDB、GROMACS job、集群调度器等。

### 10.2 建议创建的 repo skills

```text
.agents/skills/
  literature-review/
    SKILL.md
    scripts/extract_paper_metadata.py
    references/summary_schema.md
  protein-ensemble-modeling/
    SKILL.md
    references/diffusion_flow_matching_notes.md
  temporal-workflow-author/
    SKILL.md
    scripts/new_activity.py
  gromacs-validation/
    SKILL.md
    scripts/generate_mdp.py
    scripts/parse_gmx_energy.py
    references/mdp_templates/
  kg-curation/
    SKILL.md
    scripts/upsert_graph.py
  submission-writer/
    SKILL.md
    assets/report_template.md
```

示例 `gromacs-validation/SKILL.md`：

```md
---
name: gromacs-validation
description: Use when creating, running, monitoring, or analyzing GROMACS validation jobs for generated protein conformations.
---

Follow this workflow:
1. Read `artifacts/planning/model_plan_latest.md` and the selected ensemble manifest.
2. Generate `.mdp` files from `references/mdp_templates/`.
3. Never run `gmx mdrun` directly in an Agent turn; create or update a Temporal Activity/job bundle.
4. Ensure commands use checkpoint flags and write `status.json`.
5. After completion, run `scripts/parse_gmx_energy.py` and write `analysis/md_validation_report.md`.
```

### 10.3 MCP server 清单

| MCP server | 供哪些 Agent 使用 | 能力 |
|---|---|---|
| `openaiDeveloperDocs` | Director、Codex、SDK 开发 Agent | 查询 OpenAI 官方文档 |
| `projectFilesystem` | 全部 Agent | 受控读写 `runs/{run_id}`、列 artifact、计算 hash |
| `projectSQLite` | PaperReader、Planner、Evaluator、ReportWriter | DB query/upsert、FTS 检索、事务写入 |
| `knowledgeGraph` | KGCurator、Planner、ReportWriter | 图谱 upsert、路径查询、证据链查询 |
| `literatureSearch` | LiteratureScout | PubMed/arXiv/Semantic Scholar 检索、PDF 下载 |
| `bioDatabase` | LiteratureScout、ModelArchitect | PDB/UniProt/AlphaFold DB 元数据查询 |
| `temporalControl` | Director、Experiment、MD Monitor | start/signal/query/cancel workflow |
| `gromacsSupervisor` | GromacsScript、GromacsMonitor | job bundle 校验、队列提交、状态读取 |
| `experimentTracker` | Experiment、Evaluator | 记录 config、metrics、artifacts、best run |

### 10.4 MCP 安全策略

- 文件 MCP 只允许访问项目工作区与 `runs/{run_id}`。
- SQLite MCP 只暴露白名单 SQL 模板或参数化操作。
- GROMACS MCP 不接受任意 shell，只接受 job spec。
- Temporal MCP 不允许无审批取消全部 workflow。
- 文献 MCP 记录检索来源，避免混入比赛禁用数据。

## 11. 自迭代优化闭环

### 11.1 反馈信号

| 来源 | 反馈内容 | 消费者 |
|---|---|---|
| 文献 KG | 哪些方法适合少数据/多构象/物理约束 | Planner、ModelArchitect |
| 训练日志 | loss 不收敛、过拟合、采样崩溃 | Experiment、CodexCoding |
| 推理结果 | 构象数量、多样性、结构合法性 | Evaluator、Planner |
| GROMACS | 能量异常、clash、短模拟不稳定 | MDAnalysis、ModelArchitect |
| proxy score | RMSD/RMSF/PCA/物理指标综合 | Director、Planner |
| Reviewer | 合规、复现、代码质量问题 | Director、CodexCoding |

### 11.2 决策记录模板

```md
# DR-0007: 引入 torsion diversity loss

## 背景
- 当前 ensemble pairwise RMSD 分布过窄。
- MD 短模拟显示 loop 区域稳定但构象覆盖不足。

## 证据
- claims: claim_123, claim_207
- experiments: exp_train_004, exp_infer_006, md_job_002
- KG paths: Method:torsion_diffusion -> Metric:pairwise_rmsd

## 决策
- 在 fine-tuning 阶段加入 torsion diversity loss，权重从 0.05 做 ablation。

## 预期影响
- 提高 coverage proxy，但可能降低 precision proxy。

## 下一步
- CodexCodingAgent 修改 loss module。
- ExperimentAgent 启动 3 组 ablation。
```

### 11.3 迭代停止条件

- proxy score 连续两轮提升小于阈值。
- GROMACS 物理合理性低于最低门槛且修复成本过高。
- 截止时间临近，进入 finalization。
- ReviewerAgent 发现数据合规风险，需要回滚到安全版本。

## 12. 评估指标与报告生成

### 12.1 无 GT 条件下的 proxy 评估

比赛真实 GT 不可用时，本地使用 proxy：

- **多样性**：ensemble pairwise CA-RMSD 分布、聚类数、构象熵。
- **稳定性**：短 MD 的 RMSD/Rg/能量趋势。
- **物理合理性**：clash score、Ramachandran 合法率、键长/键角异常。
- **柔性模式**：RMSF、PCA 空间体积、主要运动方向。
- **先验一致性**：与 AF/ESM/RF 结构先验的整体 fold 保持。
- **提交风险**：冗余构象过多会伤 precision，构象过少会伤 coverage。

### 12.2 ReportWriterAgent 内容结构

```text
final_report.md
  1. Abstract
  2. Task interpretation and constraints
  3. Literature-derived design rationale
  4. Model architecture and modifications
  5. Training and inference protocol
  6. Ensemble generation strategy
  7. Evaluation and MD validation
  8. Iteration history and ablations
  9. Limitations and future work
  10. Reproducibility checklist
  11. References
```

## 13. 推荐代码仓库结构

```text
src/
  agents/
    director.py
    literature.py
    planner.py
    model_architect.py
    evaluator.py
    reporter.py
  workflows/
    research_workflow.py
    experiment_workflow.py
    md_workflow.py
  activities/
    agent_activities.py
    codex_activities.py
    training_activities.py
    gromacs_activities.py
    analysis_activities.py
  tools/
    artifact_io.py
    db.py
    kg.py
    metrics.py
    gromacs.py
  mcp_servers/
    project_filesystem/
    project_sqlite/
    knowledge_graph/
    gromacs_supervisor/
  schemas/
    messages.py
    summaries.py
    experiments.py
  cli/
    start_research.py
    query_status.py
    package_submission.py
.agents/
  skills/
AGENTS.md
MutiAgentTask_description.md
runs/
```

## 14. 最小可行版本路线图

### Milestone 1：可追溯文献与计划闭环

- 建 SQLite schema、artifact bus、message envelope。
- 实现 LiteratureScoutAgent、PaperReaderAgent、KGCuratorAgent。
- 实现 PlannerAgent 读取 DB/KG 生成 `model_plan_v1.md`。
- Temporal 只编排 Literature → Planning。

### Milestone 2：Codex 编码与训练闭环

- 增加 CodexCodingAgent 和 coding task 文件格式。
- 实现训练/推理 Activity，支持日志解析和失败诊断。
- 生成第一版 ensemble 和 proxy evaluation。

### Milestone 3：GROMACS 验证闭环

- 增加 GromacsScriptAgent、GromacsMonitorAgent、MDAnalysisAgent。
- 实现 checkpoint 恢复、tail log、status query。
- 将 MD 结果写回 KG 与决策记录。

### Milestone 4：自动迭代与提交包

- DirectorAgent 根据 proxy score 自动决定继续/停止/回滚。
- ReportWriterAgent 自动生成技术报告。
- ReviewerAgent 做合规与复现检查。
- 一键打包提交 artifacts。

## 15. 风险与缓解

| 风险 | 缓解 |
|---|---|
| Agent 幻觉文献结论 | 强制 paper summary 绑定 DOI/URL/evidence span/claim_id |
| 只靠对话导致状态丢失 | 所有跨阶段结果写 DB + artifact + manifest |
| Workflow 内执行非确定性 I/O | 所有外部调用放入 Activity |
| GROMACS 长任务中断 | 使用 `-cpt/-cpo/-cpi` checkpoint 和 Temporal heartbeat |
| Codex 修改范围过大 | coding issue 指定文件范围，ReviewerAgent 检查 diff |
| 数据污染 | RequirementAgent 和 ReviewerAgent 维护禁用数据清单 |
| 物理评估耗时过长 | 先做短 MD 与 cheap metrics，只对 best candidates 做更长模拟 |
| KG 关系噪声 | KGCuratorAgent 要求 provenance、confidence、人工可审阅快照 |

## 16. 官方资料参考

- OpenAI Agents SDK 概览：<https://openai.github.io/openai-agents-python/>
- OpenAI Agents SDK Agent 定义与多 Agent 模式：<https://openai.github.io/openai-agents-python/agents/>
- OpenAI Agents SDK Tools、agents-as-tools、Codex tool：<https://openai.github.io/openai-agents-python/tools/>
- OpenAI Agents SDK MCP 集成：<https://openai.github.io/openai-agents-python/mcp/>
- OpenAI Codex CLI：<https://developers.openai.com/codex/cli>
- OpenAI Codex Skills：<https://developers.openai.com/codex/skills>
- OpenAI Docs MCP：<https://developers.openai.com/learn/docs-mcp>
- Temporal Python SDK developer guide：<https://docs.temporal.io/develop/python>
- Temporal Python Workflow basics：<https://docs.temporal.io/develop/python/workflows/basics>
- Temporal Python Activity basics：<https://docs.temporal.io/develop/python/activities/basics>
- Temporal Python Activity timeouts and heartbeats：<https://docs.temporal.io/develop/python/activities/timeouts>
- Temporal Python error handling and idempotent Activities：<https://docs.temporal.io/develop/python/best-practices/error-handling>
- GROMACS `gmx mdrun` command：<https://manual.gromacs.org/documentation/current/onlinehelp/gmx-mdrun.html>
- GROMACS useful `mdrun` features：<https://manual.gromacs.org/documentation/current/user-guide/mdrun-features.html>

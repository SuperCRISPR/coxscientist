# CoXscientist · 蛋白质构象系综生成智能体

2026 AI4S 智能体 CNS 挑战赛 · 任务 3

同一条蛋白质序列可以对应多种构象。生成的结构彼此相似时，增加样本数量可能只会得到更多重复结果。扩大采样范围又可能降低结构质量。**如何让每轮评估影响下一轮采样？** 本项目将文献检索、方案选择、构象生成、评估和迭代决策串联起来，为每次选择保留可回查的记录。

[离线演示](#离线演示) · [团队设计文档](docs/architecture.md) · [工作流入口](src/cli/start_run.py) · [自动化测试](tests)

## 反馈如何改变采样

```mermaid
flowchart LR
    A[任务与约束] --> B[检索文献与选择方法]
    B --> C[生成候选构象]
    C --> D[检查有效性与多样性]
    D --> E[记录指标与迭代决策]
    E -->|调整采样| C
    E -->|汇总各轮结果| F[审阅与报告]
```

如果两组结果包含同样数量的构象，一组可能高度重复，另一组则可能包含无效文件。评估模块分别记录文件有效性、构象间差异、冗余度和空间冲突。迭代模块据此决定调整方向，并保留表现最好的一轮。每轮配置、指标和决策报告都可以单独检查。

| 阅读入口 | 可以核对的问题 |
| --- | --- |
| [任务编排](src/cli/start_run.py) | 哪些阶段只运行一次，哪些阶段逐轮重复？ |
| [构象评估](src/evaluation/metrics.py) | 单个文件的检查结果和整组构象的差异如何汇总？ |
| [迭代决策](src/agents/iteration_agent.py) | 出现无效文件或重复构象时，下一轮参数如何变化？ |
| [两轮迭代测试](tests/test_real_research_v1.py) | 如何用模拟检索结果核对两轮评估、决策记录和最终清单？ |

## 离线演示

在仓库根目录运行以下命令。已在 Windows 和 Python 3.12 上验证。演示仅使用 Python 标准库，无需模型权重、GPU、网络或 API 密钥。

```bash
python -m src.cli.start_run --task-dir Competition_topic/demo --competition-md Competition_topic/competition.md --run-id demo --pipeline structure --generator-backend baseline --llm-mode off
python -m src.cli.status --run-id demo
```

运行结束后，检查 `runs/demo/status.json` 中的 `status` 是否为 `succeeded`。随附的 3 个合成测试样例共生成 9 份演示用构象文件。可在 `runs/demo/artifacts/` 中查看：

- `structures/structure_manifest.json` 记录文件和生成方式。
- `evaluation/metrics.json` 记录各文件的检查结果和汇总指标。
- `reports/system_report.md` 汇总工作流输出。

上述 `structure` 演示用于检查单轮流程。若要离线核对多轮迭代，可运行下方测试。测试使用模拟的外部服务响应，避免依赖实时检索结果。

```bash
python -m pip install pytest
python -m pytest -q
```

## 公开版范围

- 本仓库发布团队的 Python 工作流源码、测试与设计文档。命令行负责本地编排，设计文档中的 Temporal 等扩展方案未全部实现。
- 演示使用确定性的简化坐标生成器和合成输入。评估指标只用于流程检查和候选比较，不能据此推断真实构象分布、物理稳定性或官方比赛成绩。
- 竞赛项目还探索了分子动力学反馈与扩散模型后训练。此版本未包含完整的训练程序、模型权重、原始赛题数据或比赛运行记录。
- 如启用外部检索或模型服务，请使用可公开的输入。运行目录可能包含输入和模型交互记录，请勿将其提交到仓库。

## 项目署名

本项目由 [cloudme-mi](https://github.com/cloudme-mi) 和 [SuperCRISPR](https://github.com/SuperCRISPR) 共同完成。经参与者同意，由 SuperCRISPR 整理发布。公开版沿用团队源码及测试，使用新编写的演示材料替代赛事原始输入。

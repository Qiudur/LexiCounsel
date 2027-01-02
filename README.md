# LexiCounsel

**English-first bilingual documentation | 英文优先的中英双语文档**

LexiCounsel is a reproducible toolkit for building a Chinese legal-assistance system with intent routing,
query rewriting, hybrid retrieval, Qwen-based generation, LoRA SFT, and DPO alignment.

LexiCounsel 是一个可复现的中文法律咨询工具包，覆盖意图路由、Query 改写、混合检索、基于 Qwen 的回答生成、
LoRA SFT 以及 DPO 对齐。

> **Disclaimer:** This is a research prototype. It does not provide legal advice and must not be the sole
> basis for legal decisions.
>
> **免责声明：** 本项目仅为研究原型，不构成法律意见，不应作为法律决策的唯一依据。

## Highlights / 项目特性

- Three-way routing for legal, general, and unsafe requests. / 法律、普通对话与不安全请求三类路由。
- Legal query rewriting that preserves important facts. / 保留关键事实的法律 Query 规范化改写。
- BM25 + dense retrieval, RRF fusion, and reranking. / BM25、稠密检索、RRF 融合与重排。
- Qwen3 baseline, LoRA SFT, and DPO pipelines. / Qwen3 基线、LoRA SFT 与 DPO 流程。
- Public fixtures, benchmark summaries, CI, tests, and an offline CLI. / 公开样例、指标摘要、CI、测试与离线 CLI。

## Results / 实验结果

| Stage / 阶段 | Configuration / 配置 | Reported result / 报告结果 |
|---|---|---:|
| Intent routing / 意图路由 | Qwen3-4B | 96.5% accuracy / 准确率 |
| Intent routing / 意图路由 | Qwen3-8B | 97.0% accuracy / 准确率 |
| Baseline QA / 基线问答 | Qwen3-4B, 500 samples / 500 条 | 78.0% consistency / 一致率 |
| Baseline QA / 基线问答 | Qwen3-8B, 500 samples / 500 条 | 85.6% consistency / 一致率 |
| Retrieval / 检索 | BM25 + BGE-large + RRF | 0.667 recall / 0.552 precision |
| Retrieval / 检索 | RRF + BGE-large reranker | 0.604 recall / 0.759 precision |

The RAG generation summaries use only 50 samples and are preliminary. SFT and DPO figures are not presented
as fully reproducible benchmarks until checkpoints and complete predictions are available.

RAG 生成指标仅基于 50 条样本，属于初步结果。在模型检查点和完整预测结果可用前，SFT 和 DPO 数据不作为
完全可复现的基准。

## Architecture / 系统架构

```text
User query / 用户问题
  -> safety and intent routing / 安全与意图路由
  -> legal query rewriting / 法律 Query 改写
  -> BM25 + dense retrieval / BM25 + 稠密检索
  -> RRF fusion + reranking / RRF 融合 + 重排
  -> grounded legal response / 有证据支撑的法律回答
  -> SFT domain adaptation / SFT 领域适配
  -> DPO preference and safety alignment / DPO 偏好与安全对齐
```

See [Architecture / 架构文档](docs/ARCHITECTURE.md) for module boundaries.  
模块边界请参阅 [Architecture / 架构文档](docs/ARCHITECTURE.md)。

## Quick Start / 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

lexicounsel doctor
lexicounsel demo "公司拖欠工资怎么办？"
python -m unittest discover -s tests -v
```

The offline demo verifies routing, rewriting, fusion, serialization, and paths without downloading a model.  
离线 Demo 无需下载模型，用于验证路由、改写、融合、序列化与路径。

## Full RAG Environment / 完整 RAG 环境

```bash
cp .env.example .env
docker compose up -d
python -m pip install -e '.[inference,rag,evaluation]'
```

Model downloads and judge calls may require Hugging Face, OpenAI, or DashScope credentials. Never commit
credentials.  
模型下载和裁判调用可能需要 Hugging Face、OpenAI 或 DashScope 凭据，请勿将凭据提交到仓库。

## Repository Layout / 仓库结构

```text
configs/               default configuration / 默认配置
data/samples/          public fixtures / 公开样例
docs/                  architecture and data policy / 架构与数据规范
prompts/               versioned experiment prompts / 分版本实验 Prompt
results/benchmarks/    metric summaries / 指标摘要
scripts/               data utilities / 数据工具
src/lexicounsel/       stable package and CLI / 稳定核心包与 CLI
src/experiments/       research scripts (exp1-3, p0-p2) / 实验脚本
tests/                 offline tests / 离线测试
```

## Experiment Map / 实验映射

- `exp1`: intent classification and query rewriting. / 意图分类与 Query 改写。
- `exp2`: baseline QA, corpus preparation, hybrid RAG, reranking, and evaluation. / 基线问答、语料处理、混合 RAG、重排与评测。
- `exp3`: SFT dataset construction, LoRA inference, and DPO experiments. / SFT 数据构建、LoRA 推理与 DPO 实验。

- `p0`: follow-up experiments on Qwen3: unified-judge generation comparison on the 495 deduplicated questions, DPO rebuilt on
  top of SFT, and a base / SFT / DPO × RAG evaluation matrix with an end-to-end run. Code is ready; results are
  pending. See [P0 run guide](docs/P0_RUN.md). / 基于 Qwen3 的补实验：统一裁判后在去重后的 495 题上重跑生成对比、从 SFT
  起步重做 DPO、基座 / SFT / DPO × RAG 评测矩阵与端到端链路。代码已就绪，结果待补，见 [P0 运行说明](docs/P0_RUN.md)。
- `p1`: optional follow-ups after P0: weighted fusion, HyDE, bge-reranker-v2-m3, joint intent + rewrite, and
  epoch × rank grids for SFT and DPO. See [P1 run guide](docs/P1_RUN.md). / P0 之后的可选实验：加权融合、HyDE、v2-m3 重排、
  意图与改写合并、SFT 与 DPO 的 epoch × rank 网格，见 [P1 运行说明](docs/P1_RUN.md)。
- `p2`: extensions: multi-turn memory for retrieval, web search for out-of-domain questions, RAG-format SFT.
  See [P2 run guide](docs/P2_RUN.md). / 扩展实验：多轮记忆、域外问题的网络检索、RAG 格式 SFT，见
  [P2 运行说明](docs/P2_RUN.md)。

Research prompts remain primarily Chinese because the target domain is Chinese legal consultation; their
purpose and usage are documented bilingually.  
实验 Prompt 主体保留中文，因为目标场景是中文法律咨询；其用途和使用方式采用中英双语说明。

## Known Limitations / 已知局限

- Not a deployed legal service or a substitute for a lawyer. / 不是线上法律服务，也不能替代律师。
- Production use needs dated sources, jurisdiction filters, citations, and updates. / 生产环境需要法规日期、司法辖区过滤、引用和更新任务。
- LLM-as-a-judge metrics require expert review. / LLM 裁判指标应与专家审核结合。
- The original Agent source was incomplete; this repository provides a tested pipeline foundation. / 原 Agent 源码不完整，本仓库提供可测试的 Pipeline 基础。
- Full training is hardware intensive and excluded from CI. / 完整训练对硬件要求较高，不纳入 CI。

## License / 许可证

Code uses Apache License 2.0. Datasets and third-party models retain their own licenses.  
代码使用 Apache License 2.0；数据集和第三方模型仍适用各自的许可条款。


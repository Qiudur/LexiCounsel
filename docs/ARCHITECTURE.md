# Architecture / 系统架构

## English

LexiCounsel separates reusable runtime code from research experiments.

1. **Routing** classifies legal, general, and unsafe requests.
2. **Query rewriting** preserves facts while normalizing legal terminology.
3. **Hybrid retrieval** combines BM25 and dense retrieval with RRF.
4. **Reranking** selects the strongest legal evidence before generation.
5. **Generation** produces a grounded response with a clear disclaimer.
6. **SFT and DPO experiments** adapt answer style, usefulness, and safety.

`src/lexicounsel` is the stable package. `src/experiments` contains migrated research scripts and may require
optional inference, RAG, or evaluation dependencies.

## 中文

LexiCounsel 将可复用的运行时代码与研究实验代码分开管理。

1. **路由**：识别法律咨询、普通对话和不安全请求。
2. **Query 改写**：保留事实信息，同时规范化法律术语。
3. **混合检索**：使用 RRF 融合 BM25 和稠密检索。
4. **重排**：在生成回答前选出最有效的法律证据。
5. **回答生成**：生成有证据支撑且包含明确免责声明的回答。
6. **SFT 和 DPO 实验**：优化回答风格、实用性和安全性。

`src/lexicounsel` 是稳定核心包；`src/experiments` 保存迁移后的研究脚本，可能需要额外的推理、RAG 或评测依赖。


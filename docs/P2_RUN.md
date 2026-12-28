# P2 Follow-up Experiments / P2 补实验

**English summary.** Three extensions that run after P0 on the same machine and output folder: multi-turn memory
for retrieval (200 real questions split into a background turn and an elliptical follow-up; recall with no memory,
concatenated user turns, a condensed standalone question, and the original question as the upper bound), web
search for questions outside the local law corpus (a hand-checked set of about 100 recent / local / yearly-amount
questions, a Qwen3-1.7B trigger, Tavily results as context), and RAG-format SFT (5,000 SFT rows carry their
retrieved articles; total size unchanged). Code: `src/experiments/p2/`; prompts: `prompts/p2/`; config:
`configs/p2/`; driver: `scripts/run_p2.sh`.

---

P2 内容：
1. **多轮记忆**：把 200 道真实题拆成两轮对话（第一轮讲情况，第二轮简短追问），比较四种检索方式的召回：只用追问、拼接用户的两轮发言、把追问改写成独立问题、原问题（上限）
2. **网络检索**：本地法条库答不了的问题（近期新规、地方政策、每年更新的数额标准），用 Tavily 搜索结果作为上下文，与不联网比较；同时看 1.7B 判断「要不要联网」的触发率
3. **RAG 格式 SFT**：把 SFT 训练集里 5000 条 lawzhidao 样本改成「问题 + 检索到的 5 条法条」的格式，总量不变，与 P0 的 SFT 比较

## 1. 前提

在跑完 P0 的同一台机器、同一个输出目录上运行，用到：
- `select`：改写模型（多轮实验用它把追问改写成独立问题）
- `retrieval`：`ret_rewrite.jsonl`（RAG 格式 SFT 的测试用它）
- `sft`：P0 的 SFT 数据（`results/generated/p0/sft/`）和 LoRA（`saves/qwen3-8b/lora/sft`）
- `dpo`：最终模型（网络检索实验用它回答）

网络检索还需要一个 Tavily 的 API key，请你自己在终端里 export：
```bash
export TAVILY_API_KEY=...
```

## 2. 按顺序运行

| 阶段 | 命令 | 做什么 | 时长（估） |
|---|---|---|---|
| 多轮记忆 | `bash scripts/run_p2.sh multiturn` | 32B 拆对话；改写追问；四种方式各检索一遍并评召回 | 约 40 分钟 |
| 生成候选题 | `bash scripts/run_p2.sh web_draft` | 32B 按四类各写约 48 道候选题，存成 `results/generated/p0/p2/ood_sheet.csv` | 约 10 分钟 |
| **人工整理** | 在 Excel 里打开上面的 CSV | 留下约 100 道，「保留」列填 1；按官方来源写参考答案，填上链接 | 约半天 |
| 网络检索 | `bash scripts/run_p2.sh web` | 导入题目；判断要不要联网；Tavily 搜索；不联网和联网各生成一次；裁判打分 | 约 30 分钟 |
| RAG 格式 SFT | `bash scripts/run_p2.sh rag_sft` | 选 5000 条、检索、改格式；训练（约 6 小时）；与 P0 的 SFT 各生成两组并打分 | 约 7 小时 |
| 显著性 | `bash scripts/run_p2.sh stats` | 和 P0、P1 的结果一起做显著性检验 | 1 分钟 |

**费用**：GPU 约 8.5 小时。GPT-4o-mini 约 1.1 万次调用（多轮检索评测约 8,800 次：三种新查询各带来一批新的 chunk 判断；打分约 2,200 次），约 1.5 美元。Tavily 约 100 次搜索，在免费额度内。

## 3. 口径说明

- **多轮记忆**：
  - 只拆真实题（合成题本来就贴着法条，不像真实对话）；拆分失败或追问不比原问题短的丢掉，统计在 `p2/multiturn_stats.json`。
  - 「拼接历史」只拼用户的两轮发言，没有助手的回复（对话只有两轮）。
  - 「改写为独立问题」用 P0 选出的改写模型，只做补全指代，不再走关键词改写；四种方式都直接用同一条查询做 BM25 和向量检索。
  - 参考答案仍是测试集的，所以召回可以直接和 P0 的「原问题，真实题」对比。
- **网络检索**：
  - 参考答案必须人工按官方来源写，不能让模型生成：这些题考的正是模型不知道的信息。
  - 「联网」组对所有域外题都搜索，衡量的是「搜到了能不能答对」；触发率单独报告（在 495 道主测试题上触发越少越好，在域外题上越多越好）。
  - 搜索结果按 RAG 的 prompt 放进上下文，每条截到 500 字并带上来源链接。
- **RAG 格式 SFT**：
  - 训练用的法条按原问题检索（不改写），测试时仍走改写链路。
  - 截断长度从 768 调到 3072，否则 5 条法条会被截掉。这也让普通样本里少数超过 768 的长样本不再被截断，结果对比时要注明。
  - 对照组用 P0 的 SFT LoRA，两边都用「基座 + LoRA」生成，避免合并权重带来的差异。

## 4. 已验证的部分

- **多轮记忆**：用假模型跑通拆分、改写、生成四个查询文件；拆分失败和「追问不比原问题短」的样本按预期丢弃并计数。
- **网络检索**：候选题表 → 人工填写 → 导入的流程跑通（「保留」不是 1 或没有参考答案的行不导入）；触发判断、生成两组回答、裁判打分跑通；搜索用本地桩服务代替 Tavily 测过请求格式、鉴权头、缓存和延迟统计。按类别的一致性写在 `by_category` 里。
- **RAG 格式 SFT**：用 300 条真实 lawzhidao 样本测过：只有选中的样本换成带 5 条法条的格式，其余不动，`dataset_info.json` 正确登记；带法条的 prompt 中位数约 2,600 字，在 3072 token 的截断长度以内。
- **没有在本地跑过的**：vLLM、LLaMA-Factory 和 Tavily 的真实调用。

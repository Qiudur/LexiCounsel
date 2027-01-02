# P1 Follow-up Experiments / P1 补实验

**English summary.** Optional experiments that run after P0 on the same machine and output folder:
score-weighted BM25 / dense fusion (alpha = BM25 weight), HyDE as a third retrieval route, the bge-reranker-v2-m3
reranker, one Qwen3-1.7B call for intent + rewrite versus two calls (accuracy, JSON failures, latency and
downstream recall), and epoch × LoRA-rank grids for SFT and DPO, both selected by validation loss only. Code:
`src/experiments/p1/`; prompts: `prompts/p1/`; LLaMA-Factory configs: `configs/p1/sft_grid/`, `configs/p1/dpo_grid/`;
driver: `scripts/run_p1.sh`.

---

P1 内容：
1. 检索融合：把 RRF 换成按分数加权（BM25 与向量分数在每题内做 min-max 归一化，α 为 BM25 权重，取 0.3 / 0.5 / 0.7），在 Top-10 上和 RRF Top-10 比
2. HyDE：让改写模型先写一段「假想法条」，作为第三路向量检索加入 RRF
3. 重排器：bge-reranker-v2-m3，与 P0 的 base / large 对比
4. 意图 + 改写：Qwen3-1.7B 一次输出意图和改写，与「意图、改写分两次调用」对比准确率、解析失败、延迟和下游召回
5. SFT 网格：epoch {0.5, 1, 2} × rank {8, 16}，只按验证 loss 选型，测试集一致性只做报告
6. DPO 网格：同样的 epoch × rank，都从 P0 合并后的 SFT 模型起步，用同一份偏好数据；只按验证 loss 选型，胜率、一致性、安全率只做报告

检索相关的三项都在原问题上做，和 P0 的「原问题 RRF Top-20」「原问题 large 重排 Top-10」直接对比。

## 1. 前提

在跑完 P0 的同一台机器、同一个输出目录（`results/generated/p0/`）上运行，用到 P0 的这些产物：
- `setup`：清理后的测试集和 `rewrite/q_orig.jsonl`
- `retrieval`：`ret_orig.jsonl`，需要带 BM25 / 向量分数（当前代码已经会写）
- `select`：`rewrite/chosen.json`，HyDE 用选中的改写模型生成
- `sft`：`saves/qwen3-8b/lora/sft`，就是 SFT 网格里 (1 epoch, rank 8) 那一格
- DPO 网格还要用到：合并后的 `models/qwen3-8b-sft-merged`、`dpo_data` 生成的偏好数据、`saves/qwen3-8b/lora/dpo`（网格里 (1 epoch, rank 8) 那一格），以及 `gen_sft`、`gen_dpo` 的回答
- `ragas`、`judge`：P0 的基线数值，汇总表会拿来对照

检索评测的 (问题, chunk) 判断和 P0 共用缓存，所以 P1 的新增调用很少。

## 2. 按顺序运行

| 阶段 | 命令 | 做什么 | 时长（估） |
|---|---|---|---|
| 检索 | `bash scripts/run_p1.sh retrieval` | 加权融合（不用 GPU）；v2-m3 重排；生成 HyDE 文本后三路检索 | 约 20 分钟 |
| 意图 | `bash scripts/run_p1.sh intent` | 1.7B 联合 prompt 跑 intent_2k 和测试集；两种方案各测 100 条延迟；联合改写再检索一遍 | 约 15 分钟 |
| 检索评测 | `bash scripts/run_p1.sh ragas` | RRF Top-10 基线、加权融合 ×3、HyDE、v2-m3、联合改写，各算召回和精度 | 约 10 分钟 |
| SFT 网格 | `bash scripts/run_p1.sh sft_grid` | 训练另外 5 格（1 epoch rank 8 复用 P0） | 约 30 小时 |
| 网格评测 | `bash scripts/run_p1.sh grid_eval` | 按验证 loss 选型；6 格各在测试集上生成（无 RAG）并评一致性 | 约 40 分钟 |
| DPO 网格 | `bash scripts/run_p1.sh dpo_grid` | 训练另外 5 格（1 epoch rank 8 复用 P0） | 约 5.5 小时 |
| DPO 网格评测 | `bash scripts/run_p1.sh dpo_grid_eval` | 按验证 loss 选型；新训练的 5 格各生成测试集和安全集回答（无 RAG），评一致性、对 SFT 的胜率、安全率 | 约 1 小时 |
| 汇总 | `bash scripts/run_p1.sh report` | 把 P1 结果整理成表格，写到 `metrics/p1_report.md` | 几秒 |

SFT 网格最费时（2 epoch 的两格各约 10 小时）。只想跑一部分时用 `GRID` 指定，比如：
```bash
GRID="e0.5_r8 e1_r16" bash scripts/run_p1.sh sft_grid
```
`GRID` 对 `dpo_grid` 同样有效。`grid_eval` 和 `dpo_grid_eval` 只评已经训练好的格子，没训练的会跳过。

**费用**：GPU 约 37 小时（SFT 网格约 30 小时，DPO 网格约 5.5 小时）。GPT-4o-mini 约 2 万次调用（检索评测约 9 千次，SFT 网格约 3 千次，DPO 网格约 8 千次），2–3 美元。

## 3. 输出

都在 `results/generated/p0/` 下，文件名带 `p1_` 前缀：
- `retrieval/p1_ret_orig_wsum.jsonl`（字段 `wsum_0.3` / `wsum_0.5` / `wsum_0.7`）、`p1_ret_orig_m3.jsonl`、`p1_ret_orig_hyde.jsonl`、`p1_ret_joint_qwen3-1.7b.jsonl`
- `rewrite/p1_q_hyde.jsonl`、`p1_q_joint_qwen3-1.7b.jsonl`
- `metrics/ragas__p1_*`、`p1_intent_joint__qwen3-1.7b.json`、`p1_sft_grid.json`、`pointwise__p1_sftgrid_*`、`p1_dpo_grid.json`、`pointwise__p1_dpogrid_*`、`pairwise__p1_dpogrid_*`、`safety__safety_p1_dpogrid_*`、`p1_report.md`
- 网格的 LoRA 在 `saves/qwen3-8b/lora/sft_grid/<格子>/` 和 `dpo_grid/<格子>/`，训练日志一起带回

## 4. 口径说明

- **加权融合**：只在 BM25 Top-10 和向量 Top-10 的并集里重新排序，取前 10，和 RRF 的前 10 比。某一路没召回的 chunk，这一路记 0 分。
  - 为什么不比 Top-20：两路各 10 条，并集最多 20 条，任何融合方式取前 20 都是同一批 chunk，召回必然相同，只有精度（排序）会变。P0 里「并集」和「RRF Top-20」的召回相同也是这个原因。
- **HyDE**：假想法条只用来做向量检索；BM25 和重排仍用原问题。HyDE 文本为空时退回原问题。
- **意图方案对比**：两种方案用同一个模型（1.7B），只比较 prompt 设计。延迟是在同一个 vLLM 实例上串行发请求测的；双模型方案的延迟 = 意图调用 + 改写调用。
- **SFT 选型**：只看最终验证 loss；和最低值相差不到 0.005 的算并列，并列时取 rank 小、epoch 少的。测试集一致性只报告，不参与选型。
- 网格各格都用「基座 + LoRA」生成，所以 (1 epoch, rank 8) 那一格的数会和 P0 里用合并权重生成的 `sft8b_norag` 略有出入。
- **DPO 选型**：只看最终验证 loss；和最低值相差不到 0.01 的算并列，并列时取 rank 小、epoch 少的。
  - 容差比 SFT 宽，是因为 DPO 验证集只有约 200 对，loss 本身的波动更大。
  - 各格的 beta、损失类型、偏好数据和验证集切分都相同，loss 才可以直接比。
  - 偏好准确率和 reward margin 只用来辅助判断：训练越久 margin 通常越大，但回答不一定更好。
- **DPO 网格不随 SFT 网格变化**：各格都接在 P0 的 SFT（1 epoch、rank 8）后面。如果 SFT 网格选中了别的格子，要换起点重跑 DPO，P0 的 DPO 结果也要一起重跑。

## 5. 已验证的部分

- **HyDE 第三路**：在真实 chunk 和 BGE-large 向量上跑过 40 题。三路都进了 RRF，40 题的 Top-20 都含有只由 HyDE 召回的 chunk。
- **加权融合**：在同一份真实检索结果上检查过。α=1 时前 9 条与 BM25 顺序一致（40/40）；手算 α=0.5 的一题与脚本结果相同。α=0 时有 1 题第 9 名不同：min-max 把向量第 9、10 名（同分）都归一化成 0，和「这一路没召回」同分。α 取 0.3–0.7 不受影响。
- **检索评测**：加权融合在 Top-10 上的结果确实和 RRF Top-10 不同（40 题里 31 题的 Top-10 集合不同），chunk 判断复用了 P0 的缓存。
- **意图联合方案、SFT 网格选型、汇总表**：用假模型、伪造的训练日志跑通。验证 loss 优先读 `eval_results.json`，没有时读 `trainer_state.json` 里最后一次评估；没训练的格子标为缺失；并列规则按预期选了 rank 小的。
- **DPO 网格**：把训练命令、vLLM 和裁判换成假的，用 `run_p1.sh` 从训练到汇总表完整跑过。只训练部分格子、断点续跑、缺 `eval_results.json`（改读 `trainer_state.json`）三种情况都正常；净胜率抽两格独立重算后一致。
  - 对照 LLaMA-Factory 0.9.3 的源码确认过：DPO 训练后的 `eval_results.json` 含 `eval_loss`、`eval_rewards/accuracies` 和 `eval_rewards/margins`；种子相同时各格的验证集切分相同。
- **没有在本地跑过的**：vLLM 和 LLaMA-Factory 的真实调用、bge-reranker-v2-m3 的加载。

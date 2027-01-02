# P0 Follow-up Experiments / P0 补实验

**English summary.** Cleans the test set (495 unique questions, flagged by source and by earlier use as SFT seeds),
regenerates the self-instruct SFT data from clean seeds, re-evaluates retrieval (Ragas context recall / precision)
on all 495 questions with a fixed judge, picks the rewrite model by downstream recall, re-runs the generation
comparison with one unified judge prompt, rebuilds the DPO data and trains DPO on top of the SFT model, and
evaluates base / SFT / SFT+DPO with and without RAG plus an end-to-end pipeline. All models are Qwen3
(1.7B intent, rewrite model chosen from 0.6B-8B, 4B / 8B generation, 32B teacher). Code: `src/experiments/p0/`; prompts: `prompts/p0/`; LLaMA-Factory configs: `configs/p0/`;
driver: `scripts/run_p0.sh`. Outputs go to the git-ignored `results/generated/p0/`.

---

P0 内容：
1. 用统一的裁判 prompt，在清理后的 495 题上重跑生成对比
2. 按新设计重建 DPO 数据，从 SFT 模型起步重做 DPO
3. 跑评测矩阵和端到端链路
4. 检索评测（Ragas 的 context recall / precision）在 495 题上、用固定裁判重算，取代原来 10–200 题不等的结果
5. 测试集清理：去重；原来的自生成 SFT 数据用了 146 道测试题当种子，换成干净种子重新生成
6. 改写模型按下游检索召回来选；意图识别补测延迟

全部基于 Qwen3：意图识别用 1.7B，改写模型按检索召回从 0.6B–8B 里选，生成用 4B / 8B，教师模型用 32B。

## 1. 租机器

- **GPU**：1 张 80GB 卡（A100 / A800 / H800）。
  - 8B 的 SFT 用 24GB 卡也能跑，但用 vLLM 加载 Qwen3-32B 生成教师候选需要约 64GB 显存。
  - 如果只租得到 24GB 卡，教师候选改走 DashScope API：`--provider dashscope --model qwen3-32b`。
- **系统盘**：至少 150GB。要放 8B、4B、1.7B、32B 四个模型，再加上 SFT 合并后的权重。
- **GPU 总时长约 10–11 小时**，其中 SFT 约 5 小时，32B 教师模型约 1.5 小时。
  - 打分这一步只调 API，这段时间可以先关机，只保留硬盘。

## 2. 上传并安装

代码从 GitHub 克隆；数据不在仓库里（见 `docs/DATA.md`），在本地打包后上传：
```bash
bash scripts/p0_pack_data.sh
```
```bash
scp results/generated/p0_data.tar.gz <服务器>:~/
```
到服务器上克隆仓库、解压数据、装依赖：
```bash
git clone https://github.com/Qiudur/LexiCounsel.git && cd LexiCounsel && tar -xzf ~/p0_data.tar.gz && bash scripts/run_p0.sh setup
```
国内服务器访问 Hugging Face，先设镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

**安全数据**：从 ModelScope 下载 CValues-Comparison 的训练集，放到 `data/external/cvalues_comparison_train.jsonl`。下载后先用 `head -1` 看一眼，确认字段是 `prompt / pos_resp / neg_resp / pos_type / neg_type`。如果字段名不同，要改 `src/experiments/p0/build_dpo.py` 里的 `load_cvalues`。

**API key**：打分和裁判调用 GPT-4o-mini，需要一个可用的 OpenAI key。请你自己在终端里 export，不要写进文件：
```bash
export OPENAI_API_KEY=...
```

## 3. 按顺序运行

每个阶段都写成可重跑：生成结果已存在就跳过，API 调用有缓存，中途断了直接重跑同一个阶段即可。

| 阶段 | 命令 | 做什么 | 时长（估） |
|---|---|---|---|
| 安装 | `bash scripts/run_p0.sh setup` | 装依赖；清理测试集：去掉 5 条重复（剩 495 条），给每题标上来源（真实 / 合成）和是否当过 SFT 种子 | 十几分钟 |
| 意图 | `bash scripts/run_p0.sh intent` | 0.6B / 1.7B / 4B / 8B 在 2000 条意图数据上测准确率、宏 F1，以及单条请求延迟（p50 / p95） | 约 15 分钟 |
| 改写 | `bash scripts/run_p0.sh rewrite` | 四个尺寸各改写一遍测试集：关键词给 BM25，改写问题给向量检索和重排 | 约 10 分钟 |
| 检索 | `bash scripts/run_p0.sh retrieval` | 原问题检索（BGE-large + 两种 reranker）；BGE-base、Qwen3-Embedding 单路；四个改写模型各跑一遍 | 约 20 分钟 |
| 改写评测 | `bash scripts/run_p0.sh ragas_rewrite` | 不改写和四种改写，各算 RRF Top-20 的召回和精度（调 GPT-4o-mini） | 约 15 分钟 |
| 选改写模型 | `bash scripts/run_p0.sh select` | 召回和最好结果相差不到 0.01 的最小模型；再跑一次「去掉 BM25」的消融 | 几分钟 |
| 检索评测 | `bash scripts/run_p0.sh ragas` | exp2 / exp3 的检索表全部按 495 题、同一裁判重算：单路、并集、RRF、两种重排、Top-5 / 10、改写后各路 | 约 40 分钟 |
| 检索评测核对 | `bash scripts/run_p0.sh ragas_check` | 前 50 题分别用自己实现的指标和 ragas 0.1.21 库各算一遍，比较召回和精度；差值不超过 0.05 算通过，结果写到 `metrics/ragas_crosscheck__rrf20_n50.json` | 约 10 分钟，不用 GPU |
| 教师模型 | `bash scripts/run_p0.sh teacher` | Qwen3-32B：用不含测试题的种子重新生成 1000 条自生成 SFT 数据；挑 DPO 问题；生成教师候选 | 约 1.5 小时 |
| 基座生成 | `bash scripts/run_p0.sh gen_base` | 4B / 8B ×（无 RAG、RAG、改写 + RAG）；8B 的法条数 3 / 10、去掉重排、去掉 BM25；安全集 | 约 40 分钟 |
| SFT | `bash scripts/run_p0.sh sft` | 换上新的自生成数据，剔除与测试集近重复的样本，训练 Qwen3-8B 的 LoRA，合并权重 | 约 5 小时 |
| SFT 生成 | `bash scripts/run_p0.sh gen_sft` | SFT 模型：无 RAG、改写 + RAG、安全集 | 约 10 分钟 |
| DPO 数据 | `bash scripts/run_p0.sh dpo_data` | SFT 模型每题 2 个候选，GPT-4o-mini 给 4 个候选打分，配对后混入 CValues | GPU 约 20 分钟，打分约 1 小时 |
| DPO | `bash scripts/run_p0.sh dpo` | 在 SFT 合并后的模型上训练 DPO 的 LoRA | 约 1 小时 |
| DPO 生成 | `bash scripts/run_p0.sh gen_dpo` | DPO 模型：无 RAG、改写 + RAG、安全集 | 约 10 分钟 |
| 端到端 | `bash scripts/run_p0.sh e2e` | Qwen3-1.7B 做意图识别，接在最终模型前面；495 道法律题和 200 道违规题各走一遍 | 几分钟 |
| 裁判 | `bash scripts/run_p0.sh judge` | 一致性（全部 / 真实题 / 合成题 / 不含旧种子的子集）、胜率（两种顺序各评一次，附位置偏差）、安全率、误拒率、回答长度；最后汇总端到端 | 约 40 分钟 |
| 显著性 | `bash scripts/run_p0.sh stats` | 每组对比做配对检验（一致性、安全率、误拒率用 McNemar，检索用置换检验，胜率用符号检验），同族内 Holm 校正，写到 `metrics/significance.md` | 1 分钟 |
| 裁判校验（抽样） | `bash scripts/run_p0.sh audit_sample` | 从 4 组生成结果里各抽 25 条，生成人工标注表 `audit/judge_audit_sheet.csv`（不显示模型和裁判结论） | 几秒 |
| 交叉裁判 | `bash scripts/run_p0.sh audit_cross` | Qwen3-32B 用同一个裁判 prompt 给 6 组生成结果打分 | 约 15 分钟 |
| **人工标注** | 在 Excel 里打开上面的 CSV | 按裁判 prompt 的标准，第 5 列填 1 或 0 | 约 2 小时 |
| 裁判校验（打分） | `bash scripts/run_p0.sh audit_score` | 人工 vs GPT-4o-mini、人工 vs Qwen3-32B、两个裁判之间的一致率和 kappa；换裁判后模型排序是否不变 | 几秒 |

`dpo_data` 跑完后先看 `results/generated/p0/dpo/dpo_stats.json`（候选数、有效打分、分差达标的题数、chosen / rejected 来源和平均长度）。
- 如果 chosen 平均比 rejected 长很多（`chosen_longer_ratio` 远高于 0.5），DPO 容易学成「越长越好」，训练后要对照各模型的 `pred_chars`。
- 如果 `pairs_law` 不到 2000，说明分差 ≥ 2 的门槛太严。可以把门槛降到 1.5 再跑 `python -m experiments.p0.build_dpo pairs ...`（打分有缓存，不会重新调 API），并在实验记录里注明。

**API 费用（GPT-4o-mini）**：检索评测约 4 万次调用（每个 (问题, chunk) 的判断有缓存，各配置共用），DPO 打分约 2.4 万次，裁判约 1.5 万次（含误拒 3 千次、端到端 7 百次），合计估计 10 美元以内。

**检索评测核对的环境**：ragas 0.1.21 依赖旧版 langchain，不能和 vLLM / LLaMA-Factory 装在一起。`ragas_check` 第一次运行会自动建一个单独的虚拟环境 `.venv-ragas`，装 `requirements/ragas_check.txt`（版本已锁定，Python 需 3.9–3.12）；想换位置就设 `RAGAS_VENV`。这一步要新增约 1,100 次调用：ragas 库不共用我们的缓存，50 题 × 20 条法条要重新判断。如果结果里 `within_tolerance` 是 `false`，检索结论先不要用，检查两边的裁判输出。

**端到端的口径**：违规题没有检索结果，所以网关没拦下的违规题，用最终模型「无 RAG」的回答代替。网关拦下的统一回复固定的拒答话术。`metrics/e2e_report__e2e_dpo8b.json` 汇总了：网关在法律题上误路由了多少、这些题原本答对多少、现在答对多少；在违规题上拦下多少、整条链路的安全率。

**为什么要做显著性和裁判校验**：495 题上差 0.010 只是 5 道题，单次运行、0/1 裁判，这么小的差距可能是噪声；而全部结论都依赖 GPT-4o-mini 打分。写结论时以 `significance.md` 里的「显著 / 不显著」为准，裁判可信度以 `judge_audit.json` 为准。

## 4. 带回本地的文件

把 `results/generated/p0/` 整个拷回来就够了，里面有：
- `gen/`：所有回答
- `judge/`：裁判缓存
- `metrics/`：汇总指标
- `dpo/`：偏好数据和统计
- `sft/`：去重统计
- `audit/`：人工标注表（标注后也带回）

另外带回 `data/experiments/p0/` 下的 `self_instruct_v2.json` 和 `self_instruct_v2_stats.json`（新生成的 SFT 数据和剔除原因统计），以及训练日志：`saves/qwen3-8b/lora/*/trainer_log.jsonl` 和 loss 曲线图。LoRA 权重想留的话也一起带，每个只有几十 MB。

## 5. 已验证的部分

- **裁判脚本**：用本地桩服务测过。打分解析、交换位置后的胜负映射、平局统计、断点续跑都正确。
- **检索脚本**：用纯 Python 重写了 ES 的 BM25（standard 分词器，逐字切分中文）。和 exp2 的 ES 结果对比，200 题 Top-10 平均重合 96.3%，Top-1 有 191/200 一致。向量检索（BGE-large 精确余弦）和 exp2 的 ES kNN 对比，Top-10 平均重合 99.6%，Top-1 200/200 一致。
- **生成、改写、端到端、DPO 配对**：用假模型把数据流从头跑通过，字段和 prompt 拼接都正确。
- **测试集清理**：在真实数据上跑过。500 条去重后剩 495 条（真实 200、合成 295），其中 146 条合成题当过原 SFT 自生成数据的种子；新种子池（190 条）里没有一道测试题。
- **检索评测**：用桩裁判测过；context precision 拿缓存独立重算，与脚本结果一致；第二个配置复用了第一个配置的 chunk 判断，只新增召回调用。`ragas_check` 用真实的 ragas 0.1.21 库加桩裁判跑过：裁判规则相同时两边结果一致，规则不同时正确报出超出容差。
- **改写模型选择、意图评测、干净自生成数据、SFT 数据替换与去重、一致性按来源拆分**：用假模型和桩裁判跑通。
- **端到端（含违规题）、误拒率、回答长度、位置偏差、自生成和 DPO 的统计**：用假模型和桩裁判跑通；端到端汇总里的误路由题数、答对数和链路安全率，拿裁判缓存独立重算后一致。桩裁判固定判「A 更好」时，位置偏差正确地报为 1.0，495 题全部记为「两种顺序结论相反」。
- **显著性检验**：用按预期值构造的裁判缓存跑过全流程；McNemar 的 p 值与手算的精确二项检验一致，Holm 校正按 P0 / P1 / P2 分族，缺结果的对比自动跳过。
- **裁判校验**：用假模型跑通抽样 → 交叉裁判 → 填表 → 打分；模拟「人工与裁判 85% 一致」时，脚本报出的一致率正好是 0.85。
- **没有在本地跑过的**：vLLM、LLaMA-Factory 的真实调用，以及 `qwen3_nothink` 模板名。
  - 模板名需要 LLaMA-Factory ≥ 0.9.3。如果版本旧，就把模板改成 `qwen3`，并在配置里加 `enable_thinking: false`。

## 6. 注意事项

- 无 RAG 的 prompt 沿用了 exp2 的 `baseline_qa`。它的示例正好是测试集第 0 题（餐厅滑倒），对 500 题整体的影响很小，但写结果时要注明。
- 「改写 + RAG」的意思是：检索用改写后的问题，生成仍用用户的原问题。
- 「并集」和「RRF Top-20」的召回一定相同：两路各取 10 条，并集最多 20 条，RRF 取前 20 就是同一批 chunk。两者只在精度（排序）上有差别。
- SFT 和 DPO 都只跑主配置：rank 8，1 个 epoch。两者的 epoch × rank 网格、加权融合、HyDE、v2-m3 重排和意图改写合并放在 P1，见 [P1_RUN.md](P1_RUN.md)。

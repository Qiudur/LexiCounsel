# Data Policy / 数据政策

## English

The repository includes only small demonstration fixtures and benchmark summaries. Full training corpora,
generated answers, Elasticsearch indices, and model checkpoints are intentionally excluded.

```text
data/raw/          source corpora
data/processed/    cleaned and chunked corpora
data/experiments/  full experiment datasets
results/generated/ model outputs
checkpoints/       LoRA adapters and checkpoints
```

Before redistributing a dataset, verify its license, remove personal information, and document provenance.

## 中文

本仓库仅包含小型演示数据和基准指标摘要。完整训练语料、生成回答、Elasticsearch 索引与模型检查点不纳入 Git 仓库。

```text
data/raw/          原始语料
data/processed/    清洗与切分后的语料
data/experiments/  完整实验数据集
results/generated/ 模型生成结果
checkpoints/       LoRA 适配器与模型检查点
```

重新分发数据集前，必须核实许可证、移除个人信息，并记录数据来源。


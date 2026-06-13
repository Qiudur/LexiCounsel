# Contributing / 贡献指南

## English

1. Create a virtual environment and install `python -m pip install -e '.[dev]'`.
2. Keep public fixtures small, synthetic, or properly licensed.
3. Run `ruff check src/lexicounsel tests` and `python -m unittest discover -s tests -v` before a PR.
4. Never commit API keys, model weights, private legal documents, or personal case data.
5. Write reader-facing documentation in English first, followed by Chinese.

## 中文

1. 创建虚拟环境并执行 `python -m pip install -e '.[dev]'`。
2. 公开样例应保持小型、使用合成数据，或确保具有合法许可。
3. 提交 PR 前运行上述检查和测试命令。
4. 不得提交 API 密钥、模型权重、私密法律文件或个人案件数据。
5. 面向读者的文档应先写英文，再写中文。


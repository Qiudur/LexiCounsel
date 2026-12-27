#!/usr/bin/env bash
# Pack the git-ignored input data the P0 GPU run needs (code comes from `git clone`).
# Run from the repository root: bash scripts/p0_pack_data.sh
set -euo pipefail
OUT=results/generated/p0_data.tar.gz
mkdir -p results/generated
tar -czf "$OUT" \
  data/experiments/exp2/qa_testset_500.json \
  data/experiments/exp2/rag/chunks.jsonl \
  data/experiments/exp1/intent/intent_2k.json \
  data/experiments/exp3/sft/train.json \
  data/experiments/exp3/sft/val.json \
  data/experiments/exp3/sft/lawzhidao_best_sft_all.json
ls -lh "$OUT"

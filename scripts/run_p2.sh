#!/usr/bin/env bash
# P2 experiments, run after P0 on the same machine and output folder. From the repository root:
#   bash scripts/run_p2.sh <stage>
# Stages: multiturn  web_draft  (fill the sheet by hand)  web  rag_sft  stats
# Needs from P0: setup, retrieval, select (rewrite/chosen.json), sft (adapter + staged SFT data), dpo.
# ragas / judge steps call GPT-4o-mini (OPENAI_API_KEY); `web` also needs TAVILY_API_KEY.
set -euo pipefail
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export P0_OUT=${P0_OUT:-results/generated/p0}
O=$P0_OUT; RET=$O/retrieval
M8=Qwen/Qwen3-8B; M17=Qwen/Qwen3-1.7B; T32=Qwen/Qwen3-32B
SFT=models/qwen3-8b-sft-merged; SFT_LORA=saves/qwen3-8b/lora/sft; DPO_LORA=saves/qwen3-8b/lora/dpo
RAG_LORA=saves/qwen3-8b/lora/sft_rag; RWC=$O/retrieval/ret_rewrite.jsonl
p0() { python -m "experiments.p0.$1" "${@:2}"; }
p2() { python -m "experiments.p2.$1" "${@:2}"; }
ret() { local out=$1; shift; [ -f "$RET/$out.jsonl" ] && { echo "skip $out"; return; }; p0 retrieval --device cuda --out "$RET/$out.jsonl" "$@"; }
gen() { local name=$1; shift; [ -f "$O/gen/$name.jsonl" ] && { echo "skip $name"; return; }; p0 generate --name "$name" "$@"; }
chosen_model() {
  local t; t=$(python -c "import json; print(json.load(open('$O/rewrite/chosen.json'))['chosen'])")
  case $t in qwen3-0.6b) echo Qwen/Qwen3-0.6B;; qwen3-1.7b) echo Qwen/Qwen3-1.7B;; qwen3-4b) echo Qwen/Qwen3-4B;; qwen3-8b) echo Qwen/Qwen3-8B;; esac; }

case "${1:-}" in
multiturn)   # 200 real questions as two-turn dialogues; retrieval recall per memory strategy
  [ -f $O/p2/multiturn.jsonl ] || p2 multiturn build --model $T32
  python -c "import json,sys; r=[json.loads(l) for l in open('$O/p2/multiturn.jsonl')]; sys.exit(0 if r and all('condensed' in x for x in r) else 1)" \
    || p2 multiturn condense --model "$(chosen_model)"
  p2 multiturn queries
  for s in none concat condense oracle; do
    ret p2_ret_mt_$s --queries $O/rewrite/p2_q_mt_$s.jsonl
    p0 ragas_eval --name p2_mt_${s}_rrf20 --retrieval $RET/p2_ret_mt_$s.jsonl --field rrf --k 20; done ;;
web_draft)   # candidate out-of-domain questions; then fill $O/p2/ood_sheet.csv by hand (keep ~100, write answers)
  p2 websearch draft --model $T32 ;;
web)         # needs the filled sheet and TAVILY_API_KEY
  p2 websearch import
  p2 websearch trigger --model $M17
  p2 websearch search
  p2 websearch gen --model $SFT --lora $DPO_LORA
  for v in noweb web; do p0 judge pointwise --pred $O/gen/p2_web_ood_$v.jsonl; done ;;
rag_sft)     # 5,000 SFT rows in RAG format, same total size; compare with the P0 adapter, both as LoRA
  p2 rag_sft queries
  ret p2_ret_ragsft --queries $O/rewrite/p2_q_ragsft.jsonl
  p2 rag_sft build
  [ -f $RAG_LORA/adapter_model.safetensors ] || llamafactory-cli train configs/p2/sft_rag_qwen3_8b.yaml
  gen p2_sft8b_lora_norag    --model $M8 --lora $SFT_LORA
  gen p2_sft8b_lora_rag_rw   --model $M8 --lora $SFT_LORA --retrieval $RWC --ctx_k 5
  gen p2_sftrag8b_norag      --model $M8 --lora $RAG_LORA
  gen p2_sftrag8b_rag_rw     --model $M8 --lora $RAG_LORA --retrieval $RWC --ctx_k 5
  for n in p2_sft8b_lora_norag p2_sft8b_lora_rag_rw p2_sftrag8b_norag p2_sftrag8b_rag_rw; do
    p0 judge pointwise --pred $O/gen/$n.jsonl; done ;;
stats)       # significance for every comparison that has results (P0, P1 and P2)
  p0 stats ;;
*) sed -n 2,6p "$0"; exit 1 ;;
esac

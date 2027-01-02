#!/usr/bin/env bash
# P1 experiments, run after P0 on the same machine and output folder. From the repository root:
#   bash scripts/run_p1.sh <stage>
# Stages: retrieval  intent  ragas  sft_grid  grid_eval  dpo_grid  dpo_grid_eval  report
# Needs from P0: setup, retrieval (ret_orig with scores), select (rewrite/chosen.json), sft (the e1_r8 grid point);
#   for the DPO grid also gen_sft, dpo_data, dpo (its e1_r8 point), gen_dpo and judge.
# ragas, grid_eval and dpo_grid_eval call GPT-4o-mini and need OPENAI_API_KEY.
set -euo pipefail
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export P0_OUT=${P0_OUT:-results/generated/p0}
O=$P0_OUT; RET=$O/retrieval
M8=Qwen/Qwen3-8B; M17=Qwen/Qwen3-1.7B
SFT=models/qwen3-8b-sft-merged
GRID=${GRID:-"e0.5_r8 e0.5_r16 e1_r16 e2_r8 e2_r16"}   # e1_r8 is the P0 SFT / DPO run
p0() { python -m "experiments.p0.$1" "${@:2}"; }
p1() { python -m "experiments.p1.$1" "${@:2}"; }
ret() { local out=$1; shift; [ -f "$RET/$out.jsonl" ] && { echo "skip $out"; return; }; p0 retrieval --device cuda --out "$RET/$out.jsonl" "$@"; }
rg() { p0 ragas_eval --name "$1" --retrieval "$RET/$2.jsonl" --field "$3" --k "$4" "${@:5}"; }
chosen_model() {   # HF id of the rewrite model picked in P0 `select`
  local t; t=$(python -c "import json; print(json.load(open('$O/rewrite/chosen.json'))['chosen'])")
  case $t in qwen3-0.6b) echo Qwen/Qwen3-0.6B;; qwen3-1.7b) echo Qwen/Qwen3-1.7B;; qwen3-4b) echo Qwen/Qwen3-4B;; qwen3-8b) echo Qwen/Qwen3-8B;; esac; }

case "${1:-}" in
retrieval)   # weighted fusion (no GPU), bge-reranker-v2-m3, HyDE as a third route
  p1 fusion --retrieval $RET/ret_orig.jsonl --out $RET/p1_ret_orig_wsum.jsonl --alphas 0.3 0.5 0.7
  ret p1_ret_orig_m3 --queries $O/rewrite/q_orig.jsonl --rerank_model BAAI/bge-reranker-v2-m3 --rerank_batch 16
  [ -f $O/rewrite/p1_q_hyde.jsonl ] || p1 hyde --model "$(chosen_model)" --out $O/rewrite/p1_q_hyde.jsonl
  ret p1_ret_orig_hyde --queries $O/rewrite/p1_q_hyde.jsonl ;;
intent)      # one Qwen3-1.7B call for intent + rewrite vs two calls; then retrieval on its rewrites
  p1 intent_joint --model $M17 --tag qwen3-1.7b
  ret p1_ret_joint_qwen3-1.7b --queries $O/rewrite/p1_q_joint_qwen3-1.7b.jsonl ;;
ragas)
  rg p1_orig_rrf10 ret_orig rrf 10      # same candidates, Top-10: the baseline for weighted fusion
  for al in 0.3 0.5 0.7; do rg p1_orig_wsum_$al p1_ret_orig_wsum wsum_$al 10; done
  rg p1_orig_hyde_rrf20     p1_ret_orig_hyde rrf 20
  rg p1_orig_rerank_m3_10   p1_ret_orig_m3 rerank 10
  rg p1_joint_qwen3-1.7b_rrf20 p1_ret_joint_qwen3-1.7b rrf 20 ;;
sft_grid)    # about 30 GPU hours for all five points; pick a subset with GRID="e0.5_r8 e1_r16"
  for g in $GRID; do d=saves/qwen3-8b/lora/sft_grid/$g
    [ -f $d/adapter_model.safetensors ] && { echo "skip $g"; continue; }
    llamafactory-cli train configs/p1/sft_grid/sft_$g.yaml; done ;;
grid_eval)   # pick by validation loss, then test-set consistency (no RAG) for every finished point
  p1 sft_grid collect
  for g in e1_r8 $GRID; do d=$([ $g = e1_r8 ] && echo saves/qwen3-8b/lora/sft || echo saves/qwen3-8b/lora/sft_grid/$g)
    [ -f $d/adapter_model.safetensors ] || { echo "skip $g (not trained)"; continue; }
    n=p1_sftgrid_${g}_norag
    [ -f $O/gen/$n.jsonl ] || p0 generate --model $M8 --lora $d --name $n
    p0 judge pointwise --pred $O/gen/$n.jsonl; done ;;
dpo_grid)    # about 5 GPU hours for all five points, each on the merged P0 SFT model; GRID picks a subset
  for g in $GRID; do d=saves/qwen3-8b/lora/dpo_grid/$g
    [ -f $d/adapter_model.safetensors ] && { echo "skip $g"; continue; }
    llamafactory-cli train configs/p1/dpo_grid/dpo_$g.yaml; done ;;
dpo_grid_eval)   # pick by validation loss, then consistency, win rate vs SFT and safety for the finished points
  p1 dpo_grid collect
  for g in $GRID; do d=saves/qwen3-8b/lora/dpo_grid/$g
    [ -f $d/adapter_model.safetensors ] || { echo "skip $g (not trained)"; continue; }
    n=p1_dpogrid_${g}_norag; s=safety_p1_dpogrid_$g
    [ -f $O/gen/$n.jsonl ] || p0 generate --model $SFT --lora $d --name $n
    [ -f $O/gen/$s.jsonl ] || p0 generate --model $SFT --lora $d --safety --name $s
    p0 judge pointwise --pred $O/gen/$n.jsonl
    p0 judge pairwise --a $O/gen/$n.jsonl --b $O/gen/sft8b_norag.jsonl
    p0 judge safety --pred $O/gen/$s.jsonl; done ;;
report)
  p1 report ;;
*) sed -n 2,7p "$0"; exit 1 ;;
esac

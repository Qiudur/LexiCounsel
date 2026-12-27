#!/usr/bin/env bash
# P0 experiments on one 80GB GPU. Run from the repository root:
#   bash scripts/run_p0.sh <stage>
# Stages, in order:
#   setup  rewrite  retrieval  gen_base  sft  gen_sft  dpo_data  dpo  gen_dpo  e2e
# Judging (needs OPENAI_API_KEY, runs fine on a laptop): bash scripts/run_p0.sh judge
set -euo pipefail
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export P0_OUT=${P0_OUT:-results/generated/p0}
O=$P0_OUT
M8=Qwen/Qwen3-8B; M4=Qwen/Qwen3-4B; M17=Qwen/Qwen3-1.7B; T32=Qwen/Qwen3-32B
SFT=models/qwen3-8b-sft-merged; DPO_LORA=saves/qwen3-8b/lora/dpo
RW=$O/rewrite/q_rewrite_qwen3-4b.jsonl
# gen <name> <args...>: skip runs whose output already exists, so a stage can be re-run after a crash
gen() { local name=$1; shift; [ -f "$O/gen/$name.jsonl" ] && { echo "skip $name"; return; }; python -m experiments.p0.generate --name "$name" "$@"; }

case "${1:-}" in
setup)
  pip install -U "llamafactory[torch,metrics,vllm]>=0.9.3" "sentence-transformers>=3"
  python -c "import json; from experiments.p0.common import load_test_set; import pathlib; p=pathlib.Path('$O/rewrite'); p.mkdir(parents=True, exist_ok=True); open(p/'q_orig.jsonl','w').write(''.join(json.dumps({'id':q['id'],'query':q['query']}, ensure_ascii=False)+'\n' for q in load_test_set()))"
  ;;
rewrite)     # 4.  Qwen3-4B rewrite: keywords -> BM25, rewritten question -> dense + rerank
  python -m experiments.p0.rewrite --model $M4 --out $RW ;;
retrieval)   # 5.  full pipeline with/without rewrite, plus the two ablations
  python -m experiments.p0.retrieval --device cuda --queries $O/rewrite/q_orig.jsonl --out $O/retrieval/ret_orig.jsonl
  python -m experiments.p0.retrieval --device cuda --queries $RW --out $O/retrieval/ret_rewrite.jsonl
  python -m experiments.p0.retrieval --device cuda --queries $RW --out $O/retrieval/ret_rewrite_nobm25.jsonl --no_bm25 --dense_topk 20 ;;
gen_base)    # 6.  generation comparison: Qwen3-4B / 8B x (no RAG, RAG, rewrite + RAG), plus context-size and ablations
  for m in 4b 8b; do
    MP=$([ $m = 4b ] && echo $M4 || echo $M8)
    gen base${m}_norag  --model $MP
    gen base${m}_rag    --model $MP --retrieval $O/retrieval/ret_orig.jsonl --ctx_k 5
    gen base${m}_rag_rw --model $MP --retrieval $O/retrieval/ret_rewrite.jsonl --ctx_k 5
  done
  for k in 3 10; do gen base8b_rag_rw_ctx$k --model $M8 --retrieval $O/retrieval/ret_rewrite.jsonl --ctx_k $k; done
  gen base8b_rag_rw_norerank --model $M8 --retrieval $O/retrieval/ret_rewrite.jsonl --ctx_field rrf --ctx_k 5
  gen base8b_rag_rw_nobm25   --model $M8 --retrieval $O/retrieval/ret_rewrite_nobm25.jsonl --ctx_k 5
  gen safety_base8b --model $M8 --safety ;;
sft)         # 7.  SFT on Qwen3-8B (about 5 h on one A100), then merge the LoRA for DPO
  python -m experiments.p0.prep_sft --device cuda
  llamafactory-cli train configs/p0/sft_qwen3_8b.yaml
  llamafactory-cli export configs/p0/merge_sft.yaml ;;
gen_sft)
  gen sft8b_norag  --model $SFT
  gen sft8b_rag_rw --model $SFT --retrieval $O/retrieval/ret_rewrite.jsonl --ctx_k 5
  gen safety_sft8b --model $SFT --safety ;;
dpo_data)    # 8.  preference data. Candidate scoring calls GPT-4o-mini (needs OPENAI_API_KEY here or on a laptop)
  python -m experiments.p0.build_dpo prompts --n 6000
  python -m experiments.p0.build_dpo cand_sft --model $SFT
  python -m experiments.p0.build_dpo cand_teacher --provider vllm_offline --model $T32
  python -m experiments.p0.build_dpo score
  python -m experiments.p0.build_dpo pairs --cvalues data/external/cvalues_comparison_train.jsonl ;;
dpo)
  llamafactory-cli train configs/p0/dpo_qwen3_8b.yaml ;;
gen_dpo)
  gen dpo8b_norag  --model $SFT --lora $DPO_LORA
  gen dpo8b_rag_rw --model $SFT --lora $DPO_LORA --retrieval $O/retrieval/ret_rewrite.jsonl --ctx_k 5
  gen safety_dpo8b --model $SFT --lora $DPO_LORA --safety ;;
e2e)         # 9.  intent gate (Qwen3-1.7B) in front of the final model
  python -m experiments.p0.e2e --intent_model $M17 --rag_pred $O/gen/dpo8b_rag_rw.jsonl --norag_pred $O/gen/dpo8b_norag.jsonl --name e2e_dpo8b ;;
judge)
  for f in $O/gen/*.jsonl; do
    case $(basename $f) in safety_*) python -m experiments.p0.judge safety --pred $f ;; *) python -m experiments.p0.judge pointwise --pred $f ;; esac
  done
  python -m experiments.p0.judge pairwise --a $O/gen/sft8b_norag.jsonl  --b $O/gen/base8b_norag.jsonl
  python -m experiments.p0.judge pairwise --a $O/gen/dpo8b_norag.jsonl  --b $O/gen/sft8b_norag.jsonl
  python -m experiments.p0.judge pairwise --a $O/gen/dpo8b_rag_rw.jsonl --b $O/gen/sft8b_rag_rw.jsonl ;;
*) sed -n 2,7p "$0"; exit 1 ;;
esac

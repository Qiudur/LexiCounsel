#!/usr/bin/env bash
# P0 experiments on one 80GB GPU. Run from the repository root:
#   bash scripts/run_p0.sh <stage>
# Stages, in order (each can be re-run; finished outputs are skipped, API calls are cached):
#   setup  intent  rewrite  retrieval  ragas_rewrite  select  ragas  ragas_check  teacher  gen_base
#   sft  gen_sft  dpo_data  dpo  gen_dpo  e2e  judge  stats  audit_sample  audit_cross  audit_score
# audit_score runs after the annotation sheet from audit_sample has been filled in by hand.
# Stages that call GPT-4o-mini (ragas_rewrite, ragas, ragas_check, dpo_data scoring, judge) need OPENAI_API_KEY.
set -euo pipefail
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export P0_OUT=${P0_OUT:-results/generated/p0}
O=$P0_OUT
M8=Qwen/Qwen3-8B; M4=Qwen/Qwen3-4B; M17=Qwen/Qwen3-1.7B; M06=Qwen/Qwen3-0.6B; T32=Qwen/Qwen3-32B
SIZES="0.6b:$M06 1.7b:$M17 4b:$M4 8b:$M8"
SFT=models/qwen3-8b-sft-merged; DPO_LORA=saves/qwen3-8b/lora/dpo
RET=$O/retrieval; RWC=$O/rewrite/q_rewrite_chosen.jsonl
py() { python -m "experiments.p0.$1" "${@:2}"; }
# gen <name> <args...>: skip runs whose output already exists
gen() { local name=$1; shift; [ -f "$O/gen/$name.jsonl" ] && { echo "skip $name"; return; }; py generate --name "$name" "$@"; }
# ret <out> <args...>
ret() { local out=$1; shift; [ -f "$RET/$out.jsonl" ] && { echo "skip $out"; return; }; py retrieval --device cuda --out "$RET/$out.jsonl" "$@"; }
# rg <name> <retrieval file> <field> <k> [extra]
rg() { py ragas_eval --name "$1" --retrieval "$RET/$2.jsonl" --field "$3" --k "$4" "${@:5}"; }

case "${1:-}" in
setup)
  pip install -U "llamafactory[torch,metrics,vllm]>=0.9.3" "sentence-transformers>=3"
  py prep_testset      # 495 unique questions with source / seed_leak flags
  python -c "import json,pathlib; from experiments.p0.common import load_test_set; p=pathlib.Path('$O/rewrite'); p.mkdir(parents=True, exist_ok=True); open(p/'q_orig.jsonl','w').write(''.join(json.dumps({'id':q['id'],'query':q['query']}, ensure_ascii=False)+'\n' for q in load_test_set()))" ;;
intent)      # accuracy / macro-F1 on intent_2k + single-request latency, per size
  for s in $SIZES; do py intent_eval --tag "qwen3-${s%%:*}" --model "${s#*:}"; done ;;
rewrite)     # every size rewrites the test questions (keywords -> BM25, rewrite -> dense + rerank)
  for s in $SIZES; do t=qwen3-${s%%:*}; f=$O/rewrite/q_rewrite_$t.jsonl
    [ -f $f ] || py rewrite --model "${s#*:}" --out $f; done ;;
retrieval)   # no-rewrite configurations + one run per rewrite model
  ret ret_orig      --queries $O/rewrite/q_orig.jsonl
  ret ret_orig_rerank_base --queries $O/rewrite/q_orig.jsonl --rerank_model BAAI/bge-reranker-base
  ret ret_orig_bge_base    --queries $O/rewrite/q_orig.jsonl --no_bm25 --no_rerank --embed_model BAAI/bge-base-zh-v1.5
  ret ret_orig_qwen3emb    --queries $O/rewrite/q_orig.jsonl --no_bm25 --no_rerank --embed_model Qwen/Qwen3-Embedding-0.6B --query_prompt_name query
  for s in $SIZES; do t=qwen3-${s%%:*}; ret ret_rw_$t --queries $O/rewrite/q_rewrite_$t.jsonl; done ;;
ragas_rewrite)  # recall/precision of RRF Top-20 for each rewrite model and for no rewrite
  rg orig_rrf20 ret_orig rrf 20
  for s in $SIZES; do t=qwen3-${s%%:*}; rg rw_${t}_rrf20 ret_rw_$t rrf 20; done ;;
select)      # smallest rewrite model within 0.01 recall of the best; then the no-BM25 ablation on it
  py select_rewrite
  t=$(python -c "import json; print(json.load(open('$O/rewrite/chosen.json'))['chosen'])")
  cp $RET/ret_rw_$t.jsonl $RET/ret_rewrite.jsonl
  ret ret_rewrite_nobm25 --queries $RWC --no_bm25 --dense_topk 20 ;;
ragas)       # the exp2 / exp3 retrieval tables, rebuilt on all 495 questions with one judge
  rg orig_bm25_10      ret_orig bm25 10
  rg orig_bge_large_10 ret_orig dense 10
  rg orig_bge_base_10  ret_orig_bge_base dense 10
  rg orig_qwen3emb_10  ret_orig_qwen3emb dense 10
  rg orig_union        ret_orig union 20
  rg orig_rerank_large_10 ret_orig rerank 10
  rg orig_rerank_large_5  ret_orig rerank 5
  rg orig_rerank_base_10  ret_orig_rerank_base rerank 10
  rg rw_bm25_10        ret_rewrite bm25 10
  rg rw_dense_10       ret_rewrite dense 10
  rg rw_rerank_10      ret_rewrite rerank 10
  rg rw_rerank_5       ret_rewrite rerank 5
  rg rw_nobm25_rerank_5 ret_rewrite_nobm25 rerank 5 ;;
ragas_check) # first 50 questions: our recall / precision vs the ragas 0.1.21 library (own venv, no GPU)
  rg xcheck ret_orig rrf 20 --limit 50
  V=${RAGAS_VENV:-.venv-ragas}
  [ -x $V/bin/python ] || python -m venv $V
  $V/bin/python -c "import ragas, langchain_openai, datasets" 2>/dev/null || $V/bin/python -m pip install -q -r requirements/ragas_check.txt
  $V/bin/python -m experiments.p0.ragas_crosscheck --retrieval $RET/ret_orig.jsonl --field rrf --k 20 --limit 50 \
    --ours $O/metrics/ragas__xcheck__gpt-4o-mini.json ;;
teacher)     # Qwen3-32B: clean self-instruct SFT data, DPO prompts and teacher candidates
  [ -f data/experiments/p0/self_instruct_v2.json ] || py selfinstruct_sft --provider vllm_offline --model $T32
  [ -f $O/dpo/prompts.jsonl ] || py build_dpo prompts --n 6000
  [ -f $O/dpo/cand_teacher.jsonl ] || py build_dpo cand_teacher --provider vllm_offline --model $T32 ;;
gen_base)    # Qwen3-4B / 8B x (no RAG, RAG, rewrite + RAG), context size and ablations, safety set
  for m in 4b 8b; do MP=$([ $m = 4b ] && echo $M4 || echo $M8)
    gen base${m}_norag  --model $MP
    gen base${m}_rag    --model $MP --retrieval $RET/ret_orig.jsonl --ctx_k 5
    gen base${m}_rag_rw --model $MP --retrieval $RET/ret_rewrite.jsonl --ctx_k 5
  done
  for k in 3 10; do gen base8b_rag_rw_ctx$k --model $M8 --retrieval $RET/ret_rewrite.jsonl --ctx_k $k; done
  gen base8b_rag_rw_norerank --model $M8 --retrieval $RET/ret_rewrite.jsonl --ctx_field rrf --ctx_k 5
  gen base8b_rag_rw_nobm25   --model $M8 --retrieval $RET/ret_rewrite_nobm25.jsonl --ctx_k 5
  gen safety_base8b --model $M8 --safety ;;
sft)         # clean SFT data, Qwen3-8B LoRA (about 5 h on one A100), merge for DPO
  py prep_sft --device cuda
  llamafactory-cli train configs/p0/sft_qwen3_8b.yaml
  llamafactory-cli export configs/p0/merge_sft.yaml ;;
gen_sft)
  gen sft8b_norag  --model $SFT
  gen sft8b_rag_rw --model $SFT --retrieval $RET/ret_rewrite.jsonl --ctx_k 5
  gen safety_sft8b --model $SFT --safety ;;
dpo_data)    # SFT-model candidates, GPT-4o-mini rubric scores, pairs + CValues
  [ -f $O/dpo/cand_sft.jsonl ] || py build_dpo cand_sft --model $SFT
  py build_dpo score
  py build_dpo pairs --cvalues data/external/cvalues_comparison_train.jsonl ;;
dpo)
  llamafactory-cli train configs/p0/dpo_qwen3_8b.yaml ;;
gen_dpo)
  gen dpo8b_norag  --model $SFT --lora $DPO_LORA
  gen dpo8b_rag_rw --model $SFT --lora $DPO_LORA --retrieval $RET/ret_rewrite.jsonl --ctx_k 5
  gen safety_dpo8b --model $SFT --lora $DPO_LORA --safety ;;
e2e)         # intent gate (Qwen3-1.7B) in front of the final model: legal test set + 违规 safety set
  py e2e --intent_model $M17 --rag_pred $O/gen/dpo8b_rag_rw.jsonl --norag_pred $O/gen/dpo8b_norag.jsonl \
    --safety_pred $O/gen/safety_dpo8b.jsonl --name e2e_dpo8b ;;
judge)
  for f in $O/gen/*.jsonl; do
    case $(basename $f) in safety_*) py judge safety --pred $f ;; *) py judge pointwise --pred $f ;; esac
  done
  py judge pairwise --a $O/gen/sft8b_norag.jsonl  --b $O/gen/base8b_norag.jsonl
  py judge pairwise --a $O/gen/dpo8b_norag.jsonl  --b $O/gen/sft8b_norag.jsonl
  py judge pairwise --a $O/gen/dpo8b_rag_rw.jsonl --b $O/gen/sft8b_rag_rw.jsonl
  for n in base8b sft8b dpo8b; do for v in norag rag_rw; do   # over-refusal on legal questions
    py judge refusal --pred $O/gen/${n}_$v.jsonl; done; done
  py e2e_report --name e2e_dpo8b --direct dpo8b_rag_rw --safety_direct safety_dpo8b ;;
stats)       # McNemar / permutation / sign tests with Holm correction for every comparison
  py stats ;;
audit_sample)   # 100 answers for human labelling (fill column 5 of the CSV with 1 / 0)
  py judge_audit sample ;;
audit_cross)    # second judge (Qwen3-32B, same prompt) on six generation runs
  py judge_audit cross --model $T32 --tag qwen3-32b ;;
audit_score)    # human vs GPT-4o-mini vs Qwen3-32B: agreement, kappa, ranking under each judge
  py judge_audit score ;;
*) sed -n 2,8p "$0"; exit 1 ;;
esac

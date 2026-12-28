"""One model for intent and rewrite vs two separate calls (P1).

Joint: one prompt returns {"意图", "改写问题", "关键词"}. Separate: p0's intent prompt, then p0's rewrite prompt.
Both use the same model so the comparison isolates the prompt design.

Measures
  * intent accuracy / macro-F1 / invalid on intent_2k (joint prompt; the separate numbers come from p0.intent_eval)
  * JSON failures of the joint output, and missing rewrites on rows it labels 法律类
  * latency: 100 legal questions one at a time; joint = 1 call, separate = intent call + rewrite call
  * rewrites of the 495 test questions, written as a p0.retrieval query file so the downstream RRF@20 recall
    can be compared with the separate rewrite of the same model (ret_rw_<tag>)

    python -m experiments.p1.intent_joint --model Qwen/Qwen3-1.7B --tag qwen3-1.7b
Outputs: $P0_OUT/metrics/p1_intent_joint__<tag>.json, $P0_OUT/rewrite/p1_q_joint_<tag>.jsonl
"""
from __future__ import annotations

import argparse
import random
import statistics
import time
from typing import Dict, List, Tuple

from ..p0.common import INTENT_2K, OUT, ROOT, fill, load_prompt, load_test_set, parse_json_obj, read_json, \
    write_json, write_jsonl
from ..p0.intent_eval import LABELS, parse as parse_label, scores
from ..p0.vllm_gen import Generator

PROMPT = ROOT / "prompts" / "p1" / "intent_rewrite_joint.txt"
MAX_TOKENS = 256


def parse_joint(text: str) -> Tuple[str, str, List[str], bool]:
    """-> (label, rewrite, keywords, json_ok). Falls back to a label found in raw text when JSON is broken."""
    obj = parse_json_obj(text)
    if not isinstance(obj, dict):
        return parse_label(text), "", [], False
    lab = obj.get("意图") if obj.get("意图") in LABELS else parse_label(str(obj.get("意图", "")))
    rw = (obj.get("改写问题") or "").strip() if isinstance(obj.get("改写问题"), str) else ""
    kw = [k.strip() for k in (obj.get("关键词") or []) if isinstance(k, str) and k.strip()]
    return lab, rw, kw, True


def timed(gen: Generator, prompt: str, max_tokens: int) -> Tuple[float, str]:
    t0 = time.perf_counter()
    out = gen([prompt], temperature=0.0, max_tokens=max_tokens)[0][0]
    return (time.perf_counter() - t0) * 1000, out


def pct(xs: List[float]) -> Dict[str, float]:
    xs = sorted(xs)
    return {"n": len(xs), "p50": round(statistics.median(xs), 1), "p95": round(xs[int(0.95 * len(xs)) - 1], 1),
            "mean": round(statistics.mean(xs), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--latency_n", type=int, default=100)
    a = ap.parse_args()
    joint_tpl = PROMPT.read_text(encoding="utf-8")
    intent_tpl, rewrite_tpl = load_prompt("intent_infer.txt"), load_prompt("rewrite_v2.txt")
    gen = Generator(a.model, max_model_len=4096)

    # 1) intent_2k with the joint prompt
    rows = read_json(INTENT_2K)
    outs = gen([fill(joint_tpl, query=r["问题"].strip()) for r in rows], temperature=0.0, max_tokens=MAX_TOKENS)
    parsed = [parse_joint(o[0]) for o in outs]
    gold = [r["类型"] for r in rows]
    pred = [p[0] for p in parsed]
    legal_pred = [p for p in parsed if p[0] == "法律类"]
    m: Dict = {"model": a.model, "prompt": PROMPT.name, "n_all": len(rows), "intent_all": scores(gold, pred),
               "json_fail": sum(not p[3] for p in parsed),
               "json_fail_rate": round(sum(not p[3] for p in parsed) / len(parsed), 4),
               "legal_pred_n": len(legal_pred),
               "legal_pred_missing_rewrite": sum(not p[1] for p in legal_pred)}

    # 2) test-set rewrites from the joint prompt -> retrieval query file
    qs = load_test_set()
    t_outs = gen([fill(joint_tpl, query=q["query"]) for q in qs], temperature=0.0, max_tokens=MAX_TOKENS)
    qrows, fallback, non_legal = [], 0, 0
    for q, o in zip(qs, t_outs):
        lab, rw, kw, _ = parse_joint(o[0])
        non_legal += lab != "法律类"
        fallback += not rw
        qrows.append({"id": q["id"], "query": q["query"], "dense_query": rw or q["query"],
                      "rerank_query": rw or q["query"], "bm25_query": " ".join(kw) if kw else (rw or q["query"]),
                      "intent": lab, "raw": o[0]})
    qfile = OUT / "rewrite" / f"p1_q_joint_{a.tag}.jsonl"
    write_jsonl(qfile, qrows)
    m["testset"] = {"n": len(qs), "labelled_non_legal": non_legal, "rewrite_fallback_to_original": fallback,
                    "query_file": str(qfile.relative_to(ROOT)) if qfile.is_relative_to(ROOT) else str(qfile)}

    # 3) latency on legal questions, one request at a time (5 warm-ups each)
    legal = [r["问题"].strip() for r in rows if r["类型"] == "法律类"]
    sample = random.Random(42).sample(legal, a.latency_n + 5)
    lj, ls = [], []
    for i, q in enumerate(sample):
        tj, _ = timed(gen, fill(joint_tpl, query=q), MAX_TOKENS)
        ti, _ = timed(gen, fill(intent_tpl, 问题=q), 8)
        tr, _ = timed(gen, fill(rewrite_tpl, query=q), MAX_TOKENS)
        if i >= 5:
            lj.append(tj); ls.append(ti + tr)
    m["latency_ms"] = {"joint": pct(lj), "separate": pct(ls)}
    m["latency_setup"] = "vLLM offline, one request at a time, greedy; separate = intent (max 8) + rewrite (max 256)"
    write_json(OUT / "metrics" / f"p1_intent_joint__{a.tag}.json", m)
    print(m)


if __name__ == "__main__":
    main()

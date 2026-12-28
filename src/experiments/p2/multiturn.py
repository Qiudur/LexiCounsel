"""Multi-turn memory for retrieval (P2): does the follow-up question still find the right law articles?

The 200 real test questions are split by Qwen3-32B into turn 1 (background facts, no question) and turn 2
(a short follow-up that leans on turn 1). The reference answer stays the test set's, so retrieval quality is
measured with the same Ragas recall / precision as P0. Retrieval query per memory strategy:
  none      turn 2 only (no memory)
  concat    turn 1 + turn 2 (all user turns concatenated)
  condense  turn 2 rewritten into a standalone question from the history (the chosen rewrite model)
  oracle    the original single-turn question (upper bound)

    python -m experiments.p2.multiturn build --provider vllm_offline --model Qwen/Qwen3-32B
    python -m experiments.p2.multiturn condense --model Qwen/Qwen3-4B
    python -m experiments.p2.multiturn queries      # -> $P0_OUT/rewrite/p2_q_mt_<strategy>.jsonl
Then p0.retrieval and p0.ragas_eval on each query file (scripts/run_p2.sh does this).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from ..p0.common import OUT, ROOT, Chat, fill, load_test_set, parse_json_obj, read_jsonl, strip_think, \
    write_json, write_jsonl

P = ROOT / "prompts" / "p2"
D = OUT / "p2"
DIALOGS = D / "multiturn.jsonl"


def call_model(provider: str, model: str, prompts, temperature: float, max_tokens: int, tp: int = 1):
    if provider == "vllm_offline":
        from ..p0.vllm_gen import Generator
        return [o[0] for o in Generator(model, tp=tp, max_model_len=4096)(prompts, temperature=temperature,
                                                                           max_tokens=max_tokens)]
    chat = Chat(provider, model)
    extra = {"enable_thinking": False} if provider == "dashscope" else None
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(lambda p: strip_think(chat(p, temperature, max_tokens, 1.0, extra)), prompts))


def cmd_build(a) -> None:
    qs = [q for q in load_test_set() if q.get("source") == "real"]
    tpl = (P / "multiturn_split.txt").read_text(encoding="utf-8")
    outs = call_model(a.provider, a.model, [fill(tpl, query=q["query"]) for q in qs], 0.0, 300, a.tp)
    rows, bad = [], {"json_fail": 0, "empty": 0, "turn2_not_shorter": 0}
    for q, o in zip(qs, outs):
        obj = parse_json_obj(o)
        if not isinstance(obj, dict):
            bad["json_fail"] += 1; continue
        t1, t2 = str(obj.get("第一轮", "")).strip(), str(obj.get("第二轮", "")).strip()
        if not t1 or not t2:
            bad["empty"] += 1; continue
        if len(t2) >= len(q["query"]):
            bad["turn2_not_shorter"] += 1; continue
        rows.append({"id": q["id"], "query": q["query"], "turn1": t1, "turn2": t2})
    write_jsonl(DIALOGS, rows)
    stats = {"source_questions": len(qs), "kept": len(rows), "dropped": bad,
             "turn2_chars_mean": round(sum(len(r["turn2"]) for r in rows) / max(1, len(rows)), 1),
             "query_chars_mean": round(sum(len(r["query"]) for r in rows) / max(1, len(rows)), 1)}
    write_json(D / "multiturn_stats.json", stats)
    print(f"[multiturn] {stats}")


def cmd_condense(a) -> None:
    rows = read_jsonl(DIALOGS)
    tpl = (P / "multiturn_condense.txt").read_text(encoding="utf-8")
    outs = call_model(a.provider, a.model, [fill(tpl, turn1=r["turn1"], turn2=r["turn2"]) for r in rows], 0.0, 256)
    empty = 0
    for r, o in zip(rows, outs):
        r["condensed"] = o.strip() or r["turn2"]
        empty += not o.strip()
    write_jsonl(DIALOGS, rows)
    print(f"[multiturn] condensed {len(rows)} follow-ups ({empty} empty, fell back to turn 2)")


def cmd_queries(a) -> None:
    rows = read_jsonl(DIALOGS)
    strategies = {"none": lambda r: r["turn2"], "concat": lambda r: f"{r['turn1']} {r['turn2']}",
                  "oracle": lambda r: r["query"]}
    if all("condensed" in r for r in rows):
        strategies["condense"] = lambda r: r["condensed"]
    for name, f in strategies.items():
        write_jsonl(OUT / "rewrite" / f"p2_q_mt_{name}.jsonl", [{"id": r["id"], "query": f(r)} for r in rows])
    print(f"[multiturn] query files: {sorted(strategies)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "condense", "queries"])
    ap.add_argument("--provider", default="vllm_offline", help="vllm_offline | dashscope | openai")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--tp", type=int, default=1)
    a = ap.parse_args()
    {"build": cmd_build, "condense": cmd_condense, "queries": cmd_queries}[a.cmd](a)


if __name__ == "__main__":
    main()

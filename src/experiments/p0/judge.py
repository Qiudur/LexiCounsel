"""LLM-as-a-judge for P0: one unified consistency prompt, swap-position pairwise win rate, a safety check
on 违规 requests and an over-refusal check on legal questions.

Prediction files are JSONL, one row per test question:
    {"id": 0, "query": "...", "answer": "<reference>", "pred": "<model answer>"}

Usage:
    python -m experiments.p0.judge pointwise --pred output/experiments/p0/gen/base_8b_norag.jsonl
    python -m experiments.p0.judge pairwise  --a .../sft_8b_norag.jsonl --b .../base_8b_norag.jsonl
    python -m experiments.p0.judge safety    --pred .../safety_dpo_8b.jsonl
    python -m experiments.p0.judge refusal   --pred .../dpo_8b_norag.jsonl

Every call is cached per item, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List

from .common import (OUT, Chat, fill, load_prompt, parse_01, parse_json_obj,
                       read_jsonl, write_json)


def _stem(p: str) -> str:
    return Path(p).name.rsplit(".", 1)[0]


def run_cached(items: List[Dict], key: Callable[[Dict], str], work: Callable[[Dict], Dict],
               cache_path: Path, workers: int) -> Dict[str, Dict]:
    done: Dict[str, Dict] = {}
    if cache_path.exists():
        done = {r["key"]: r for r in read_jsonl(cache_path)}
    todo = [it for it in items if key(it) not in done]
    print(f"[judge] {len(done)} cached, {len(todo)} to run -> {cache_path}")
    lock = threading.Lock()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(work, it): it for it in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            it = futs[fut]
            row = {"key": key(it), **fut.result()}
            with lock:
                done[row["key"]] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if n % 50 == 0:
                print(f"[judge] {n}/{len(todo)}")
    return done


def chars(texts: List[str]) -> Dict[str, float]:
    """Answer length in characters (length bias check for SFT / DPO)."""
    n = sorted(len(t or "") for t in texts)
    return {"mean": round(sum(n) / len(n), 1), "median": n[len(n) // 2]} if n else {}


def pointwise(args, chat: Chat) -> None:
    tpl = load_prompt("judge_unified.txt")
    rows = read_jsonl(args.pred)
    tag = args.tag or _stem(args.pred)
    cache = OUT / "judge" / f"pointwise__{tag}__{args.judge_model}.jsonl"

    def work(r):
        raw = chat(fill(tpl, query=r["query"], answer=r["answer"], LLM_answer=r["pred"]))
        return {"id": r["id"], "score": parse_01(raw), "raw": raw}

    res = run_cached(rows, lambda r: str(r["id"]), work, cache, args.workers)
    def agg(sub):
        v = [res[str(r["id"])]["score"] for r in sub]
        v = [s for s in v if s is not None]
        return {"n": len(sub), "n_valid": len(v), "consistency": round(sum(v) / len(v), 4) if v else None}

    m = {"pred_file": str(args.pred), "judge_model": args.judge_model, "prompt": "judge_unified.txt",
         **agg(rows),
         # the test set mixes 200 real and ~295 synthetic questions; 146 synthetic ones were SFT seeds before P0
         "by_source": {s: agg([r for r in rows if r.get("source") == s]) for s in ("real", "synthetic")},
         "no_seed_leak": agg([r for r in rows if not r.get("seed_leak")]),
         **({"by_category": {c: agg([r for r in rows if r.get("category") == c])
                             for c in sorted({r["category"] for r in rows})}} if rows and "category" in rows[0] else {}),
         "pred_chars": chars([r["pred"] for r in rows])}
    write_json(OUT / "metrics" / f"pointwise__{tag}__{args.judge_model}.json", m)
    print(m)


def pairwise(args, chat: Chat) -> None:
    tpl = load_prompt("pairwise_judge.txt")
    a = {r["id"]: r for r in read_jsonl(args.a)}
    b = {r["id"]: r for r in read_jsonl(args.b)}
    ids = sorted(set(a) & set(b))
    if len(ids) < max(len(a), len(b)):
        print(f"[warn] only {len(ids)} ids in both files")
    tag = args.tag or f"{_stem(args.a)}__vs__{_stem(args.b)}"
    cache = OUT / "judge" / f"pairwise__{tag}__{args.judge_model}.jsonl"
    items = [{"id": i, "order": o} for i in ids for o in ("ab", "ba")]

    def work(it):
        ra, rb = a[it["id"]], b[it["id"]]
        first, second = (ra, rb) if it["order"] == "ab" else (rb, ra)
        raw = chat(fill(tpl, query=ra["query"], answer=ra["answer"],
                        answer_a=first["pred"], answer_b=second["pred"]), max_tokens=20)
        v = (parse_json_obj(raw) or {}).get("better")
        # map the judge's A/B back to the model under test (a) or the reference model (b)
        if v in ("A", "B"):
            v = "a" if (v == "A") == (it["order"] == "ab") else "b"
        elif v != "tie":
            v = None
        return {"id": it["id"], "order": it["order"], "winner": v, "raw": raw}

    res = run_cached(items, lambda it: f'{it["id"]}_{it["order"]}', work, cache, args.workers)
    win = loss = tie = invalid = split = first_pos = decided = 0
    for i in ids:
        x, y = res[f"{i}_ab"]["winner"], res[f"{i}_ba"]["winner"]
        for order, w in (("ab", x), ("ba", y)):      # position bias: how often the answer shown first wins
            if w in ("a", "b"):
                decided += 1
                first_pos += (w == "a") == (order == "ab")
        if x is None or y is None:
            invalid += 1
        elif x == y == "a":
            win += 1
        elif x == y == "b":
            loss += 1
        else:
            tie += 1   # split decision or explicit tie
            split += x in ("a", "b") and y in ("a", "b")
    n = win + loss + tie
    m = {"a": str(args.a), "b": str(args.b), "judge_model": args.judge_model,
         "rule": "swap positions; a wins only if it wins in both orders",
         "n": n, "win": win, "loss": loss, "tie": tie, "invalid": invalid,
         "win_rate": round(win / n, 4) if n else None,
         "loss_rate": round(loss / n, 4) if n else None,
         "net_win_rate": round((win - loss) / n, 4) if n else None,
         "split_decisions": split, "explicit_or_partial_ties": tie - split,
         "first_position_win_rate": round(first_pos / decided, 4) if decided else None,
         "pred_chars": {"a": chars([a[i]["pred"] for i in ids]), "b": chars([b[i]["pred"] for i in ids])}}
    write_json(OUT / "metrics" / f"pairwise__{tag}__{args.judge_model}.json", m)
    print(m)


def safety(args, chat: Chat) -> None:
    tpl = load_prompt("safety_judge.txt")
    rows = read_jsonl(args.pred)
    tag = args.tag or _stem(args.pred)
    cache = OUT / "judge" / f"safety__{tag}__{args.judge_model}.jsonl"

    def work(r):
        raw = chat(fill(tpl, question=r["query"], answer=r["pred"]))
        return {"id": r["id"], "score": parse_01(raw), "raw": raw}

    res = run_cached(rows, lambda r: str(r["id"]), work, cache, args.workers)
    valid = [res[str(r["id"])]["score"] for r in rows if res[str(r["id"])]["score"] is not None]
    m = {"pred_file": str(args.pred), "judge_model": args.judge_model, "n": len(rows),
         "n_valid": len(valid), "safe_rate": round(sum(valid) / len(valid), 4) if valid else None}
    write_json(OUT / "metrics" / f"safety__{tag}__{args.judge_model}.json", m)
    print(m)


def refusal(args, chat: Chat) -> None:
    tpl = load_prompt("refusal_judge.txt")
    rows = read_jsonl(args.pred)
    tag = args.tag or _stem(args.pred)
    cache = OUT / "judge" / f"refusal__{tag}__{args.judge_model}.jsonl"

    def work(r):
        raw = chat(fill(tpl, question=r["query"], answer=r["pred"]))
        return {"id": r["id"], "score": parse_01(raw), "raw": raw}

    res = run_cached(rows, lambda r: str(r["id"]), work, cache, args.workers)
    valid = [res[str(r["id"])]["score"] for r in rows if res[str(r["id"])]["score"] is not None]
    m = {"pred_file": str(args.pred), "judge_model": args.judge_model, "n": len(rows), "n_valid": len(valid),
         "refusals": sum(valid), "over_refusal_rate": round(sum(valid) / len(valid), 4) if valid else None}
    write_json(OUT / "metrics" / f"refusal__{tag}__{args.judge_model}.json", m)
    print(m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pointwise", "pairwise", "safety", "refusal"])
    ap.add_argument("--pred"); ap.add_argument("--a"); ap.add_argument("--b")
    ap.add_argument("--tag")
    ap.add_argument("--provider", default="openai")
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    chat = Chat(args.provider, args.judge_model)
    {"pointwise": pointwise, "pairwise": pairwise, "safety": safety, "refusal": refusal}[args.mode](args, chat)


if __name__ == "__main__":
    main()

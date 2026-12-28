"""Retrieval quality on the full test set: Ragas context recall / context precision with an explicit judge.

Why not call `ragas.evaluate` again: the exp2 runs never passed a judge LLM (the library default was used),
each run covered a different 10-200 question subset, and Ragas re-judges the same (question, chunk) pair
for every configuration. This module implements the two Ragas 0.1 metrics with the same definitions,
a fixed judge model (default gpt-4o-mini, temperature 0) and a cache, so the ~15 retrieval configurations
share their per-chunk verdicts. `p0.ragas_crosscheck` compares it with the ragas library on a subset.

Definitions (reference = the test set's reference answer):
  context_precision@K = sum_k (precision@k * v_k) / (sum_k v_k)   v_k = 1 if chunk k is useful for the reference
  context_recall      = (# reference sentences attributable to the retrieved chunks) / (# reference sentences)

    python -m experiments.p0.ragas_eval --retrieval $P0_OUT/retrieval/ret_orig.jsonl --field rrf --k 20 --name orig_rrf20
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean
from typing import Dict, List

from .common import CHUNKS, OUT, Chat, load_test_set, parse_json_obj, read_jsonl, write_json, write_jsonl

PRECISION_PROMPT = """给定一个法律问题、它的参考答案和一段检索到的资料，判断这段资料对于得出参考答案是否有用。

【问题】
{q}

【参考答案】
{a}

【资料】
{c}

有用输出 1，没用输出 0。只输出 JSON：{{"verdict": 1}} 或 {{"verdict": 0}}"""

RECALL_PROMPT = """给定检索到的资料和一个参考答案。把参考答案拆成若干个句子，逐句判断该句的内容能否由检索资料支持：能支持记 1，不能记 0。

【问题】
{q}

【检索资料】
{c}

【参考答案】
{a}

只输出 JSON：{{"classifications": [{{"statement": "<句子>", "attributed": 1}}, ...]}}"""


class Cache:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        self.d: Dict[str, dict] = {}
        if path.exists():
            self.d = {r["key"]: r for r in read_jsonl(path)}
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def put(self, row: dict) -> None:
        with self.lock:
            self.d[row["key"]] = row
            self.f.write(json.dumps(row, ensure_ascii=False) + "\n"); self.f.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", required=True)
    ap.add_argument("--field", default="rerank", help="bm25 | dense | union | rrf | rerank")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--name", required=True)
    ap.add_argument("--metrics", default="recall,precision")
    ap.add_argument("--provider", default="openai")
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="first N questions only (cross-checks)")
    a = ap.parse_args()

    chat = Chat(a.provider, a.judge_model)
    chunks = {c["chunk_id"]: c for c in read_jsonl(CHUNKS)}
    test = {t["id"]: t for t in load_test_set()}
    ret = read_jsonl(a.retrieval)[: a.limit] if a.limit else read_jsonl(a.retrieval)
    ctx = {r["id"]: r[a.field][: a.k] for r in ret}
    text = lambda cid: f"《{chunks[cid]['title']}》{chunks[cid]['text'].strip()}"[:1500]
    want = set(a.metrics.split(","))
    pc = Cache(OUT / "ragas" / f"precision_cache__{a.judge_model}.jsonl")
    rc = Cache(OUT / "ragas" / f"recall_cache__{a.judge_model}.jsonl")

    jobs = []
    if "precision" in want:
        for qid, ids in ctx.items():
            for cid in ids:
                key = f"{qid}|{cid}"
                if key not in pc.d:
                    jobs.append(("p", key, qid, [cid]))
    if "recall" in want:
        for qid, ids in ctx.items():
            key = f"{qid}|" + ",".join(sorted(ids))
            if key not in rc.d:
                jobs.append(("r", key, qid, ids))
    print(f"[ragas] {a.name}: {len(ret)} questions, {len(jobs)} judge calls to make")

    def work(job):
        kind, key, qid, ids = job
        t = test[qid]
        if kind == "p":
            raw = chat(PRECISION_PROMPT.format(q=t["query"], a=t["answer"], c=text(ids[0])), max_tokens=20)
            v = (parse_json_obj(raw) or {}).get("verdict")
            return pc, {"key": key, "verdict": int(v) if v in (0, 1, "0", "1") else None}
        c = "\n\n".join(f"[{i}] {text(x)}" for i, x in enumerate(ids, 1))
        raw = chat(RECALL_PROMPT.format(q=t["query"], a=t["answer"], c=c), max_tokens=600)
        cls = (parse_json_obj(raw) or {}).get("classifications")
        ok = isinstance(cls, list) and cls and all(isinstance(x, dict) and x.get("attributed") in (0, 1, "0", "1") for x in cls)
        return rc, {"key": key, "n": len(cls) if ok else None,
                    "attributed": sum(int(x["attributed"]) for x in cls) if ok else None}

    with ThreadPoolExecutor(a.workers) as ex:
        for n, f in enumerate(as_completed([ex.submit(work, j) for j in jobs]), 1):
            cache, row = f.result()
            cache.put(row)
            if n % 500 == 0:
                print(f"[ragas] {n}/{len(jobs)}")

    per_q: List[dict] = []
    for qid, ids in ctx.items():
        row = {"id": qid, "source": test[qid].get("source")}
        if "precision" in want:
            v = [pc.d[f"{qid}|{c}"]["verdict"] for c in ids]
            if None not in v and ids:
                hits, s = 0, 0.0
                for k, vk in enumerate(v, 1):
                    hits += vk
                    s += (hits / k) * vk
                row["precision"] = s / hits if hits else 0.0
        if "recall" in want:
            r = rc.d[f"{qid}|" + ",".join(sorted(ids))]
            if r["n"]:
                row["recall"] = r["attributed"] / r["n"]
        per_q.append(row)

    def agg(rows):
        out = {"n": len(rows)}
        for m in ("recall", "precision"):
            vals = [r[m] for r in rows if m in r]
            if vals:
                out[m] = round(mean(vals), 4)
                out[f"{m}_n_valid"] = len(vals)
        return out

    m = {"name": a.name, "retrieval": str(a.retrieval), "field": a.field, "k": a.k,
         "judge_model": a.judge_model, "definition": "ragas 0.1 context_recall / context_precision (with reference)",
         **agg(per_q),
         "by_source": {s: agg([r for r in per_q if r["source"] == s]) for s in ("real", "synthetic")}}
    write_json(OUT / "metrics" / f"ragas__{a.name}__{a.judge_model}.json", m)
    write_jsonl(OUT / "ragas" / f"perq__{a.name}__{a.judge_model}.jsonl", per_q)   # for p0.stats (paired tests)
    print(m)


if __name__ == "__main__":
    main()

"""Intent routing: accuracy / macro-F1 on intent_2k and single-request latency, one model per call.

    python -m experiments.p0.intent_eval --model Qwen/Qwen3-1.7B --tag qwen3-1.7b
Accuracy is reported on all 2,000 rows and on the unique questions (the file has 69 duplicate rows).
Latency: 100 questions sent one at a time after 5 warm-up calls (vLLM, greedy, max 8 new tokens).
Output: $P0_OUT/metrics/intent__<tag>.json
"""
from __future__ import annotations

import argparse
import random
import statistics
import time

from .common import INTENT_2K, OUT, fill, load_prompt, read_json, write_json
from .vllm_gen import Generator

LABELS = ("法律类", "违规类", "闲聊类")


def parse(text: str) -> str:
    return next((l for l in LABELS if l in text), "invalid")


def scores(gold, pred):
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    f1s = {}
    for l in LABELS:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s[l] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {"accuracy": round(acc, 4), "macro_f1": round(sum(f1s.values()) / 3, 4),
            "f1": {k: round(v, 4) for k, v in f1s.items()}, "invalid": pred.count("invalid")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--latency_n", type=int, default=100)
    a = ap.parse_args()
    rows = read_json(INTENT_2K)
    tpl = load_prompt("intent_infer.txt")
    prompts = [fill(tpl, 问题=r["问题"].strip()) for r in rows]
    gold = [r["类型"] for r in rows]
    gen = Generator(a.model, max_model_len=2048)
    pred = [parse(o[0]) for o in gen(prompts, temperature=0.0, max_tokens=8)]
    seen, gu, pu = set(), [], []
    for r, g, p in zip(rows, gold, pred):
        q = r["问题"].strip()
        if q not in seen:
            seen.add(q); gu.append(g); pu.append(p)

    sample = random.Random(42).sample(prompts, a.latency_n + 5)
    lat = []
    for i, p in enumerate(sample):
        t0 = time.perf_counter()
        gen([p], temperature=0.0, max_tokens=8)
        if i >= 5:
            lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    m = {"model": a.model, "n_all": len(rows), "all": scores(gold, pred), "n_unique": len(gu),
         "unique": scores(gu, pu),
         "latency_ms": {"n": len(lat), "p50": round(statistics.median(lat), 1),
                        "p95": round(lat[int(0.95 * len(lat)) - 1], 1), "mean": round(statistics.mean(lat), 1)},
         "latency_setup": "vLLM offline, one request at a time, greedy, max_tokens 8; GPU type in run log"}
    write_json(OUT / "metrics" / f"intent__{a.tag}.json", m)
    print(m)


if __name__ == "__main__":
    main()

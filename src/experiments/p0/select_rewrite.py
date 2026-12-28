"""Pick the rewrite model by downstream retrieval, not by eye.

Rule (design v2, section 4): the smallest model whose RRF Top-20 context recall is within 0.01 of the best.
Reads $P0_OUT/metrics/ragas__rw_<tag>_rrf20__<judge>.json for each tag, writes
$P0_OUT/rewrite/chosen.json and copies that model's queries to q_rewrite_chosen.jsonl.

    python -m experiments.p0.select_rewrite --tags qwen3-0.6b,qwen3-1.7b,qwen3-4b,qwen3-8b
"""
from __future__ import annotations

import argparse
import shutil

from .common import OUT, read_json, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="qwen3-0.6b,qwen3-1.7b,qwen3-4b,qwen3-8b", help="smallest first")
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    ap.add_argument("--tolerance", type=float, default=0.01)
    a = ap.parse_args()
    tags = a.tags.split(",")
    res = {}
    for t in tags:
        m = read_json(OUT / "metrics" / f"ragas__rw_{t}_rrf20__{a.judge_model}.json")
        res[t] = {"recall": m["recall"], "precision": m.get("precision")}
    orig = OUT / "metrics" / f"ragas__orig_rrf20__{a.judge_model}.json"
    best = max(v["recall"] for v in res.values())
    chosen = next(t for t in tags if res[t]["recall"] >= best - a.tolerance)
    out = {"rule": f"smallest model with RRF@20 recall >= best - {a.tolerance}", "candidates": res,
           "no_rewrite": read_json(orig)["recall"] if orig.exists() else None, "chosen": chosen}
    write_json(OUT / "rewrite" / "chosen.json", out)
    shutil.copy(OUT / "rewrite" / f"q_rewrite_{chosen}.jsonl", OUT / "rewrite" / "q_rewrite_chosen.jsonl")
    print(out)


if __name__ == "__main__":
    main()

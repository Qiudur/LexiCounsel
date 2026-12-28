"""Score-weighted fusion of the BM25 and dense routes, as an alternative to RRF (P1).

For each query, BM25 scores and cosine scores of the two Top-10 lists are min-max normalised within the
query; a chunk missing from one list scores 0 on that route. Fused score = alpha * BM25 + (1 - alpha) * dense,
so alpha is the BM25 weight. Top-K (default 10) by fused score is written as field "wsum_<alpha>".

Why Top-10 and not Top-20: the two Top-10 lists have at most 20 distinct chunks, so any fusion that keeps 20
keeps the same set as RRF Top-20 (and as the plain union); recall could not differ. Compare fused Top-10
against RRF Top-10 from the same candidates instead.

    python -m experiments.p1.fusion --retrieval $P0_OUT/retrieval/ret_orig.jsonl \
        --out $P0_OUT/retrieval/p1_ret_orig_wsum.jsonl --alphas 0.3 0.5 0.7
Needs a retrieval file written by p0.retrieval with "bm25_scores" / "dense_scores".
"""
from __future__ import annotations

import argparse
from typing import Dict, List

from ..p0.common import read_jsonl, write_jsonl


def minmax(ids: List[str], scores: List[float]) -> Dict[str, float]:
    if not ids:
        return {}
    lo, hi = min(scores), max(scores)
    return {i: (s - lo) / (hi - lo) if hi > lo else 1.0 for i, s in zip(ids, scores)}


def wsum(row: Dict, alpha: float, k: int) -> List[str]:
    b = minmax(row["bm25"], row["bm25_scores"])
    d = minmax(row["dense"], row["dense_scores"])
    fused = {i: alpha * b.get(i, 0.0) + (1 - alpha) * d.get(i, 0.0) for i in set(b) | set(d)}
    # ties (e.g. scores stored at 4 decimals) keep the better original rank, BM25 first on equal rank
    rank = {}
    for pos, i in enumerate(row["bm25"]):
        rank.setdefault(i, (pos, 0))
    for pos, i in enumerate(row["dense"]):
        rank[i] = min(rank.get(i, (pos, 1)), (pos, 1))
    return [i for i, _ in sorted(fused.items(), key=lambda kv: (-round(kv[1], 9), rank[kv[0]]))[:k]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    rows = read_jsonl(a.retrieval)
    if "bm25_scores" not in rows[0]:
        raise SystemExit(f"{a.retrieval} has no scores: re-run p0.retrieval with the current code")
    for r in rows:
        for al in a.alphas:
            r[f"wsum_{al:g}"] = wsum(r, al, a.k)
    write_jsonl(a.out, rows)
    print(f"[fusion] alphas {a.alphas} -> {a.out}")


if __name__ == "__main__":
    main()

"""Portable hybrid retrieval: BM25 + BGE-large -> RRF -> bge-reranker. No Elasticsearch needed.

Reproduces the exp2 Elasticsearch setup in plain Python so the same code runs on a Mac and on a rented GPU:
  * BM25 follows Lucene's formula (k1=1.2, b=0.75) with Elasticsearch's `standard` analyzer behaviour on
    Chinese text: every CJK character is one token, latin/digit runs are lower-cased words.
  * Dense search is exact cosine over normalised BGE-large-zh-v1.5 embeddings of the chunk text
    (ES used approximate HNSW kNN; exact search returns the same or better neighbours).
  * RRF with k=60 over BM25 Top-10 and dense Top-10, keep Top-20, then cross-encoder rerank.

Input queries (JSONL): {"id", "query", "bm25_query"?, "dense_query"?, "rerank_query"?, "hyde_query"?}
Missing fields fall back to "query", so the same script runs the no-rewrite baseline.
If "hyde_query" is present (P1 HyDE), it is embedded as a third route (dense Top-10) and joins the RRF.
Raw BM25 / cosine scores are kept so P1 can try score-weighted fusion without re-running retrieval.

Usage:
    python -m experiments.p0.retrieval --queries q.jsonl --out retrieval.jsonl [--device cuda] [--no_rerank]
"""
from __future__ import annotations

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .common import CHUNKS, OUT, read_jsonl, write_jsonl

TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]|[A-Za-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def load_chunks() -> List[Dict]:
    return [c for c in read_jsonl(CHUNKS) if (c.get("text") or "").strip()]


class BM25:
    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(texts)
        post: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.dl = np.zeros(self.n, dtype=np.float32)
        for i, t in enumerate(texts):
            c = Counter(tokenize(t))
            self.dl[i] = sum(c.values())
            for term, tf in c.items():
                post[term].append((i, tf))
        self.avgdl = float(self.dl.mean())
        self.norm = k1 * (1 - b + b * self.dl / self.avgdl)
        self.post = {t: (np.array([d for d, _ in p], dtype=np.int32), np.array([f for _, f in p], dtype=np.float32))
                     for t, p in post.items()}

    def search(self, query: str, k: int) -> List[Tuple[int, float]]:
        scores = np.zeros(self.n, dtype=np.float32)
        for term, qtf in Counter(tokenize(query)).items():   # ES `match` = OR over query terms
            if term not in self.post:
                continue
            docs, tf = self.post[term]
            idf = math.log(1 + (self.n - len(docs) + 0.5) / (len(docs) + 0.5))
            scores[docs] += qtf * idf * tf * (self.k1 + 1) / (tf + self.norm[docs])
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


class Dense:
    def __init__(self, texts: Sequence[str], model_id: str, device: str, cache: Path, batch_size: int = 64,
                 query_prompt_name: str = ""):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_id, device=device)
        self.query_prompt_name = query_prompt_name or None   # Qwen3-Embedding: "query"
        if cache.exists():
            self.emb = np.load(cache)
            assert self.emb.shape[0] == len(texts), "embedding cache does not match chunks.jsonl"
        else:
            self.emb = self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                         show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.emb)

    def search_many(self, queries: List[str], k: int) -> List[List[Tuple[int, float]]]:
        q = self.model.encode(queries, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                              prompt_name=self.query_prompt_name)
        sims = q @ self.emb.T
        out = []
        for row in sims:
            top = np.argpartition(-row, k)[:k]
            top = top[np.argsort(-row[top])]
            out.append([(int(i), float(row[i])) for i in top])
        return out


def rrf(lists: List[List[int]], k_final: int, rrf_k: int = 60) -> List[Tuple[int, float]]:
    s: Dict[int, float] = defaultdict(float)
    for lst in lists:
        for rank, d in enumerate(lst, start=1):
            s[d] += 1.0 / (rrf_k + rank)
    return sorted(s.items(), key=lambda kv: -kv[1])[:k_final]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--embed_model", default="BAAI/bge-large-zh-v1.5")
    ap.add_argument("--rerank_model", default="BAAI/bge-reranker-large")
    ap.add_argument("--emb_cache", help="default: $P0_OUT/cache/<embed model>_chunk_emb.npy")
    ap.add_argument("--query_prompt_name", default="", help='"query" for Qwen/Qwen3-Embedding-0.6B')
    ap.add_argument("--rerank_batch", type=int, default=32)
    ap.add_argument("--bm25_topk", type=int, default=10)
    ap.add_argument("--dense_topk", type=int, default=10, help="use 20 with --no_bm25 to keep 20 rerank candidates")
    ap.add_argument("--rrf_topk", type=int, default=20)
    ap.add_argument("--rerank_topk", type=int, default=10, help="kept after rerank; generation slices Top-3/5/10")
    ap.add_argument("--no_dense", action="store_true", help="BM25 only (for checking BM25 against exp2)")
    ap.add_argument("--no_bm25", action="store_true", help="ablation: dense route only, then rerank")
    ap.add_argument("--no_rerank", action="store_true")
    args = ap.parse_args()

    chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    qs = read_jsonl(args.queries)
    print(f"[retrieval] {len(chunks)} chunks, {len(qs)} queries")

    bm25 = BM25(texts)
    bm = [[] if args.no_bm25 else bm25.search(q.get("bm25_query") or q["query"], args.bm25_topk) for q in qs]
    dn = [[] for _ in qs]
    hy = [[] for _ in qs]
    if not args.no_dense:
        cache = Path(args.emb_cache) if args.emb_cache else \
            OUT / "cache" / (args.embed_model.replace("/", "__") + "_chunk_emb.npy")
        dense = Dense(texts, args.embed_model, args.device, cache, query_prompt_name=args.query_prompt_name)
        dn = dense.search_many([q.get("dense_query") or q["query"] for q in qs], args.dense_topk)
        if any(q.get("hyde_query") for q in qs):
            hy = dense.search_many([q.get("hyde_query") or q.get("dense_query") or q["query"] for q in qs],
                                   args.dense_topk)

    reranker = None
    if not args.no_rerank and not args.no_dense:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(args.rerank_model, device=args.device, max_length=512)

    rows = []
    for q, b, d, h in zip(qs, bm, dn, hy):
        fused = rrf([lst for lst in ([i for i, _ in b], [i for i, _ in d], [i for i, _ in h]) if lst], args.rrf_topk)
        row = {"id": q["id"], "query": q["query"],
               "bm25": [chunks[i]["chunk_id"] for i, _ in b],
               "dense": [chunks[i]["chunk_id"] for i, _ in d],
               "bm25_scores": [round(s, 4) for _, s in b],
               "dense_scores": [round(s, 4) for _, s in d],
               "rrf": [chunks[i]["chunk_id"] for i, _ in fused],
               # exp2 "TOP10+TOP10": concatenate BM25 then dense, drop exact duplicates
               "union": list(dict.fromkeys([chunks[i]["chunk_id"] for i, _ in b] + [chunks[i]["chunk_id"] for i, _ in d]))}
        if h:
            row["hyde"] = [chunks[i]["chunk_id"] for i, _ in h]
        if reranker is not None:
            rq = q.get("rerank_query") or q.get("dense_query") or q["query"]
            cand = [i for i, _ in fused]
            sc = reranker.predict([(rq, texts[i]) for i in cand], batch_size=args.rerank_batch, show_progress_bar=False)
            order = sorted(zip(cand, sc), key=lambda x: -x[1])[:args.rerank_topk]
            row["rerank"] = [chunks[i]["chunk_id"] for i, _ in order]
            row["rerank_scores"] = [round(float(s), 4) for _, s in order]
        rows.append(row)
    write_jsonl(args.out, rows)
    print(f"[retrieval] wrote {args.out}")


if __name__ == "__main__":
    main()

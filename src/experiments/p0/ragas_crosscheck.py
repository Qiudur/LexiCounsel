"""Check p0.ragas_eval against the ragas library itself on the same questions and judge.

Needs: pip install "ragas==0.1.21" langchain-openai datasets   (the 0.1 API exp2 used)

    python -m experiments.p0.ragas_eval --retrieval R --field rrf --k 20 --name xcheck --limit 50
    python -m experiments.p0.ragas_crosscheck --retrieval R --field rrf --k 20 --limit 50 --ours $P0_OUT/metrics/ragas__xcheck__gpt-4o-mini.json
"""
from __future__ import annotations

import argparse

from .common import CHUNKS, OUT, load_test_set, read_json, read_jsonl, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", required=True)
    ap.add_argument("--field", default="rrf")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    ap.add_argument("--ours", required=True, help="metrics json written by p0.ragas_eval on the same subset")
    a = ap.parse_args()
    from datasets import Dataset
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from ragas.metrics import context_precision, context_recall

    chunks = {c["chunk_id"]: c for c in read_jsonl(CHUNKS)}
    test = {t["id"]: t for t in load_test_set()}
    ret = read_jsonl(a.retrieval)[: a.limit]
    ds = Dataset.from_dict({
        "question": [test[r["id"]]["query"] for r in ret],
        "contexts": [[f"《{chunks[c]['title']}》{chunks[c]['text'].strip()}"[:1500] for c in r[a.field][: a.k]] for r in ret],
        "ground_truth": [test[r["id"]]["answer"] for r in ret],
        "answer": [test[r["id"]]["answer"] for r in ret],
    })
    res = evaluate(ds, metrics=[context_recall, context_precision],
                   llm=ChatOpenAI(model=a.judge_model, temperature=0))
    lib = {k: round(float(v), 4) for k, v in res.items()} if hasattr(res, "items") else dict(res)
    ours = read_json(a.ours)
    out = {"n": len(ret), "judge_model": a.judge_model, "ragas_library": lib,
           "p0_ragas_eval": {"context_recall": ours.get("recall"), "context_precision": ours.get("precision")}}
    write_json(OUT / "metrics" / f"ragas_crosscheck__{a.field}{a.k}_n{len(ret)}.json", out)
    print(out)


if __name__ == "__main__":
    main()

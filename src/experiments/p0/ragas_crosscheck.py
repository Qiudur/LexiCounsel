"""Check p0.ragas_eval against the ragas library itself on the same questions and judge.

Run it with `bash scripts/run_p0.sh ragas_check`, which scores the first 50 questions with p0.ragas_eval and then
calls this module from a separate virtual environment (requirements/ragas_check.txt): ragas 0.1 (the API exp2 used)
pins old langchain versions that should not be mixed with vLLM / LLaMA-Factory.

    python -m experiments.p0.ragas_crosscheck --retrieval R --field rrf --k 20 --limit 50 --ours $P0_OUT/metrics/ragas__xcheck__gpt-4o-mini.json
"""
from __future__ import annotations

import argparse
import math

from .common import CHUNKS, OUT, load_test_set, read_json, read_jsonl, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", required=True)
    ap.add_argument("--field", default="rrf")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    ap.add_argument("--ours", required=True, help="metrics json written by p0.ragas_eval on the same subset")
    ap.add_argument("--tolerance", type=float, default=0.05)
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
    ours = read_json(a.ours)
    if ours.get("n") != len(ret):
        raise SystemExit(f"{a.ours} covers {ours.get('n')} questions, expected {len(ret)}")
    lib, mine, valid = {}, {}, {}
    for m, key in (("context_recall", "recall"), ("context_precision", "precision")):
        v = [float(x) for x in res.to_pandas()[m]]
        v = [x for x in v if not math.isnan(x)]       # ragas gives NaN when a judge reply cannot be parsed
        lib[m], mine[m], valid[m] = (round(sum(v) / len(v), 4) if v else None), ours.get(key), len(v)
    diff = {m: round(abs(lib[m] - mine[m]), 4) if None not in (lib[m], mine[m]) else None for m in lib}
    out = {"n": len(ret), "judge_model": a.judge_model, "ragas_library": lib, "ragas_library_n_valid": valid,
           "p0_ragas_eval": mine, "abs_diff": diff, "tolerance": a.tolerance,
           "within_tolerance": all(d is not None and d <= a.tolerance for d in diff.values())}
    write_json(OUT / "metrics" / f"ragas_crosscheck__{a.field}{a.k}_n{len(ret)}.json", out)
    print(out)


if __name__ == "__main__":
    main()

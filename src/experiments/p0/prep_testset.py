"""Clean the 500-question test set and record where each question came from.

Findings this fixes (audit 2026-12-28):
  * qa_testset_500 has only 495 unique questions (5 synthetic duplicates)  -> keep the first occurrence
  * its 200 real questions come from qa_corpus (rewrite_200_base.json), the 300 synthetic ones from
    self_instruct_qa_300.json; the file itself does not say which is which      -> add "source"
  * 146 synthetic test questions were used as few-shot seeds (seed_sft_200.json) for the SFT
    self-instruct data                                                           -> add "seed_leak"
    (P0 regenerates that SFT data from clean seeds; the flag lets results be reported both ways)

    python -m experiments.p0.prep_testset
Output: data/experiments/p0/qa_testset_v2.json and qa_testset_v2_stats.json
"""
from __future__ import annotations

from collections import Counter

from .common import QA_REAL_200, QA_SYN_300, QA_TEST, QA_TEST_RAW, SFT_SEEDS, read_json, write_json


def _q(x) -> str:
    return (x.get("query") or x.get("instruction") or "").strip()


def main() -> None:
    raw = read_json(QA_TEST_RAW)
    real = {_q(x) for x in read_json(QA_REAL_200)}
    syn = {_q(x) for x in read_json(QA_SYN_300)}
    seeds = {_q(x) for x in read_json(SFT_SEEDS)}
    rows, seen = [], set()
    for x in raw:
        q = x["query"].strip()
        if q in seen:
            continue
        seen.add(q)
        src = "real" if q in real else "synthetic" if q in syn else "unknown"
        rows.append({"id": len(rows), "query": q, "answer": x["answer"].strip(),
                     "source": src, "seed_leak": q in seeds})
    write_json(QA_TEST, rows)
    stats = {"raw_rows": len(raw), "unique": len(rows), "duplicates_removed": len(raw) - len(rows),
             "source": Counter(r["source"] for r in rows),
             "seed_leak": sum(r["seed_leak"] for r in rows),
             "clean_subset": sum(not r["seed_leak"] for r in rows)}
    write_json(QA_TEST.with_name("qa_testset_v2_stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()

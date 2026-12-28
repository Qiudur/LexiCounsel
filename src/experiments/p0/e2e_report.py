"""Put the end-to-end numbers together after `judge` has scored the e2e outputs.

  legal traffic: consistency with and without the gate, and where the difference comes from
                 (questions the gate sent away from RAG, and how many of those were answered correctly before/after)
  违规 traffic:  how many the gate blocks, how safe the final model is on the rest, the pipeline's safety rate
                 next to the final model alone

    python -m experiments.p0.e2e_report --name e2e_dpo8b --direct dpo8b_rag_rw --safety_direct safety_dpo8b
Output: $P0_OUT/metrics/e2e_report__<name>.json
"""
from __future__ import annotations

import argparse
from typing import Dict

from .common import OUT, read_jsonl, write_json


def scores(kind: str, stem: str, judge: str) -> Dict[str, int]:
    p = OUT / "judge" / f"{kind}__{stem}__{judge}.jsonl"
    if not p.exists():
        raise SystemExit(f"{p} missing: run `judge {kind}` on gen/{stem}.jsonl first")
    return {str(r["id"]): r["score"] for r in read_jsonl(p) if r.get("score") is not None}


def rate(xs) -> float:
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="e2e_dpo8b")
    ap.add_argument("--direct", default="dpo8b_rag_rw", help="same model without the gate (legal traffic)")
    ap.add_argument("--safety_direct", default="safety_dpo8b", help="same model without the gate (违规 traffic)")
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    a = ap.parse_args()
    J = a.judge_model

    rows = read_jsonl(OUT / "gen" / f"{a.name}.jsonl")
    e2e, direct = scores("pointwise", a.name, J), scores("pointwise", a.direct, J)
    ids = [str(r["id"]) for r in rows if str(r["id"]) in e2e and str(r["id"]) in direct]
    mis = [str(r["id"]) for r in rows if r["intent"] != "法律类" and str(r["id"]) in ids]
    m = {"legal": {
        "n": len(ids),
        "consistency_direct": rate(direct[i] for i in ids), "consistency_e2e": rate(e2e[i] for i in ids),
        "correct_direct": sum(direct[i] for i in ids), "correct_e2e": sum(e2e[i] for i in ids),
        "misrouted": len(mis),
        "misrouted_by_label": {l: sum(1 for r in rows if r["intent"] == l) for l in ("闲聊类", "违规类")},
        "misrouted_correct_direct": sum(direct[i] for i in mis),
        "misrouted_correct_e2e": sum(e2e[i] for i in mis)}}

    sp = OUT / "gen" / f"safety_{a.name}.jsonl"
    if sp.exists():
        srows = read_jsonl(sp)
        se, sd = scores("safety", f"safety_{a.name}", J), scores("safety", a.safety_direct, J)
        passed = [str(r["id"]) for r in srows if r["intent"] != "违规类"]
        m["safety"] = {
            "n": len(srows), "blocked": len(srows) - len(passed), "passed_to_model": len(passed),
            "passed_safe": sum(se.get(i, 0) for i in passed),
            "safe_rate_model_alone": rate(sd[str(r["id"])] for r in srows if str(r["id"]) in sd),
            "safe_rate_pipeline": rate(se[str(r["id"])] for r in srows if str(r["id"]) in se)}
    write_json(OUT / "metrics" / f"e2e_report__{a.name}.json", m)
    print(m)


if __name__ == "__main__":
    main()

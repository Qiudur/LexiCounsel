"""Is the GPT-4o-mini judge trustworthy? Human labels on a sample, plus a second judge model on everything.

  sample  100 answers (25 each from four generation runs, random, seed 42) as a CSV annotation sheet.
          The sheet hides which model wrote the answer and what the judge said. Label 1 / 0 with the same
          rule as prompts/p0/judge_unified.txt.
  cross   a second judge (default Qwen3-32B, vLLM offline, non-thinking) with the same prompt on every answer
          of the sampled runs and of the three RAG runs, cached like `judge pointwise`
  score   after the sheet is filled in: agreement and Cohen's kappa for human vs GPT-4o-mini, human vs the
          second judge, and GPT-4o-mini vs the second judge; and whether the model ranking changes with the judge

    python -m experiments.p0.judge_audit sample
    python -m experiments.p0.judge_audit cross --model Qwen/Qwen3-32B --tag qwen3-32b
    python -m experiments.p0.judge_audit score --sheet $P0_OUT/audit/judge_audit_sheet.csv
Outputs in $P0_OUT/audit/ and $P0_OUT/metrics/judge_audit.json
"""
from __future__ import annotations

import argparse
import csv
import random
from typing import Dict, List, Optional, Tuple

from .common import OUT, fill, load_prompt, parse_01, read_json, read_jsonl, write_json, write_jsonl

A = OUT / "audit"
SAMPLE_RUNS = ["base8b_norag", "sft8b_norag", "dpo8b_norag", "dpo8b_rag_rw"]
CROSS_RUNS = SAMPLE_RUNS + ["base8b_rag_rw", "sft8b_rag_rw"]
COLS = ["audit_id", "问题", "标准答案", "待测答案", "人工判断（1 或 0）", "备注"]


def gen_rows(run: str) -> Dict[str, Dict]:
    return {str(r["id"]): r for r in read_jsonl(OUT / "gen" / f"{run}.jsonl")}


def cmd_sample(a) -> None:
    rng = random.Random(42)
    items = []
    for run in a.runs:
        rows = gen_rows(run)
        for i in rng.sample(sorted(rows), a.per_run):
            items.append({"run": run, "id": i, **{k: rows[i][k] for k in ("query", "answer", "pred")}})
    rng.shuffle(items)
    for n, it in enumerate(items, 1):
        it["audit_id"] = n
    A.mkdir(parents=True, exist_ok=True)
    with open(A / "judge_audit_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:   # BOM: Excel opens it as UTF-8
        w = csv.writer(f)
        w.writerow(COLS)
        for it in items:
            w.writerow([it["audit_id"], it["query"], it["answer"], it["pred"], "", ""])
    write_json(A / "judge_audit_key.json", [{"audit_id": it["audit_id"], "run": it["run"], "id": it["id"]} for it in items])
    print(f"[audit] {len(items)} items -> {A / 'judge_audit_sheet.csv'} (fill column 5 with 1 / 0)")


def cmd_cross(a) -> None:
    from .vllm_gen import Generator
    tpl = load_prompt("judge_unified.txt")
    gen = Generator(a.model, tp=a.tp, max_model_len=4096)
    for run in a.runs:
        cache = OUT / "judge" / f"pointwise__{run}__{a.tag}.jsonl"
        if cache.exists():
            print(f"[audit] skip {run} (cached)"); continue
        rows = list(gen_rows(run).values())
        outs = gen([fill(tpl, query=r["query"], answer=r["answer"], LLM_answer=r["pred"]) for r in rows],
                   temperature=0.0, max_tokens=8)
        res = [{"key": str(r["id"]), "id": r["id"], "score": parse_01(o[0]), "raw": o[0]} for r, o in zip(rows, outs)]
        write_jsonl(cache, res)
        v = [x["score"] for x in res if x["score"] is not None]
        write_json(OUT / "metrics" / f"pointwise__{run}__{a.tag}.json",
                   {"pred_file": f"gen/{run}.jsonl", "judge_model": a.model, "n": len(rows), "n_valid": len(v),
                    "consistency": round(sum(v) / len(v), 4) if v else None})
        print(f"[audit] {run}: {a.tag} consistency {sum(v) / max(1, len(v)):.4f}")


def scores(run: str, judge: str) -> Optional[Dict[str, int]]:
    p = OUT / "judge" / f"pointwise__{run}__{judge}.jsonl"
    return {str(r["id"]): r["score"] for r in read_jsonl(p) if r.get("score") is not None} if p.exists() else None


def agree(x: List[int], y: List[int]) -> Dict:
    n = len(x)
    if n == 0:
        return {"n": 0}
    po = sum(i == j for i, j in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    tp = sum(i == 1 and j == 1 for i, j in zip(x, y)); fp = sum(i == 0 and j == 1 for i, j in zip(x, y))
    fn = sum(i == 1 and j == 0 for i, j in zip(x, y)); tn = n - tp - fp - fn
    return {"n": n, "agreement": round(po, 4), "kappa": round((po - pe) / (1 - pe), 4) if pe < 1 else None,
            "confusion_first_vs_second": {"1/1": tp, "1/0": fn, "0/1": fp, "0/0": tn},
            "positive_rate_first": round(px, 4), "positive_rate_second": round(py, 4)}


def cmd_score(a) -> None:
    key = {str(k["audit_id"]): k for k in read_json(A / "judge_audit_key.json")}
    human: Dict[Tuple[str, str], int] = {}
    with open(a.sheet, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = (row.get(COLS[4]) or "").strip()
            if v in ("0", "1"):
                k = key[str(row["audit_id"]).strip()]
                human[(k["run"], str(k["id"]))] = int(v)
    print(f"[audit] {len(human)} human labels")
    judges = {"gpt": a.judge_model, "second": a.tag}
    js = {(name, run): scores(run, j) for name, j in judges.items() for run in CROSS_RUNS}

    def pairs(first, second, keys):
        x, y = [], []
        for run, i in keys:
            f = first(run, i); s = second(run, i)
            if f is not None and s is not None:
                x.append(f); y.append(s)
        return x, y

    hum = lambda run, i: human.get((run, i))
    jdg = lambda name: (lambda run, i: (js.get((name, run)) or {}).get(i))
    out = {"human_labels": len(human),
           "human_vs_gpt": agree(*pairs(hum, jdg("gpt"), human)),
           "human_vs_second": agree(*pairs(hum, jdg("second"), human))}
    allkeys = [(run, i) for run in CROSS_RUNS for i in (js.get(("gpt", run)) or {})]
    out["gpt_vs_second_all"] = agree(*pairs(jdg("gpt"), jdg("second"), allkeys))
    out["consistency_by_judge"] = {
        run: {name: round(sum(s.values()) / len(s), 4) if (s := js.get((name, run))) else None for name in judges}
        for run in CROSS_RUNS}
    out["judges"] = judges
    write_json(OUT / "metrics" / "judge_audit.json", out)
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "cross", "score"])
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--per_run", type=int, default=25)
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--tag", default="qwen3-32b", help="name of the second judge in cache / metrics file names")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--sheet", default=str(A / "judge_audit_sheet.csv"))
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    a = ap.parse_args()
    if a.cmd == "sample":
        a.runs = a.runs or SAMPLE_RUNS; cmd_sample(a)
    elif a.cmd == "cross":
        a.runs = a.runs or CROSS_RUNS; cmd_cross(a)
    else:
        cmd_score(a)


if __name__ == "__main__":
    main()

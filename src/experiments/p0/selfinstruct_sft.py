"""Regenerate the 1,000 self-instruct SFT examples from seeds that contain no test questions.

The original run drew 4-shot seeds from seed_sft_200.json, 146 of whose 190 rows are synthetic test
questions. Here the seed pool is: the seed rows that are not test questions (44) plus 150 lawzhidao
best-answer QAs that are not test questions. Teacher: Qwen3-32B, temperature 0.8, top_p 0.9, same prompt.

    python -m experiments.p0.selfinstruct_sft --provider vllm_offline --model Qwen/Qwen3-32B
Output: data/experiments/p0/self_instruct_v2.json (near-duplicates of test questions are removed
later by p0.prep_sft, together with the rest of the SFT data).
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from .common import (LAWZHIDAO, ROOT, SFT_SEEDS, Chat, load_prompt, load_test_set, parse_json_obj,
                     read_json, strip_think, write_json)

OUT = ROOT / "data" / "experiments" / "p0" / "self_instruct_v2.json"


def seed_pool(n_lawzhidao: int = 150, seed: int = 42):
    test = {t["query"] for t in load_test_set()}
    pool = []
    for x in read_json(SFT_SEEDS):
        q = (x.get("query") or x.get("instruction") or "").strip()
        a = (x.get("answer") or x.get("output") or "").strip()
        if q and a and q not in test:
            pool.append({"instruction": q, "input": "", "output": a})
    lz = [x for x in read_json(LAWZHIDAO)
          if x["instruction"].strip() not in test and 30 <= len(x["output"]) <= 400]
    random.Random(seed).shuffle(lz)
    pool += [{"instruction": x["instruction"].strip(), "input": "", "output": x["output"].strip()}
             for x in lz[:n_lawzhidao]]
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="vllm_offline", help="vllm_offline | dashscope")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--oversample", type=float, default=1.4)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    pool = seed_pool()
    tpl = load_prompt("self_instruct_sft.txt")
    rng = random.Random(42)
    prompts = [tpl.replace("<<<SEED_EXAMPLES_JSON>>>",
                           json.dumps(rng.sample(pool, 4), ensure_ascii=False, indent=2))
               for _ in range(int(a.n * a.oversample))]
    if a.provider == "vllm_offline":
        from .vllm_gen import Generator
        gen = Generator(a.model, tp=a.tp, max_model_len=4096)
        outs = [o[0] for o in gen(prompts, temperature=0.8, top_p=0.9, max_tokens=768)]
    else:
        chat = Chat(a.provider, a.model)
        extra = {"enable_thinking": False} if a.provider == "dashscope" else None
        with ThreadPoolExecutor(a.workers) as ex:
            outs = list(ex.map(lambda p: strip_think(chat(p, 0.8, 768, 0.9, extra)), prompts))
    test = {t["query"] for t in load_test_set()}
    seeds = {s["instruction"] for s in pool}
    rows, seen = [], set()
    rejected = {"json_fail": 0, "too_short": 0, "duplicate": 0, "in_test": 0, "in_seeds": 0}
    for o in outs:
        obj = parse_json_obj(o)
        if not isinstance(obj, dict):
            rejected["json_fail"] += 1
            continue
        ins, out = str(obj.get("instruction", "")).strip(), str(obj.get("output", "")).strip()
        reason = ("too_short" if len(ins) < 8 or len(out) < 15 else "duplicate" if ins in seen
                  else "in_test" if ins in test else "in_seeds" if ins in seeds else None)
        if reason:
            rejected[reason] += 1
            continue
        seen.add(ins)
        rows.append({"instruction": ins, "input": "", "output": out})
    passed = len(rows)
    rows = rows[: a.n]
    write_json(OUT, rows)
    stats = {"seed_pool": len(pool), "seed_pool_in_test": sum(s["instruction"] in test for s in pool),
             "generated": len(outs), "rejected": rejected, "rejected_total": sum(rejected.values()),
             "passed_filters": passed, "kept": len(rows),
             "output_chars_mean": round(sum(len(x["output"]) for x in rows) / max(1, len(rows)), 1)}
    write_json(OUT.with_name(OUT.stem + "_stats.json"), stats)
    print(f"[selfinstruct] {stats} -> {OUT}")


if __name__ == "__main__":
    main()

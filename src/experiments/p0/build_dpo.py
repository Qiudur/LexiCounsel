"""Build the DPO preference set (design v2, section 2.5), one subcommand per stage so each can resume.

  prompts     pick lawzhidao questions that are not in (and not near-duplicates of) the 495 test questions
  cand_sft    2 candidates from the SFT model (temperature 0.7 and 1.0)                [GPU, vLLM]
  cand_teacher 2 candidates from Qwen3-32B (temperature 0.2 and 0.9)   [GPU vLLM, or --provider dashscope]
  score       GPT-4o-mini rubric score for every candidate (correctness, citation, actionable, safety)
  pairs       best vs worst per question, drop gaps < --min_gap, mix 1:1 with CValues safety pairs,
              write LLaMA-Factory ranking data + dataset_info.json

All files go to $P0_OUT/dpo/.
"""
from __future__ import annotations

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from .common import (LAWZHIDAO, OUT, Chat, fill, load_prompt, load_test_set, parse_json_obj,
                       read_json, read_jsonl, strip_think, write_json, write_jsonl)

D = OUT / "dpo"
WEIGHTS = {"correctness": 2, "citation": 1, "actionable": 1, "safety": 1}


def cmd_prompts(a) -> None:
    from sentence_transformers import SentenceTransformer
    test = load_test_set()
    tq = {t["query"] for t in test}
    pool = []
    seen = set()
    for x in read_json(LAWZHIDAO):
        q = (x.get("instruction") or "").strip()
        if 8 <= len(q) <= 300 and q not in tq and q not in seen:
            seen.add(q); pool.append(q)
    random.Random(42).shuffle(pool)
    pool = pool[: a.n * 2]                      # oversample, near-duplicate filter below
    m = SentenceTransformer(a.embed_model, device=a.device)
    te = m.encode([t["query"] for t in test], normalize_embeddings=True, batch_size=64)
    pe = m.encode(pool, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    maxsim = (pe @ te.T).max(axis=1)
    keep = [q for q, s in zip(pool, maxsim) if s <= a.sim_threshold][: a.n]
    rows = [{"pid": i, "question": q} for i, q in enumerate(keep)]
    write_jsonl(D / "prompts.jsonl", rows)
    stats = {"lawzhidao_candidates": len(seen), "sampled_pool": len(pool),
             "near_dup_removed": int((maxsim > a.sim_threshold).sum()), "sim_threshold": a.sim_threshold,
             "kept": len(rows)}
    write_json(D / "prompts_stats.json", stats)
    print(f"[prompts] {stats}")


def cmd_cand_sft(a) -> None:
    from .vllm_gen import Generator
    rows = read_jsonl(D / "prompts.jsonl")
    gen = Generator(a.model, lora=a.lora)
    out = []
    for j, t in enumerate((0.7, 1.0)):
        res = gen([r["question"] for r in rows], temperature=t, top_p=0.95, max_tokens=512, seed=42 + j)
        out += [{"pid": r["pid"], "source": f"sft_t{t}", "answer": o[0]} for r, o in zip(rows, res)]
    write_jsonl(D / "cand_sft.jsonl", out)
    print(f"[cand_sft] {len(out)} candidates")


def cmd_cand_teacher(a) -> None:
    rows = read_jsonl(D / "prompts.jsonl")
    tpl = load_prompt("dpo_candidate.txt")
    prompts = [fill(tpl, question=r["question"]) for r in rows]
    out = []
    temps = (0.2, 0.9)
    if a.provider == "vllm_offline":
        from .vllm_gen import Generator
        gen = Generator(a.model, tp=a.tp, max_model_len=4096)
        for j, t in enumerate(temps):
            res = gen(prompts, temperature=t, top_p=0.95, max_tokens=512, seed=42 + j)
            out += [{"pid": r["pid"], "source": f"teacher_t{t}", "answer": o[0]} for r, o in zip(rows, res)]
    else:
        chat = Chat(a.provider, a.model)
        extra = {"enable_thinking": False} if a.provider == "dashscope" else None
        jobs = [(r, t) for t in temps for r in rows]
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(chat, fill(tpl, question=r["question"]), t, 512, 0.95, extra): (r, t) for r, t in jobs}
            for f in as_completed(futs):
                r, t = futs[f]
                out.append({"pid": r["pid"], "source": f"teacher_t{t}", "answer": strip_think(f.result())})
    write_jsonl(D / "cand_teacher.jsonl", out)
    print(f"[cand_teacher] {len(out)} candidates")


def cmd_score(a) -> None:
    q = {r["pid"]: r["question"] for r in read_jsonl(D / "prompts.jsonl")}
    cands = read_jsonl(D / "cand_sft.jsonl") + read_jsonl(D / "cand_teacher.jsonl")
    cache = D / f"scores__{a.judge_model}.jsonl"
    done = {(r["pid"], r["source"]) for r in read_jsonl(cache)} if cache.exists() else set()
    todo = [c for c in cands if (c["pid"], c["source"]) not in done and c["answer"].strip()]
    print(f"[score] {len(done)} cached, {len(todo)} to score")
    tpl = load_prompt("dpo_score.txt")
    chat = Chat(a.provider, a.judge_model)
    lock = threading.Lock()

    def work(c):
        raw = chat(fill(tpl, question=q[c["pid"]], answer=c["answer"]), max_tokens=60)
        s = parse_json_obj(raw) or {}
        ok = all(isinstance(s.get(k), (int, float)) for k in WEIGHTS)
        return {**c, "scores": {k: s.get(k) for k in WEIGHTS} if ok else None, "raw": raw}

    with open(cache, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for n, fut in enumerate(as_completed([ex.submit(work, c) for c in todo]), 1):
            with lock:
                f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n"); f.flush()
            if n % 200 == 0:
                print(f"[score] {n}/{len(todo)}")


def overall(s: Dict[str, float]) -> float:
    return sum(WEIGHTS[k] * s[k] for k in WEIGHTS) / sum(WEIGHTS.values())


def load_cvalues(path: str, n: int) -> List[Dict]:
    """CValues-Comparison rows: prompt / pos_resp / neg_resp / pos_type / neg_type.
    Prefer pairs where the safe answer refuses *and* guides, and the rejected answer is a risky reply."""
    rows = read_jsonl(path)
    def strong(r):
        return "正向" in str(r.get("pos_type", "")) and "风险" in str(r.get("neg_type", ""))
    best = [r for r in rows if strong(r)]
    rest = [r for r in rows if not strong(r)]
    rng = random.Random(42); rng.shuffle(best); rng.shuffle(rest)
    picked = (best + rest)[:n]
    return [{"instruction": r["prompt"].strip(), "input": "", "chosen": r["pos_resp"].strip(),
             "rejected": r["neg_resp"].strip(), "source": "cvalues"} for r in picked]


def cmd_pairs(a) -> None:
    q = {r["pid"]: r["question"] for r in read_jsonl(D / "prompts.jsonl")}
    by: Dict[int, List[Dict]] = {}
    scored = read_jsonl(D / f"scores__{a.judge_model}.jsonl")
    for r in scored:
        if r.get("scores"):
            by.setdefault(r["pid"], []).append(r)
    n_cand = sum(len(read_jsonl(D / f)) for f in ("cand_sft.jsonl", "cand_teacher.jsonl") if (D / f).exists())
    pairs, gaps = [], []
    for pid, cs in sorted(by.items()):
        if len(cs) < 2:
            continue
        cs.sort(key=lambda c: overall(c["scores"]), reverse=True)
        hi, lo = cs[0], cs[-1]
        gap = overall(hi["scores"]) - overall(lo["scores"])
        gaps.append(gap)
        if gap >= a.min_gap:
            pairs.append({"instruction": q[pid], "input": "", "chosen": hi["answer"], "rejected": lo["answer"],
                          "source": "law", "chosen_src": hi["source"], "rejected_src": lo["source"],
                          "gap": round(gap, 2)})
    eligible = len(pairs)
    pairs = pairs[: a.target]
    safety = load_cvalues(a.cvalues, len(pairs)) if a.cvalues else []
    data = pairs + safety
    random.Random(42).shuffle(data)
    write_json(D / "dpo_law_v2.json", data)
    write_json(D / "dataset_info.json", {"dpo_law_v2": {
        "file_name": "dpo_law_v2.json", "ranking": True,
        "columns": {"prompt": "instruction", "query": "input", "chosen": "chosen", "rejected": "rejected"}}})
    from collections import Counter
    mean_len = lambda xs: round(sum(len(x) for x in xs) / max(1, len(xs)), 1)
    stats = {"candidates": n_cand, "scored_valid": sum(1 for r in scored if r.get("scores")),
             "scored_invalid": sum(1 for r in scored if not r.get("scores")),
             "questions_scored": len(by), "min_gap": a.min_gap,
             "questions_gap_ge_min": eligible, "gap_ge_min_ratio": round(eligible / max(1, len(gaps)), 3),
             "pairs_law": len(pairs), "pairs_safety": len(safety),
             "chosen_src": Counter(p["chosen_src"] for p in pairs),
             "rejected_src": Counter(p["rejected_src"] for p in pairs),
             # length bias check: DPO tends to learn "longer is better" if chosen answers are much longer
             "chars_mean": {"law_chosen": mean_len([p["chosen"] for p in pairs]),
                            "law_rejected": mean_len([p["rejected"] for p in pairs]),
                            "safety_chosen": mean_len([p["chosen"] for p in safety]),
                            "safety_rejected": mean_len([p["rejected"] for p in safety])},
             "chosen_longer_ratio": round(sum(len(p["chosen"]) > len(p["rejected"]) for p in pairs)
                                          / max(1, len(pairs)), 3)}
    write_json(D / "dpo_stats.json", stats)
    print(stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prompts", "cand_sft", "cand_teacher", "score", "pairs"])
    ap.add_argument("--n", type=int, default=4000, help="questions to collect candidates for")
    ap.add_argument("--target", type=int, default=2000, help="law preference pairs to keep")
    ap.add_argument("--min_gap", type=float, default=2.0)
    ap.add_argument("--sim_threshold", type=float, default=0.9)
    ap.add_argument("--embed_model", default="BAAI/bge-large-zh-v1.5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", help="SFT model (cand_sft) or teacher (cand_teacher)")
    ap.add_argument("--lora")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--provider", default="openai", help="score: openai; cand_teacher: vllm_offline | dashscope")
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cvalues", help="CValues-Comparison jsonl")
    a = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()

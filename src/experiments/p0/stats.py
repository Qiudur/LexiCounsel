"""Significance for every comparison in the results document, from the caches the judges already wrote.

With 495 questions, one greedy run and a 0/1 judge, a difference of 0.010 is 5 questions. This module says which
differences can be told apart from noise:
  * answer-level 0/1 metrics (consistency, safety, over-refusal): exact McNemar test on the paired
    discordant counts, 95% Wilson interval for each rate and a paired-bootstrap interval for the difference
  * retrieval metrics (per-question Ragas recall / precision): paired sign-flip permutation test and
    paired-bootstrap interval for the mean difference
  * pairwise win rate: two-sided sign test on wins vs losses (ties dropped)
p-values are Holm-adjusted within each family: one family per metric type and study (P0 / P1 / P2 are separate
studies on different questions or settings), e.g. generation_p0, generation_p2, retrieval_p1.
Comparisons whose inputs do not exist yet (P1 / P2 not run) are skipped.

    python -m experiments.p0.stats [--judge_model gpt-4o-mini]
Outputs: $P0_OUT/metrics/significance.json and significance.md
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .common import OUT, read_json, read_jsonl, write_json

# (label, a, b): "a vs b", positive difference = a better
GENERATION = [
    ("RAG（8B 基座，改写后检索 vs 无 RAG）", "base8b_rag_rw", "base8b_norag"),
    ("RAG（4B 基座，改写后检索 vs 无 RAG）", "base4b_rag_rw", "base4b_norag"),
    ("改写（8B 基座，改写后检索 vs 原问题检索）", "base8b_rag_rw", "base8b_rag"),
    ("重排（完整 vs 去掉重排）", "base8b_rag_rw", "base8b_rag_rw_norerank"),
    ("BM25 路（完整 vs 去掉 BM25）", "base8b_rag_rw", "base8b_rag_rw_nobm25"),
    ("法条条数 Top-5 vs Top-3", "base8b_rag_rw", "base8b_rag_rw_ctx3"),
    ("法条条数 Top-5 vs Top-10", "base8b_rag_rw", "base8b_rag_rw_ctx10"),
    ("模型尺寸 8B vs 4B（改写后 RAG）", "base8b_rag_rw", "base4b_rag_rw"),
    ("SFT vs 基座（无 RAG）", "sft8b_norag", "base8b_norag"),
    ("SFT vs 基座（RAG）", "sft8b_rag_rw", "base8b_rag_rw"),
    ("DPO vs SFT（无 RAG）", "dpo8b_norag", "sft8b_norag"),
    ("DPO vs SFT（RAG）", "dpo8b_rag_rw", "sft8b_rag_rw"),
    ("意图网关（端到端 vs 直接 RAG）", "e2e_dpo8b", "dpo8b_rag_rw"),
    ("P2 RAG 格式 SFT vs SFT（RAG，均为 LoRA）", "p2_sftrag8b_rag_rw", "p2_sft8b_lora_rag_rw"),
    ("P2 RAG 格式 SFT vs SFT（无 RAG，均为 LoRA）", "p2_sftrag8b_norag", "p2_sft8b_lora_norag"),
    ("P2 联网 vs 不联网（域外 100 题）", "p2_web_ood_web", "p2_web_ood_noweb"),
]
SAFETY = [
    ("SFT vs 基座", "safety_sft8b", "safety_base8b"),
    ("DPO vs SFT", "safety_dpo8b", "safety_sft8b"),
    ("意图网关（端到端 vs 只用 DPO 模型）", "safety_e2e_dpo8b", "safety_dpo8b"),
]
REFUSAL = [   # a lower over-refusal rate is better; the difference is reported as a - b
    ("DPO vs SFT（无 RAG）", "dpo8b_norag", "sft8b_norag"),
    ("DPO vs SFT（RAG）", "dpo8b_rag_rw", "sft8b_rag_rw"),
    ("SFT vs 基座（无 RAG）", "sft8b_norag", "base8b_norag"),
]
RETRIEVAL = [   # ragas names (metrics/ragas__<name>__<judge>.json)
    ("改写 Qwen3-4B vs 不改写（RRF@20）", "rw_qwen3-4b_rrf20", "orig_rrf20"),
    ("改写 Qwen3-4B vs 1.7B（RRF@20）", "rw_qwen3-4b_rrf20", "rw_qwen3-1.7b_rrf20"),
    ("改写 Qwen3-8B vs 4B（RRF@20）", "rw_qwen3-8b_rrf20", "rw_qwen3-4b_rrf20"),
    ("BGE-large vs BGE-base（Top-10）", "orig_bge_large_10", "orig_bge_base_10"),
    ("BGE-large vs Qwen3-Embedding（Top-10）", "orig_bge_large_10", "orig_qwen3emb_10"),
    ("重排 large vs base（Top-10）", "orig_rerank_large_10", "orig_rerank_base_10"),
    ("改写后：完整 vs 去掉 BM25（重排 Top-5）", "rw_rerank_5", "rw_nobm25_rerank_5"),
    ("P1 加权融合 α=0.5 vs RRF（Top-10）", "p1_orig_wsum_0.5", "p1_orig_rrf10"),
    ("P1 HyDE 三路 vs 两路（RRF@20）", "p1_orig_hyde_rrf20", "orig_rrf20"),
    ("P1 重排 v2-m3 vs large（Top-10）", "p1_orig_rerank_m3_10", "orig_rerank_large_10"),
    ("P1 联合改写 vs 单独改写（1.7B，RRF@20）", "p1_joint_qwen3-1.7b_rrf20", "rw_qwen3-1.7b_rrf20"),
    ("P2 多轮：拼接历史 vs 不带记忆", "p2_mt_concat_rrf20", "p2_mt_none_rrf20"),
    ("P2 多轮：改写为独立问题 vs 拼接历史", "p2_mt_condense_rrf20", "p2_mt_concat_rrf20"),
    ("P2 多轮：原问题（上限） vs 改写为独立问题", "p2_mt_oracle_rrf20", "p2_mt_condense_rrf20"),
]
PAIRWISE = [
    ("SFT vs 基座（无 RAG）", "sft8b_norag__vs__base8b_norag"),
    ("DPO vs SFT（无 RAG）", "dpo8b_norag__vs__sft8b_norag"),
    ("DPO vs SFT（RAG）", "dpo8b_rag_rw__vs__sft8b_rag_rw"),
]
B = 10000
RNG = np.random.default_rng(42)


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test, p = 0.5 (McNemar exact / sign test)."""
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    p = 2 * sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n
    return min(1.0, p)


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def boot_ci(diff: np.ndarray) -> Tuple[float, float]:
    idx = RNG.integers(0, len(diff), size=(B, len(diff)))
    means = diff[idx].mean(axis=1)
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


def perm_p(diff: np.ndarray) -> float:
    obs = abs(diff.mean())
    signs = RNG.choice([-1.0, 1.0], size=(B, len(diff)))
    return float(((np.abs((signs * diff).mean(axis=1)) >= obs - 1e-12).sum() + 1) / (B + 1))


def judge_scores(kind: str, stem: str, judge: str) -> Optional[Dict[str, int]]:
    p = OUT / "judge" / f"{kind}__{stem}__{judge}.jsonl"
    if not p.exists():
        return None
    return {str(r["id"]): int(r["score"]) for r in read_jsonl(p) if r.get("score") is not None}


def binary(kind: str, label: str, a: str, b: str, judge: str) -> Optional[Dict]:
    sa, sb = judge_scores(kind, a, judge), judge_scores(kind, b, judge)
    if sa is None or sb is None:
        return None
    ids = sorted(set(sa) & set(sb))
    x = np.array([sa[i] for i in ids], dtype=float)
    y = np.array([sb[i] for i in ids], dtype=float)
    b_ = int(((x == 1) & (y == 0)).sum())    # a right, b wrong
    c_ = int(((x == 0) & (y == 1)).sum())
    return {"label": label, "a": a, "b": b, "n": len(ids),
            "k_a": int(x.sum()), "rate_a": round(float(x.mean()), 6), "ci_a": wilson(int(x.sum()), len(ids)),
            "k_b": int(y.sum()), "rate_b": round(float(y.mean()), 6), "ci_b": wilson(int(y.sum()), len(ids)),
            "diff": round(float(x.mean() - y.mean()), 6), "diff_ci": boot_ci(x - y),
            "a_only": b_, "b_only": c_, "test": "McNemar exact", "p": binom_two_sided(b_, b_ + c_)}


def perq(name: str, judge: str) -> Optional[Dict[str, Dict]]:
    p = OUT / "ragas" / f"perq__{name}__{judge}.jsonl"
    return {str(r["id"]): r for r in read_jsonl(p)} if p.exists() else None


def retrieval(label: str, a: str, b: str, judge: str) -> Optional[Dict]:
    ra, rb = perq(a, judge), perq(b, judge)
    if ra is None or rb is None:
        return None
    out = {"label": label, "a": a, "b": b}
    for m in ("recall", "precision"):
        ids = sorted(i for i in set(ra) & set(rb) if m in ra[i] and m in rb[i])
        if not ids:
            continue
        x = np.array([ra[i][m] for i in ids]); y = np.array([rb[i][m] for i in ids])
        out[m] = {"n": len(ids), "a": round(float(x.mean()), 6), "b": round(float(y.mean()), 6),
                  "diff": round(float((x - y).mean()), 6), "diff_ci": boot_ci(x - y),
                  "test": "paired permutation (10,000 sign flips)", "p": perm_p(x - y)}
    return out


def pairwise(label: str, tag: str, judge: str) -> Optional[Dict]:
    p = OUT / "metrics" / f"pairwise__{tag}__{judge}.json"
    if not p.exists():
        return None
    m = read_json(p)
    return {"label": label, "tag": tag, "win": m["win"], "loss": m["loss"], "tie": m["tie"],
            "win_rate": m["win_rate"], "net_win_rate": m["net_win_rate"],
            "test": "sign test (wins vs losses)", "p": binom_two_sided(m["win"], m["win"] + m["loss"])}


def holm(rows: List[Dict], key=lambda r: r["p"], set_key: str = "p_holm") -> None:
    order = sorted(range(len(rows)), key=lambda i: key(rows[i]))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * key(rows[i])))
        rows[i][set_key] = running


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def family(label: str, kind: str) -> str:
    return f"{kind}_{'p2' if label.startswith('P2') else 'p1' if label.startswith('P1') else 'p0'}"


def stars(p: float) -> str:
    return "显著（p<0.01）" if p < 0.01 else "显著（p<0.05）" if p < 0.05 else "不显著"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    a = ap.parse_args()
    J = a.judge_model
    res: Dict[str, List[Dict]] = {
        "generation": [r for r in (binary("pointwise", *c, J) for c in GENERATION) if r],
        "safety": [r for r in (binary("safety", *c, J) for c in SAFETY) if r],
        "refusal": [r for r in (binary("refusal", *c, J) for c in REFUSAL) if r],
        "retrieval": [r for r in (retrieval(*c, J) for c in RETRIEVAL) if r],
        "pairwise": [r for r in (pairwise(*c, J) for c in PAIRWISE) if r],
    }
    for kind in ("generation", "safety", "refusal", "pairwise"):
        for r in res[kind]:
            r["family"] = family(r["label"], kind)
        for fam in {r["family"] for r in res[kind]}:
            holm([r for r in res[kind] if r["family"] == fam])
    rec = [r for r in res["retrieval"] if "recall" in r]
    for r in rec:
        r["family"] = family(r["label"], "retrieval")
    for fam in {r["family"] for r in rec}:
        holm([r for r in rec if r["family"] == fam], key=lambda r: r["recall"]["p"], set_key="recall_p_holm")
    out = {"judge_model": J, "bootstrap": B, "holm_within_family": True, **res}
    write_json(OUT / "metrics" / "significance.json", out)

    md = ["## 显著性检验", "", f"裁判 {J}；差值为 a − b；p 值经 Holm 校正（同一族内：按指标类型和 P0 / P1 / P2 分族）。", ""]
    titles = {"generation": "一致性（McNemar）", "safety": "安全率（McNemar）", "refusal": "误拒率（McNemar，越低越好）"}
    for fam, title in titles.items():
        if res[fam]:
            md += [f"### {title}", "", "| 对比 | a | b | 差值 [95% CI] | 只有 a 对 / 只有 b 对 | p（Holm） | 结论 |", "|---|---|---|---|---|---|---|"]
            md += [f"| {r['label']} | {r['rate_a']:.3f} | {r['rate_b']:.3f} | {r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, "
                   f"{r['diff_ci'][1]:+.3f}] | {r['a_only']} / {r['b_only']} | {fmt_p(r['p_holm'])} | {stars(r['p_holm'])} |"
                   for r in res[fam]]
            md.append("")
    if rec:
        md += ["### 检索召回（配对置换检验）", "", "| 对比 | a | b | 差值 [95% CI] | p（Holm） | 结论 |", "|---|---|---|---|---|---|"]
        md += [f"| {r['label']} | {r['recall']['a']:.3f} | {r['recall']['b']:.3f} | {r['recall']['diff']:+.3f} "
               f"[{r['recall']['diff_ci'][0]:+.3f}, {r['recall']['diff_ci'][1]:+.3f}] | {fmt_p(r['recall_p_holm'])} | "
               f"{stars(r['recall_p_holm'])} |" for r in rec]
        md.append("")
    if res["pairwise"]:
        md += ["### 胜率（符号检验）", "", "| 对比 | 赢 / 输 / 平 | 净胜率 | p（Holm） | 结论 |", "|---|---|---|---|---|"]
        md += [f"| {r['label']} | {r['win']} / {r['loss']} / {r['tie']} | {r['net_win_rate']:+.3f} | {fmt_p(r['p_holm'])} | "
               f"{stars(r['p_holm'])} |" for r in res["pairwise"]]
    text = "\n".join(md) + "\n"
    Path(OUT / "metrics" / "significance.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

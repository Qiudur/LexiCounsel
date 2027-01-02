"""Collect the P1 metrics into Markdown tables (same layout as the expected-results document).

    python -m experiments.p1.report [--judge_model gpt-4o-mini]  -> prints, and writes $P0_OUT/metrics/p1_report.md
Rows whose metrics file is missing are shown as "未跑".
"""
from __future__ import annotations

import argparse
from typing import List, Optional

from ..p0.common import OUT, read_json


def load(name: str) -> Optional[dict]:
    p = OUT / "metrics" / name
    return read_json(p) if p.exists() else None


def f(x, nd: int = 3) -> str:
    return "未跑" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def table(header: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    ap.add_argument("--intent_tag", default="qwen3-1.7b")
    a = ap.parse_args()
    J = a.judge_model
    rg = lambda n: load(f"ragas__{n}__{J}.json") or {}
    parts = []

    m = rg("p1_orig_rrf10")
    rows = [["RRF（k=60）", "10", f(m.get("recall")), f(m.get("precision"))]]
    for al in ("0.3", "0.5", "0.7"):
        m = rg(f"p1_orig_wsum_{al}")
        rows.append([f"加权融合 α={al}（α 为 BM25 权重）", "10", f(m.get("recall")), f(m.get("precision"))])
    m = rg("orig_rrf20")
    rows.append(["RRF 两路（P0 基线）", "20", f(m.get("recall")), f(m.get("precision"))])
    m = rg("p1_orig_hyde_rrf20")
    rows.append(["RRF + HyDE 第三路", "20", f(m.get("recall")), f(m.get("precision"))])
    parts.append("### 融合方式（原问题；候选为 BM25 Top-10 + 向量 Top-10，HyDE 再加一路 Top-10）\n\n"
                 + table(["融合方式", "取前", "召回", "精度"], rows))

    rows = []
    for name, label in (("orig_rerank_base_10", "bge-reranker-base"), ("orig_rerank_large_10", "bge-reranker-large"),
                        ("p1_orig_rerank_m3_10", "bge-reranker-v2-m3")):
        m = rg(name); rows.append([label, "10", f(m.get("recall")), f(m.get("precision"))])
    parts.append("### 重排器（原问题，RRF Top-20 → Top-10）\n\n" + table(["重排器", "取前", "召回", "精度"], rows))

    t = a.intent_tag
    sep, joint = load(f"intent__{t}.json") or {}, load(f"p1_intent_joint__{t}.json") or {}
    rs, rj = rg(f"rw_{t}_rrf20"), rg(f"p1_joint_{t}_rrf20")
    lat = joint.get("latency_ms", {})
    rows = [["双模型：意图 + 单独改写", f(sep.get("all", {}).get("accuracy")), f(sep.get("all", {}).get("invalid")),
             "—", f(lat.get("separate", {}).get("p50"), 1), f(rs.get("recall"))],
            ["单模型：一次输出意图和改写", f(joint.get("intent_all", {}).get("accuracy")),
             f(joint.get("intent_all", {}).get("invalid")), f(joint.get("json_fail_rate")),
             f(lat.get("joint", {}).get("p50"), 1), f(rj.get("recall"))]]
    parts.append(f"### 意图 + 改写方案（{t}）\n\n" + table(
        ["方案", "意图准确率", "无效输出", "JSON 解析失败率", "延迟 p50（ms）", "RRF@20 召回"], rows))

    grid = load("p1_sft_grid.json") or {"points": {}, "chosen": None}
    rows = []
    for k, v in grid["points"].items():
        pw = load(f"pointwise__p1_sftgrid_{k}_norag__{J}.json") or {}
        rows.append([f(v["epochs"], 1), str(v["rank"]), f(v.get("final_eval_loss")), f(pw.get("consistency"))])
    parts.append("### SFT epoch × rank（按验证 loss 选型）\n\n" + table(["epoch", "rank", "验证 loss", "一致性（无 RAG）"], rows)
                 + f"\n\n选中：{grid.get('chosen') or '未跑'}")

    grid = load("p1_dpo_grid.json") or {"points": {}, "chosen": None}
    rows = []
    for k, v in grid["points"].items():
        # the (1 epoch, rank 8) point is the P0 DPO run, evaluated in P0 under its own names
        n, s = ("dpo8b_norag", "safety_dpo8b") if k == "e1_r8" else (f"p1_dpogrid_{k}_norag", f"safety_p1_dpogrid_{k}")
        pw, sf = load(f"pointwise__{n}__{J}.json") or {}, load(f"safety__{s}__{J}.json") or {}
        wr = load(f"pairwise__{n}__vs__sft8b_norag__{J}.json") or {}
        rows.append([f(v["epochs"], 1), str(v["rank"]), f(v.get("final_eval_loss")),
                     f(v.get("eval_rewards/accuracies")), f(v.get("eval_rewards/margins"), 2),
                     f(wr.get("net_win_rate")), f(pw.get("consistency")), f(sf.get("safe_rate")),
                     f((pw.get("pred_chars") or {}).get("mean"), 1)])
    parts.append("### DPO epoch × rank（只按验证 loss 选型，其余列只报告）\n\n" + table(
        ["epoch", "rank", "验证 loss", "偏好准确率", "reward margin", "净胜率 vs SFT", "一致性（无 RAG）", "安全率", "平均字数"], rows)
                 + f"\n\n选中：{grid.get('chosen') or '未跑'}")

    md = "## P1 结果汇总\n\n" + "\n\n".join(parts) + "\n"
    (OUT / "metrics").mkdir(parents=True, exist_ok=True)
    (OUT / "metrics" / "p1_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

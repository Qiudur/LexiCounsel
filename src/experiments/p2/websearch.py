"""Web search for questions the local law corpus cannot answer (P2): recent rules, local policies, yearly amounts.

  draft    Qwen3-32B writes candidate out-of-domain questions per category -> CSV sheet. A person keeps the good
           ones and writes each reference answer from an official source (the answers cannot be generated:
           they are exactly what the model does not know).
  import   filled sheet -> $P0_OUT/p2/ood_testset.json
  trigger  Qwen3-1.7B decides "needs the web" for the 495 test questions and for the OOD set
  search   Tavily search (TAVILY_API_KEY) for every OOD question, cached, with per-call latency
  gen      final model on the OOD set without and with web results -> gen/p2_web_ood_{noweb,web}.jsonl,
           then `p0.judge pointwise` scores them against the human reference answers

    python -m experiments.p2.websearch draft --model Qwen/Qwen3-32B
    python -m experiments.p2.websearch import --sheet $P0_OUT/p2/ood_sheet.csv
    python -m experiments.p2.websearch trigger --model Qwen/Qwen3-1.7B
    python -m experiments.p2.websearch search
    python -m experiments.p2.websearch gen --model models/qwen3-8b-sft-merged --lora saves/qwen3-8b/lora/dpo
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import time
import urllib.request

from ..p0.common import OUT, ROOT, fill, load_prompt, load_test_set, read_json, read_jsonl, strip_think, \
    write_json, write_jsonl
from .multiturn import call_model

P = ROOT / "prompts" / "p2"
D = OUT / "p2"
OOD = D / "ood_testset.json"
WEB_CACHE = D / "web_cache.jsonl"
CATEGORIES = {
    "new_rules": "近两年新施行或修订的法律法规、司法解释",
    "local_policy": "某个城市或省份的地方政策（社保、公积金、落户、租房、最低工资等）",
    "yearly_amounts": "每年更新的数额标准（人身损害赔偿标准、社保缴费基数、诉讼费、个税专项扣除等）",
    "procedures": "近期调整过的办事流程和时限（网上立案、劳动仲裁、行政复议等）",
}
SHEET_COLS = ["qid", "类别", "问题", "保留（1 或 0）", "参考答案", "来源链接"]


def parse_json_list(text: str) -> list:
    m = re.search(r"\[.*\]", strip_think(text), flags=re.S)
    try:
        v = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    return v if isinstance(v, list) else []


def cmd_draft(a) -> None:
    tpl = (P / "websearch_draft.txt").read_text(encoding="utf-8")
    prompts, cats = [], []
    for cat, desc in CATEGORIES.items():
        for _ in range(a.calls_per_category):
            prompts.append(fill(tpl, n=str(a.per_call), category=desc)); cats.append(cat)
    outs = call_model(a.provider, a.model, prompts, 0.9, 1024, a.tp)
    seen, rows = set(), []
    for cat, o in zip(cats, outs):
        for q in parse_json_list(o):
            q = str(q).strip()
            if q and q not in seen:
                seen.add(q); rows.append((cat, q))
    D.mkdir(parents=True, exist_ok=True)
    with open(D / "ood_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(SHEET_COLS)
        for n, (cat, q) in enumerate(rows):
            w.writerow([f"ood{n:03d}", cat, q, "", "", ""])
    print(f"[web] {len(rows)} candidate questions -> {D / 'ood_sheet.csv'}; keep about 100 and write reference answers")


def cmd_import(a) -> None:
    rows = []
    with open(a.sheet, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if (r.get(SHEET_COLS[3]) or "").strip() == "1" and (r.get("参考答案") or "").strip():
                rows.append({"id": r["qid"].strip(), "query": r["问题"].strip(), "answer": r["参考答案"].strip(),
                             "category": r["类别"].strip(), "source_url": (r.get("来源链接") or "").strip(),
                             "source": "ood"})
    write_json(OOD, rows)
    print(f"[web] {len(rows)} OOD questions -> {OOD}")


def cmd_trigger(a) -> None:
    from ..p0.vllm_gen import Generator
    tpl = (P / "websearch_trigger.txt").read_text(encoding="utf-8")
    gen = Generator(a.model, max_model_len=2048)
    out = {}
    for name, qs in (("testset", load_test_set()), ("ood", read_json(OOD) if OOD.exists() else [])):
        if not qs:
            continue
        res = gen([fill(tpl, query=q["query"]) for q in qs], temperature=0.0, max_tokens=8)
        flags = [("需要" in o[0] and "不需要" not in o[0]) for o in res]
        out[name] = {"n": len(qs), "triggered": sum(flags), "trigger_rate": round(sum(flags) / len(qs), 4)}
        write_jsonl(D / f"trigger_{name}.jsonl", [{"id": q["id"], "web": f, "raw": o[0]} for q, f, o in zip(qs, flags, res)])
    write_json(OUT / "metrics" / "p2_web_trigger.json", out)
    print(out)


def tavily(query: str, key: str, k: int):
    body = json.dumps({"query": query, "max_results": k, "search_depth": "basic"}).encode("utf-8")
    req = urllib.request.Request(os.getenv("TAVILY_URL", "https://api.tavily.com/search"), data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    ms = (time.perf_counter() - t0) * 1000
    return [{"title": x.get("title", ""), "url": x.get("url", ""), "content": (x.get("content") or "")[:500]}
            for x in data.get("results", [])], ms


def cmd_search(a) -> None:
    key = os.getenv("TAVILY_API_KEY", "")
    if not key:
        raise SystemExit("环境变量 TAVILY_API_KEY 未设置")
    done = {r["id"] for r in read_jsonl(WEB_CACHE)} if WEB_CACHE.exists() else set()
    qs = [q for q in read_json(OOD) if q["id"] not in done]
    print(f"[web] {len(done)} cached, {len(qs)} to search")
    with open(WEB_CACHE, "a", encoding="utf-8") as f:
        for q in qs:
            try:
                res, ms = tavily(q["query"], key, a.k)
            except Exception as e:          # keep going; a failed search counts as "no web results"
                res, ms = [], None
                print(f"[web] {q['id']} failed: {e}")
            f.write(json.dumps({"id": q["id"], "results": res, "latency_ms": ms}, ensure_ascii=False) + "\n"); f.flush()
    lat = sorted(r["latency_ms"] for r in read_jsonl(WEB_CACHE) if r["latency_ms"] is not None)
    if lat:
        m = {"n": len(lat), "p50_ms": round(statistics.median(lat), 1), "p95_ms": round(lat[int(0.95 * len(lat)) - 1], 1),
             "empty_results": sum(1 for r in read_jsonl(WEB_CACHE) if not r["results"])}
        write_json(OUT / "metrics" / "p2_web_latency.json", m)
        print(m)


def cmd_gen(a) -> None:
    from ..p0.vllm_gen import Generator
    qs = read_json(OOD)
    web = {r["id"]: r["results"] for r in read_jsonl(WEB_CACHE)}
    base_tpl, rag_tpl = load_prompt("baseline_qa.txt"), load_prompt("rag_qa.txt")
    ctx = lambda rs: "\n\n".join(f"[{j}]《{x['title']}》{x['content'].strip()}（来源：{x['url']}）"
                                 for j, x in enumerate(rs, 1)) or "（未检索到相关资料）"
    gen = Generator(a.model, lora=a.lora)
    for name, prompts in (("noweb", [fill(base_tpl, query=q["query"]) for q in qs]),
                          ("web", [fill(rag_tpl, query=q["query"], contexts=ctx(web.get(q["id"], []))) for q in qs])):
        outs = gen(prompts, temperature=0.0, max_tokens=512)
        write_jsonl(OUT / "gen" / f"p2_web_ood_{name}.jsonl", [{**q, "pred": o[0]} for q, o in zip(qs, outs)])
    print(f"[web] answers for {len(qs)} OOD questions -> gen/p2_web_ood_{{noweb,web}}.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "import", "trigger", "search", "gen"])
    ap.add_argument("--provider", default="vllm_offline")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--lora")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--calls_per_category", type=int, default=4)
    ap.add_argument("--per_call", type=int, default=12)
    ap.add_argument("--sheet", default=str(D / "ood_sheet.csv"))
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    {"draft": cmd_draft, "import": cmd_import, "trigger": cmd_trigger, "search": cmd_search, "gen": cmd_gen}[a.cmd](a)


if __name__ == "__main__":
    main()

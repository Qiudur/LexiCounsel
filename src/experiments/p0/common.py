"""Shared helpers for the P0 experiments: paths, JSON I/O, prompts and an OpenAI-compatible chat client.

The chat client uses only the standard library, so the judge scripts run anywhere Python 3.9+ runs.
API keys are read from environment variables and never written to disk.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[3]          # repository root
PROMPTS = ROOT / "prompts" / "p0"
OUT = Path(os.getenv("P0_OUT", ROOT / "results" / "generated" / "p0"))   # git-ignored

QA_TEST_RAW = ROOT / "data" / "experiments" / "exp2" / "qa_testset_500.json"
QA_REAL_200 = ROOT / "data" / "experiments" / "exp1" / "rewrite" / "rewrite_200_base.json"
QA_SYN_300 = ROOT / "data" / "experiments" / "exp1" / "rewrite" / "synth" / "self_instruct_qa_300.json"
SFT_SEEDS = ROOT / "data" / "experiments" / "exp3" / "sft" / "seed_sft_200.json"
SFT_SELFINSTRUCT_OLD = ROOT / "data" / "experiments" / "exp3" / "sft" / "self_instruct_gen_qwen32b.jsonl"
QA_TEST = ROOT / "data" / "experiments" / "p0" / "qa_testset_v2.json"          # built by p0.prep_testset
CHUNKS = ROOT / "data" / "experiments" / "exp2" / "rag" / "chunks.jsonl"
INTENT_2K = ROOT / "data" / "experiments" / "exp1" / "intent" / "intent_2k.json"
LAWZHIDAO = ROOT / "data" / "experiments" / "exp3" / "sft" / "lawzhidao_best_sft_all.json"
SFT_TRAIN = ROOT / "data" / "experiments" / "exp3" / "sft" / "train.json"
SFT_VAL = ROOT / "data" / "experiments" / "exp3" / "sft" / "val.json"


# ---------------- I/O ----------------
def read_json(p: Path | str) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_json(p: Path | str, obj: Any) -> None:
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def read_jsonl(p: Path | str) -> List[Dict[str, Any]]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p: Path | str, rows: Iterable[Dict[str, Any]]) -> None:
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(p)


def load_prompt(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


def fill(tpl: str, **kw: str) -> str:
    """Fill {name} placeholders without tripping over literal JSON braces in the template."""
    out = tpl
    for k, v in kw.items():
        out = out.replace("{" + k + "}", v)
    return out


def load_test_set() -> List[Dict[str, Any]]:
    """Cleaned test set: 495 unique questions with "source" (real / synthetic) and "seed_leak" flags."""
    if not QA_TEST.exists():
        raise SystemExit(f"{QA_TEST} missing: run `python -m experiments.p0.prep_testset` first")
    return read_json(QA_TEST)


# ---------------- chat client ----------------
PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "vllm": ("http://127.0.0.1:8000/v1", None),
}


class Chat:
    def __init__(self, provider: str, model: str, base_url: Optional[str] = None,
                 max_retries: int = 6, timeout: int = 120):
        default_url, key_env = PROVIDERS[provider]
        self.url = (base_url or os.getenv(f"{provider.upper()}_BASE_URL", default_url)).rstrip("/") + "/chat/completions"
        self.key = os.getenv(key_env, "") if key_env else os.getenv("VLLM_API_KEY", "EMPTY")
        if key_env and not self.key:
            raise SystemExit(f"环境变量 {key_env} 未设置")
        self.model, self.max_retries, self.timeout = model, max_retries, timeout

    def __call__(self, prompt: str, temperature: float = 0.0, max_tokens: int = 8,
                 top_p: float = 1.0, extra: Optional[Dict[str, Any]] = None) -> str:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "max_tokens": max_tokens, "top_p": top_p}
        if extra:
            body.update(extra)
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.max_retries):
            req = urllib.request.Request(self.url, data=data, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"] or ""
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError) as e:
                if attempt == self.max_retries - 1:
                    raise
                code = getattr(e, "code", None)
                if code in (400, 401, 403, 404):
                    raise
                time.sleep(min(60, 2 ** attempt))
        return ""


def parse_01(text: str) -> Optional[int]:
    m = re.search(r"[01]", text or "")
    return int(m.group(0)) if m else None


def parse_json_obj(text: str) -> Optional[Dict[str, Any]]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()

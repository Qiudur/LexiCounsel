"""Stage the SFT data for LLaMA-Factory.

1. Swap the original self-instruct part (generated with test questions as few-shot seeds) for the
   clean regeneration from `p0.selfinstruct_sft`, split 9:1 like the rest (seed 42).
2. Drop every example whose instruction is a near-duplicate of a test question
   (BGE-large cosine > 0.9; exact matches were already 0).

    python -m experiments.p0.prep_sft --device cuda
Output: $P0_OUT/sft/{train,val}.json, dataset_info.json, dedup_stats.json, dropped_{train,val}.json
"""
from __future__ import annotations

import argparse
import random

from .common import (OUT, SFT_SELFINSTRUCT_OLD, SFT_TRAIN, SFT_VAL, load_test_set, read_json,
                     read_jsonl, write_json)
from .selfinstruct_sft import OUT as SELFINSTRUCT_V2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--embed_model", default="BAAI/bge-large-zh-v1.5")
    ap.add_argument("--sim_threshold", type=float, default=0.9)
    ap.add_argument("--keep_old_selfinstruct", action="store_true",
                    help="skip step 1 (only for comparing with the original data)")
    a = ap.parse_args()

    data = {"train": read_json(SFT_TRAIN), "val": read_json(SFT_VAL)}
    stats = {}
    if not a.keep_old_selfinstruct:
        old = {r["instruction"].strip() for r in read_jsonl(SFT_SELFINSTRUCT_OLD)}
        for k in data:
            before = len(data[k])
            data[k] = [r for r in data[k] if r["instruction"].strip() not in old]
            stats[f"{k}_old_selfinstruct_removed"] = before - len(data[k])
        new = read_json(SELFINSTRUCT_V2)
        random.Random(42).shuffle(new)
        n_val = round(len(new) * 0.1)
        data["val"] += new[:n_val]
        data["train"] += new[n_val:]
        stats["new_selfinstruct_added"] = {"train": len(new) - n_val, "val": n_val}

    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(a.embed_model, device=a.device)
    te = m.encode([t["query"] for t in load_test_set()], normalize_embeddings=True, batch_size=128)
    for name, rows in data.items():
        texts = [(r["instruction"] + " " + (r.get("input") or "")).strip()[:512] for r in rows]
        e = m.encode(texts, normalize_embeddings=True, batch_size=256, show_progress_bar=True)
        maxsim = (e @ te.T).max(axis=1)
        keep = [r for r, s in zip(rows, maxsim) if s <= a.sim_threshold]
        dropped = [{"instruction": r["instruction"][:120], "sim": round(float(s), 3)}
                   for r, s in zip(rows, maxsim) if s > a.sim_threshold]
        write_json(OUT / "sft" / f"{name}.json", keep)
        write_json(OUT / "sft" / f"dropped_{name}.json", dropped)
        stats[name] = {"before_dedup": len(rows), "after": len(keep), "near_dup_dropped": len(dropped)}
    write_json(OUT / "sft" / "dataset_info.json", {
        "sft_law_v2": {"file_name": "train.json"}, "sft_law_v2_val": {"file_name": "val.json"}})
    write_json(OUT / "sft" / "dedup_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()

"""Stage the SFT data for LLaMA-Factory and remove near-duplicates of the 500 test questions.

    python -m experiments.p0.prep_sft --device cuda
Exact matches were already checked (0). Here instructions whose BGE cosine similarity to any test question
exceeds 0.9 are dropped from train and val. Output: $P0_OUT/sft/{train,val}.json + dataset_info.json
"""
from __future__ import annotations

import argparse

from .common import OUT, SFT_TRAIN, SFT_VAL, load_test_set, read_json, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--embed_model", default="BAAI/bge-large-zh-v1.5")
    ap.add_argument("--sim_threshold", type=float, default=0.9)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(a.embed_model, device=a.device)
    te = m.encode([t["query"] for t in load_test_set()], normalize_embeddings=True, batch_size=128)
    stats = {}
    for name, path in (("train", SFT_TRAIN), ("val", SFT_VAL)):
        rows = read_json(path)
        texts = [(r["instruction"] + " " + (r.get("input") or "")).strip()[:512] for r in rows]
        e = m.encode(texts, normalize_embeddings=True, batch_size=256, show_progress_bar=True)
        maxsim = (e @ te.T).max(axis=1)
        keep = [r for r, s in zip(rows, maxsim) if s <= a.sim_threshold]
        dropped = [{"instruction": r["instruction"][:120], "sim": round(float(s), 3)}
                   for r, s in zip(rows, maxsim) if s > a.sim_threshold]
        write_json(OUT / "sft" / f"{name}.json", keep)
        write_json(OUT / "sft" / f"dropped_{name}.json", dropped)
        stats[name] = {"before": len(rows), "after": len(keep), "dropped": len(dropped)}
    write_json(OUT / "sft" / "dataset_info.json", {
        "sft_law_v2": {"file_name": "train.json"}, "sft_law_v2_val": {"file_name": "val.json"}})
    write_json(OUT / "sft" / "dedup_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()

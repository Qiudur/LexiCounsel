"""SFT epoch x LoRA-rank grid (P1): write the LLaMA-Factory configs, then collect validation loss and pick one.

Grid: epochs {0.5, 1, 2} x rank {8, 16}, lora_alpha = 2 * rank; everything else as configs/p0/sft_qwen3_8b.yaml.
The (1 epoch, rank 8) point is the P0 SFT run itself (saves/qwen3-8b/lora/sft) and is not trained again.
Selection uses validation loss only, never the test set: lowest final eval_loss; points within --tol of it
are treated as tied and the smallest rank, then the fewest epochs, wins.

    python -m experiments.p1.sft_grid configs     # (re)write configs/p1/sft_grid/*.yaml
    python -m experiments.p1.sft_grid collect     # -> $P0_OUT/metrics/p1_sft_grid.json
"""
from __future__ import annotations

import argparse
import json

from ..p0.common import OUT, ROOT, write_json
from . import grid

BASE_CFG = ROOT / "configs" / "p0" / "sft_qwen3_8b.yaml"
CFG_DIR = ROOT / "configs" / "p1" / "sft_grid"


def save_dir(e: float, r: int) -> str:
    return "saves/qwen3-8b/lora/sft" if (e, r) == grid.P0_POINT else f"saves/qwen3-8b/lora/sft_grid/{grid.tag(e, r)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["configs", "collect"])
    ap.add_argument("--tol", type=float, default=0.005)
    a = ap.parse_args()
    if a.cmd == "configs":
        grid.write_configs(BASE_CFG, CFG_DIR, "sft", save_dir, "sft_grid")
        return
    out = grid.collect(save_dir, a.tol)
    write_json(OUT / "metrics" / "p1_sft_grid.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""DPO epoch x LoRA-rank grid (P1): write the LLaMA-Factory configs, then collect validation metrics and pick one.

Grid: epochs {0.5, 1, 2} x rank {8, 16}, lora_alpha = 2 * rank; everything else as configs/p0/dpo_qwen3_8b.yaml.
Every point starts from the same merged P0 SFT model and uses the same preference pairs and the same 5% validation
split (fixed seed). The (1 epoch, rank 8) point is the P0 DPO run (saves/qwen3-8b/lora/dpo), not trained again.

Selection uses validation loss only, never the test set. beta and the loss type are the same everywhere, so the
losses are comparable. The validation set is small (about 200 pairs), hence the wider --tol than for SFT.
Reward accuracy and margin are recorded to help read the result, not to select: the margin keeps growing with more
training even when answers stop improving.

    python -m experiments.p1.dpo_grid configs     # (re)write configs/p1/dpo_grid/*.yaml
    python -m experiments.p1.dpo_grid collect     # -> $P0_OUT/metrics/p1_dpo_grid.json
"""
from __future__ import annotations

import argparse
import json

from ..p0.common import OUT, ROOT, write_json
from . import grid

BASE_CFG = ROOT / "configs" / "p0" / "dpo_qwen3_8b.yaml"
CFG_DIR = ROOT / "configs" / "p1" / "dpo_grid"
REWARDS = ("eval_rewards/accuracies", "eval_rewards/margins")


def save_dir(e: float, r: int) -> str:
    return "saves/qwen3-8b/lora/dpo" if (e, r) == grid.P0_POINT else f"saves/qwen3-8b/lora/dpo_grid/{grid.tag(e, r)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["configs", "collect"])
    ap.add_argument("--tol", type=float, default=0.01)
    a = ap.parse_args()
    if a.cmd == "configs":
        grid.write_configs(BASE_CFG, CFG_DIR, "dpo", save_dir, "dpo_grid")
        return
    out = grid.collect(save_dir, a.tol, extra=REWARDS)
    write_json(OUT / "metrics" / "p1_dpo_grid.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

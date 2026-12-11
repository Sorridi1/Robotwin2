#!/usr/bin/env python3
"""Unified GPU Online RL entry point for Fixed, ReinFlow, FPO++, Fixed-FPO++, RAFE-PPO, and RAFE-FPO++."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rafe_ms.utils.config import load_config
from rafe_ms.rl.trainer import OnlineRLTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train online RL policy on ManiSkill 3 GPU")
    parser.add_argument("--task", type=str, required=True, help="Task config name (e.g. stack_cube, peg_insertion_side)")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        help="Method config name (fixed, reinflow, fpopp, fixed_fpopp, rafe, rafe_fpopp, rafe_raw_nll, rafe_one_shot)",
    )
    parser.add_argument("--base", type=str, default=None, help="Optional custom base.yaml path")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides (e.g. seed=1 rl.num_iterations=50)")
    args = parser.parse_args()

    cfg = load_config(
        base_config=args.base,
        task_config=args.task,
        method_config=args.method,
        overrides=args.overrides,
    )
    trainer = OnlineRLTrainer(cfg)
    summary = trainer.train()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

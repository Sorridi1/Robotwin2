#!/usr/bin/env python3
"""Download official ManiSkill 3 demos, replay to target obs/control mode, and build fixed split manifest."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rafe_ms.data.demo_pipeline import prepare_task_demos
from rafe_ms.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare official ManiSkill 3 demos for RAFE_ManiSkill")
    parser.add_argument("--task", type=str, required=True, help="Task config name (e.g. stack_cube, peg_insertion_side)")
    parser.add_argument("--proxy", type=str, default=None, help="Optional HTTP(S) proxy URL for HuggingFace download")
    parser.add_argument("--force-replay", action="store_true", help="Force re-running replay_trajectory")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides (e.g. data.num_train_demos=100)")
    args = parser.parse_args()

    cfg = load_config(task_config=args.task, overrides=args.overrides)
    manifest = prepare_task_demos(
        task_id=cfg.env.task_id,
        obs_mode=cfg.env.obs_mode,
        control_mode=cfg.env.control_mode,
        demo_source=cfg.data.demo_source,
        data_root=cfg.paths.data_root,
        replay_count=int(cfg.data.replay_count),
        num_train=int(cfg.data.num_train_demos),
        num_val=int(cfg.data.num_val_demos),
        replay_backend=cfg.data.replay_backend,
        max_retry=int(cfg.data.max_retry),
        num_workers=int(cfg.data.num_workers),
        proxy_url=args.proxy,
        force_replay=args.force_replay,
    )
    print("\n=== Demo Preparation Summary ===", flush=True)
    summary = {k: v for k, v in manifest.items() if k not in ("train_traj_keys", "val_traj_keys")}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

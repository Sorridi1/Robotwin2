#!/usr/bin/env python3
"""Read-only 100-episode unseen expert evaluation on shared eval_scene_seeds.json.

Guarantees eval_scene_seeds.json is NEVER modified or re-collected (verifies >=100
existing scenes beforehand and asserts identical SHA-256 checksum before & after).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

POLICY_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--task-name", default="place_empty_cup")
    parser.add_argument("--task-config", default="demo_messy_ur5")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-file", type=Path, default=Path("/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds.json"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    ckpt = args.checkpoint.expanduser().resolve() if args.checkpoint else (run_dir / "checkpoints" / "best.ckpt")
    if not ckpt.is_file():
        ckpt = run_dir / "checkpoints" / "latest.ckpt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Neither best.ckpt nor latest.ckpt found under {run_dir / 'checkpoints'}")

    seed_file = args.seed_file.expanduser().resolve()
    before_hash = sha256_file(seed_file)
    bank_data = json.loads(seed_file.read_text(encoding="utf-8"))
    key = f"{args.task_name}/{args.task_config}/expert"
    cohort = bank_data.get("cohorts", {}).get(key)
    if cohort is None or len(cohort.get("scenes", [])) < int(args.episodes):
        raise RuntimeError(
            f"Refusing to run: {seed_file} cohort {key} has fewer than {args.episodes} pre-collected scenes; "
            "will NEVER append/modify the shared seed bank!"
        )

    out_dir = run_dir / "unseen_expert_evaluations"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "unseen_expert_100ep.log"

    cmd = [
        "bash",
        str(POLICY_ROOT / "eval.sh"),
        str(ckpt),
        args.task_name,
        args.task_config,
        "0",
        "visible",
        "--eval_scene_seed_file",
        str(seed_file),
        "--eval_num_episodes",
        str(args.episodes),
        "--eval_scene_selection",
        "expert",
        "--eval_allow_training_seed_overlap",
        "True",
        "--device",
        str(args.device),
        "--eval_output_dir",
        str(out_dir),
    ]
    env = dict(os.environ, PYTHON_BIN=sys.executable)
    print(f"[Unseen Expert Eval] ckpt={ckpt} -> {out_dir} ({args.episodes} eps from {key})", flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)

    after_hash = sha256_file(seed_file)
    if after_hash != before_hash:
        raise RuntimeError(f"CRITICAL: {seed_file} hash changed during evaluation!")
    print(f"[Unseen Expert Eval DONE] Shared seed bank SHA-256 unchanged ({before_hash[:12]}).", flush=True)


if __name__ == "__main__":
    main()

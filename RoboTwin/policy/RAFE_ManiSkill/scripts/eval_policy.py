#!/usr/bin/env python3
"""Standalone 128-episode unbiased GPU parallel evaluation script with per-episode MP4 videos."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rafe_ms.utils.seed import ensure_ms_asset_dir, seed_everything
from rafe_ms.utils.checkpoint import load_policy_checkpoint
from rafe_ms.envs.evaluator import ParallelEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a ManiFlow policy checkpoint on ManiSkill 3 GPU")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to .ckpt checkpoint")
    parser.add_argument("--num-episodes", type=int, default=128)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seed-base", type=int, default=100000)
    parser.add_argument("--num-steps", type=int, default=None, help="Override ODE inference steps K")
    parser.add_argument("--use-raw", action="store_true", help="Evaluate raw weights instead of EMA")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save summary.json and videos/ (defaults to <ckpt_run_dir>/evals/<tag>)",
    )
    parser.add_argument(
        "--num-videos",
        type=int,
        default=-1,
        help="Number of episode MP4 videos to save (-1 = all episodes, 0 = none). Default: -1 (all 128)",
    )
    parser.add_argument("--no-videos", action="store_true", help="Disable MP4 video recording")
    parser.add_argument("--video-width", type=int, default=256)
    parser.add_argument("--video-height", type=int, default=256)
    parser.add_argument("--video-fps", type=int, default=20)
    args = parser.parse_args()

    seed_everything(0)
    policy, cfg, _ = load_policy_checkpoint(args.ckpt, device=args.device, use_raw=args.use_raw)
    ensure_ms_asset_dir(cfg.paths.data_root)

    ckpt_path = Path(args.ckpt).resolve()
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    else:
        run_root = ckpt_path.parents[1] if ckpt_path.parent.name == "checkpoints" else ckpt_path.parent
        out_dir = run_root / "evals" / f"{ckpt_path.stem}_seed{args.seed_base}_n{args.num_episodes}"

    num_videos = 0 if args.no_videos else int(args.num_videos)
    record_video = num_videos != 0

    evaluator = ParallelEvaluator(
        task_id=cfg.env.task_id,
        num_envs=args.num_envs,
        num_episodes=args.num_episodes,
        obs_mode=cfg.env.obs_mode,
        control_mode=cfg.env.control_mode,
        reward_mode=cfg.env.reward_mode,
        sim_backend=cfg.env.sim_backend,
        max_episode_steps=int(cfg.env.max_episode_steps),
        reconfiguration_freq=int(cfg.env.eval_reconfiguration_freq),
        n_obs_steps=int(cfg.model.n_obs_steps),
        n_action_steps=int(cfg.model.n_action_steps),
        eval_seed_base=args.seed_base,
        clip_actions=bool(cfg.env.clip_actions),
        record_video=record_video,
        video_width=args.video_width,
        video_height=args.video_height,
        video_fps=args.video_fps,
    )
    try:
        metrics = evaluator.evaluate(
            policy,
            num_inference_steps=args.num_steps,
            save_dir=out_dir,
            num_videos=num_videos,
            video_fps=args.video_fps,
        )
        print(json.dumps(metrics, indent=2), flush=True)
        print(f"[EVAL SAVED] summary={out_dir / 'summary.json'}", flush=True)
        if record_video:
            print(f"[EVAL SAVED] videos={out_dir / 'videos'}", flush=True)
    finally:
        evaluator.close()


if __name__ == "__main__":
    main()

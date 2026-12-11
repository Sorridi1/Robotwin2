#!/usr/bin/env python3
"""Compare frozen lift_pot rollouts across scene cohorts and exploration modes."""

import argparse
import json
from pathlib import Path
import sys

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT / "ManiFlow"))

from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import TrainReinFlowRLRoboTwinWorkspace


def expert_seeds(path, cfg, count):
    cohort = f"{cfg.task_name}/{cfg.task_config}/expert"
    bank = json.loads(path.read_text(encoding="utf-8"))
    scenes = bank["cohorts"][cohort]["scenes"]
    seeds = [scene["seed"] for scene in scenes[:count]]
    if len(seeds) != count or len(set(seeds)) != count:
        raise ValueError(f"Expected {count} distinct seeds in {path}#{cohort}")
    return seeds


def roll_episode(env, actor, obs, scene_seed, policy_seed, stochastic):
    # Re-seed each action chunk so drawing transition noise in one condition
    # cannot shift the initial latent in the next chunk of the paired episode.
    rng = np.random.default_rng([policy_seed, scene_seed])
    device = actor.device
    cuda_devices = [device.index] if device.type == "cuda" else []
    raw_return = 0.0
    while True:
        obs_tensor = {key: torch.as_tensor(value, device=device).unsqueeze(0) for key, value in obs.items()}
        chunk_seed = int(rng.integers(2**63))
        with torch.random.fork_rng(devices=cuda_devices):
            torch.default_generator.manual_seed(chunk_seed)
            if cuda_devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(chunk_seed)
            action, _ = actor.get_actions(
                obs_tensor, eval_mode=not stochastic, save_chains=False, ret_logprob=False,
            )
        obs, reward, terminated, truncated, info = env.step(action[0].cpu().numpy())
        raw_return += float(reward)
        if terminated or truncated:
            return {
                "success": bool(info["success"]),
                "steps": int(info["take_action_cnt"]),
                "step_limit": info["step_lim"],
                "raw_return": raw_return,
            }


def replay_cohort(cfg, actor, mode, fixed_seeds, count):
    validation = OmegaConf.to_container(cfg.rl.env.scene_validation, resolve=True)
    validation["mode"] = "none" if mode == "expert" else "cheap"
    if mode == "expert":
        validation["max_seed_tries"] = 1
    env = hydra.utils.instantiate(cfg.rl.env, scene_validation=validation, expert_seed_cache_mode="off")
    policy_seed = int(cfg.training.seed)
    stride = int(cfg.rl.rollout.env_seed_stride)
    start = int(cfg.rl.rollout.start_seed)
    cheap_cursors = [start + index * stride for index in range(int(cfg.rl.rollout.n_envs))]
    records = []
    try:
        for index in range(count):
            worker = index % len(cheap_cursors)
            candidate = fixed_seeds[index] if mode == "expert" else cheap_cursors[worker]
            obs = env.reset(seed=candidate)
            seed = env.last_reset_info["validation"]["accepted_seed"]
            cheap_cursors[worker] = env.next_seed
            no_noise = roll_episode(env, actor, obs, seed, policy_seed, stochastic=False)

            obs = env.reset(seed=seed)
            replayed = env.last_reset_info["validation"]["accepted_seed"]
            if replayed != seed:
                raise RuntimeError(f"Paired reset replaced scene seed {seed} with {replayed}")
            noise = roll_episode(env, actor, obs, seed, policy_seed, stochastic=True)
            records.append({"seed": seed, "no_noise": no_noise, "noise": noise})
            print(
                f"[{mode} {index + 1}/{count}] seed={seed} "
                f"no_noise={int(no_noise['success'])} noise={int(noise['success'])} "
                f"steps={no_noise['steps']}/{noise['steps']}",
                flush=True,
            )
    finally:
        env.close(clear_cache=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20, help="Paired scene seeds per cohort")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0, help="Policy RNG seed and training seed for the cheap ranges")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--scene-bank", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("--episodes must be positive and --seed must be nonnegative")
    output = args.output.resolve() if args.output else None

    overrides = [
        f"training.seed={args.seed}", f"training.device={args.device}",
        "rl.actor.actor_old_device=cpu", "rl.ppo.use_amp=false", "rl.resume=false",
        "rl.noise_guidance.enabled=false", "rl.noise_guidance.mode=none",
        "logging.mode=disabled",
    ]
    if args.checkpoint:
        overrides.append(f"rl.pretrained_checkpoint_path='{args.checkpoint.resolve()}'")
    with hydra.initialize_config_dir(
        config_dir=str(POLICY_ROOT / "ManiFlow/maniflow/config"), version_base="1.2",
    ):
        cfg = hydra.compose(
            config_name="reinflow_rl_pointcloud_robotwin2_lift_pot", overrides=overrides,
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run on the RoboTwin GPU host with the desired GPU visible.")
    bank = args.scene_bank or Path(cfg.rl.eval.scene_seed_file)
    fixed_seeds = expert_seeds(bank, cfg, args.episodes)

    workspace = TrainReinFlowRLRoboTwinWorkspace(cfg)
    actor = workspace.ppo_actor.requires_grad_(False).eval()
    report = {
        "checkpoint": str(Path(cfg.rl.pretrained_checkpoint_path).resolve()),
        "scene_bank": str(bank.resolve()),
        "policy_seed": args.seed,
        "scenes_per_cohort": args.episodes,
        "optimizer_steps": 0,
        "cohorts": {},
    }
    print(f"[zero update] {report['checkpoint']} | {args.episodes} seeds x 2 cohorts x 2 modes", flush=True)
    for mode in ("expert", "cheap"):
        records = replay_cohort(cfg, actor, mode, fixed_seeds, args.episodes)
        successes = {
            condition: sum(record[condition]["success"] for record in records)
            for condition in ("no_noise", "noise")
        }
        print(
            f"[{mode}] no_noise={successes['no_noise']}/{args.episodes} "
            f"noise={successes['noise']}/{args.episodes}",
            flush=True,
        )
        report["cohorts"][mode] = {"successes": successes, "episodes": records}
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()

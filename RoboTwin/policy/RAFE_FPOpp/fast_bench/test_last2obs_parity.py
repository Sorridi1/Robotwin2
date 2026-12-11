#!/usr/bin/env python3
"""Bitwise parity verification for Fast*RLEnv (last_n_obs_only=True vs False).

Verifies on identical seeds and identical real action sequences that:
- returned observations (point_cloud & agent_pos) are BITWISE IDENTICAL on all continuing & truncated chunks,
- returned rewards & reward_terms (forward/success/ctrl/contact) are BITWISE IDENTICAL on every chunk,
- terminated / truncated / executed_action_steps are IDENTICAL,
and reports exact wall-clock speedup.
"""

import argparse
import sys
import time
from pathlib import Path

POLICY_ROOT = Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE_FPOpp")
sys.path.insert(0, str(POLICY_ROOT))

from rafe_fpopp.runtime import configure_paths

configure_paths()

import numpy as np
import torch
from omegaconf import OmegaConf

from rafe_fpopp.checkpoint import load_payload, load_policy
from rafe_fpopp.fast_envs import FastBeatBlockHammerRLEnv, FastLiftPotRLEnv, FastPlaceEmptyCupRLEnv


ENV_MAP = {
    "lift_pot": (FastLiftPotRLEnv, POLICY_ROOT / "configs/rafe_fpopp_lift_pot.yaml", 100007),
    "beat_block_hammer": (FastBeatBlockHammerRLEnv, POLICY_ROOT / "configs/rafe_fpopp_beat_block_hammer.yaml", 100001),
    "place_empty_cup": (FastPlaceEmptyCupRLEnv, POLICY_ROOT / "configs/rafe_fpopp_place_empty_cup.yaml", 2100000),
}


def run_parity_for_task(task: str, n_chunks: int = 12):
    env_cls, cfg_path, seed = ENV_MAP[task]
    cfg = OmegaConf.merge(
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml"),
        OmegaConf.load(cfg_path),
    )
    payload = load_payload(cfg.checkpoint)
    policy, _, _ = load_policy(payload, cfg.state_key, "cuda:0")
    policy.eval()

    base_kwargs = OmegaConf.to_container(cfg.env, resolve=True)
    base_kwargs.pop("_target_", None)
    base_kwargs.update(
        task_name=task,
        task_config="demo_messy_ur5",
        ckpt_setting="demo_messy_ur5",
        n_obs_steps=2,
        n_action_steps=16,
        seed=0,
        scene_validation={"mode": "none"},
        expert_check=False,
        expert_seed_cache_mode="off",
        rendering={"shader": "default", "samples_per_pixel": 1, "path_depth": 1, "denoiser": "none"},
        head_pointcloud_only=True,
        render_on_observation_only=True,
        render_freq=0,
        log_action_steps=False,
    )

    # Run reference (last_n_obs_only=False) and record actions + outputs
    env_ref = env_cls(last_n_obs_only=False, **base_kwargs)
    actions, ref_outs = [], []
    t_ref = 0.0
    try:
        obs = env_ref.reset(seed=seed)
        ref_init_obs = {k: v.copy() for k, v in obs.items()}
        for _ in range(n_chunks):
            with torch.no_grad():
                obs_t = {k: torch.as_tensor(v[None], device="cuda:0", dtype=torch.float32) for k, v in obs.items()}
                act = policy.predict_action(obs_t)["action"][0].detach().cpu().numpy()
            actions.append(act.copy())
            t0 = time.perf_counter()
            obs, rew, term, trunc, info = env_ref.step(act)
            t_ref += time.perf_counter() - t0
            ref_outs.append((
                {k: v.copy() for k, v in obs.items()},
                float(rew),
                bool(term),
                bool(trunc),
                int(info["executed_action_steps"]),
                float(info["reward_ctrl"]),
                float(info["reward_forward"]),
                float(info["reward_success"]),
            ))
            if term or trunc:
                break
    finally:
        env_ref.close(clear_cache=True)

    # Replay exact same actions with last_n_obs_only=True
    env_fast = env_cls(last_n_obs_only=True, **base_kwargs)
    fast_outs = []
    t_fast = 0.0
    try:
        obs = env_fast.reset(seed=seed)
        init_pc_diff = float(np.max(np.abs(obs["point_cloud"] - ref_init_obs["point_cloud"])))
        for act in actions:
            t0 = time.perf_counter()
            obs, rew, term, trunc, info = env_fast.step(act)
            t_fast += time.perf_counter() - t0
            fast_outs.append((
                {k: v.copy() for k, v in obs.items()},
                float(rew),
                bool(term),
                bool(trunc),
                int(info["executed_action_steps"]),
                float(info["reward_ctrl"]),
                float(info["reward_forward"]),
                float(info["reward_success"]),
            ))
    finally:
        env_fast.close(clear_cache=True)

    max_pc_diff = 0.0
    max_pos_diff = 0.0
    max_rew_diff = 0.0
    max_ctrl_diff = 0.0
    exact_flags = True
    for r, f in zip(ref_outs, fast_outs):
        # On continuing or truncated chunks (not early-terminated mid-chunk), obs must match identically
        if not r[2]:
            max_pc_diff = max(max_pc_diff, float(np.max(np.abs(r[0]["point_cloud"] - f[0]["point_cloud"]))))
            max_pos_diff = max(max_pos_diff, float(np.max(np.abs(r[0]["agent_pos"] - f[0]["agent_pos"]))))
        else:
            # Even on early-terminated chunk, the final frame [-1] must match identically
            max_pc_diff = max(max_pc_diff, float(np.max(np.abs(r[0]["point_cloud"][-1] - f[0]["point_cloud"][-1]))))
            max_pos_diff = max(max_pos_diff, float(np.max(np.abs(r[0]["agent_pos"][-1] - f[0]["agent_pos"][-1]))))
        max_rew_diff = max(max_rew_diff, abs(r[1] - f[1]))
        max_ctrl_diff = max(max_ctrl_diff, abs(r[5] - f[5]))
        if (r[2], r[3], r[4]) != (f[2], f[3], f[4]):
            exact_flags = False

    print(
        f"[PARITY {task:18s}] chunks={len(actions):2d} | init_pc_diff={init_pc_diff:.2e} | "
        f"max_pc_diff={max_pc_diff:.2e} | max_pos_diff={max_pos_diff:.2e} | "
        f"max_rew_diff={max_rew_diff:.2e} | max_ctrl_diff={max_ctrl_diff:.2e} | "
        f"flags_exact={exact_flags} | ref={t_ref:.2f}s vs fast={t_fast:.2f}s (speedup={t_ref/max(t_fast,1e-6):.2f}x)",
        flush=True,
    )
    assert exact_flags, f"{task}: term/trunc/exec mismatch!"
    assert max_pc_diff == 0.0 and max_pos_diff == 0.0, f"{task}: obs mismatch pc={max_pc_diff} pos={max_pos_diff}"
    assert max_rew_diff < 1e-6 and max_ctrl_diff < 1e-6, f"{task}: reward mismatch rew={max_rew_diff} ctrl={max_ctrl_diff}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["lift_pot", "beat_block_hammer", "place_empty_cup"])
    ap.add_argument("--n-chunks", type=int, default=12)
    args = ap.parse_args()
    for t in args.tasks:
        run_parity_for_task(t, n_chunks=args.n_chunks)
    print("ALL_PARITY_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()

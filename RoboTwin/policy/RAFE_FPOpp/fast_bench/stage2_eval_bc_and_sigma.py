#!/usr/bin/env python3
"""Stage 2.2: Parallel 100-ep default eval, 20-ep rt parity eval, and pure-ODE sigma_BC comparison.

Matches official RAFE_FPOpp/deploy_policy.py pure-Actor deterministic ODE protocol:
- base_sampling_seed = 0, per-episode generator seeded with (base_sampling_seed + ep_idx)
- intermediate_clip = 3.0, final_action_clip = 1.0, K = 10 Euler steps, x0 ~ N(0, I)
- Exact shared validation seed banks:
  * lift_pot: /media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds.json
  * beat_block_hammer: /media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds_fixedlight_1030.json
"""

import argparse
import copy
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

POLICY_ROOT = Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE_FPOpp")
sys.path.insert(0, str(POLICY_ROOT))

from rafe_fpopp.runtime import configure_paths

configure_paths()

import numpy as np
import torch
from omegaconf import OmegaConf

from rafe_fpopp.actor import RAFEFPOActor
from rafe_fpopp.checkpoint import load_payload, load_policy
from rafe_fpopp.workspace import stack_observations


TASK_SPECS = {
    "lift_pot": {
        "cfg_yaml": POLICY_ROOT / "configs/rafe_fpopp_lift_pot.yaml",
        "seed_file": Path("/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds.json"),
        "cohort_key": "lift_pot/demo_messy_ur5/expert",
        "zarr_path": "/media/Elements1/ljj/ManiFlow/data/dataset/lift_pot-demo_messy_ur5-50.zarr",
    },
    "beat_block_hammer": {
        "cfg_yaml": POLICY_ROOT / "configs/rafe_fpopp_beat_block_hammer.yaml",
        "seed_file": Path("/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds_fixedlight_1030.json"),
        "cohort_key": "beat_block_hammer/demo_messy_ur5/expert",
        "zarr_path": "/media/Elements1/ljj/ManiFlow/data/dataset/beat_block_hammer-demo_messy_ur5-50.zarr",
    },
}


def load_task_cfg(task: str):
    return OmegaConf.merge(
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml"),
        OmegaConf.load(TASK_SPECS[task]["cfg_yaml"]),
    )


def load_val_seeds(task: str, n: int) -> List[int]:
    spec = TASK_SPECS[task]
    data = json.loads(spec["seed_file"].read_text())
    scenes = data["cohorts"][spec["cohort_key"]]["scenes"]
    return [int(x["seed"]) for x in scenes[:n]]


def _eval_worker(conn, task: str, env_kwargs: Dict[str, Any], ep_seed_pairs: List[Tuple[int, int]]):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if str(POLICY_ROOT) not in sys.path:
        sys.path.insert(0, str(POLICY_ROOT))
    from rafe_fpopp.runtime import configure_paths as _cfg_p

    _cfg_p()
    if task == "lift_pot":
        from rafe_fpopp.robotwin_lift_pot_env import LiftPotRLEnv as EnvCls
    elif task == "beat_block_hammer":
        from rafe_fpopp.robotwin_hammer_env import BeatBlockHammerRLEnv as EnvCls
    else:
        raise ValueError(f"Unsupported task: {task}")

    env = None
    try:
        env = EnvCls(**env_kwargs)
        conn.send(("ready", None))
        for ep_idx, seed in ep_seed_pairs:
            obs = env.reset(seed=int(seed))
            done = False
            ep_steps = 0
            ep_chunks = 0
            ep_success = False
            while not done:
                conn.send(("obs", (int(ep_idx), int(seed), obs)))
                cmd, act = conn.recv()
                if cmd == "stop":
                    return
                obs, rew, term, trunc, info = env.step(act)
                ep_steps += int(info.get("executed_action_steps", 0))
                ep_chunks += 1
                if term or trunc:
                    done = True
                    ep_success = bool(info.get("success", False))
            conn.send(
                (
                    "done_ep",
                    {
                        "ep_idx": int(ep_idx),
                        "seed": int(seed),
                        "success": ep_success,
                        "steps": ep_steps,
                        "chunks": ep_chunks,
                    },
                )
            )
        conn.send(("finished", None))
    except Exception as exc:
        import traceback

        conn.send(("error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
    finally:
        if env is not None:
            try:
                env.close(clear_cache=True)
            except Exception:
                pass


@torch.no_grad()
def sample_batch_per_episode_rng(
    actor: RAFEFPOActor,
    obs_list: List[Dict[str, np.ndarray]],
    ep_indices: List[int],
    ep_gens: Dict[int, torch.Generator],
    base_sampling_seed: int = 0,
) -> np.ndarray:
    """Exact ODE match to RAFEFPOActor.sample(rafe_explorer=None) with per-episode RNG isolation."""
    obs_batch = stack_observations(obs_list, actor.device)
    features, plan = actor.encode(obs_batch)
    B = features.shape[0]
    H, D = int(actor.policy.horizon), int(actor.policy.action_dim)

    x_list = []
    for ep_idx in ep_indices:
        gen = ep_gens.get(ep_idx)
        if gen is None:
            gen = torch.Generator(device=actor.device).manual_seed(int(base_sampling_seed) + int(ep_idx))
            ep_gens[ep_idx] = gen
        x_list.append(torch.randn((1, H, D), device=actor.device, dtype=torch.float32, generator=gen))
    x = torch.cat(x_list, dim=0)

    dt = 1.0 / float(actor.inference_steps)
    for step in range(actor.inference_steps):
        t = torch.full((B,), step * dt, device=actor.device, dtype=torch.float32)
        x = x + actor.velocity(x, t, features, plan, dt=dt).float() * dt
        if actor.intermediate_clip is not None:
            x = x.clamp(-actor.intermediate_clip, actor.intermediate_clip)
    if actor.final_action_clip is not None:
        x = x.clamp(-actor.final_action_clip, actor.final_action_clip)

    start, end = actor.window
    action_pred = actor.policy.normalizer["action"].unnormalize(x)
    return action_pred[:, start:end].detach().cpu().numpy()


def run_parallel_eval(
    actor: RAFEFPOActor,
    task: str,
    seeds: List[int],
    render_cfg: Dict[str, Any],
    n_envs: int,
    label: str,
    base_sampling_seed: int = 0,
) -> Dict[str, Any]:
    cfg = load_task_cfg(task)
    env_kwargs = OmegaConf.to_container(cfg.env, resolve=True)
    env_kwargs.pop("_target_", None)
    env_kwargs.update(
        task_name=task,
        task_config="demo_messy_ur5",
        ckpt_setting="demo_messy_ur5",
        n_obs_steps=int(actor.policy.n_obs_steps),
        n_action_steps=int(actor.policy.n_action_steps),
        seed=0,
        scene_validation={"mode": "none"},
        expert_check=False,
        expert_seed_cache_mode="off",
        rendering=render_cfg,
        head_pointcloud_only=True,
        render_on_observation_only=True,
        render_freq=0,
        log_action_steps=False,
    )

    pairs = [(i, int(s)) for i, s in enumerate(seeds)]
    slices = [pairs[i::n_envs] for i in range(n_envs)]
    ctx = mp.get_context("spawn")
    conns, procs = [], []

    t_all0 = time.perf_counter()
    for sl in slices:
        if not sl:
            continue
        p_c, c_c = ctx.Pipe()
        p = ctx.Process(target=_eval_worker, args=(c_c, task, copy.deepcopy(env_kwargs), sl))
        p.start()
        c_c.close()
        conns.append(p_c)
        procs.append(p)

    for c in conns:
        tag, payload = c.recv()
        if tag != "ready":
            raise RuntimeError(f"[{label}] worker startup failed: {tag} {payload}")
    t_startup = time.perf_counter() - t_all0

    t_eval0 = time.perf_counter()
    active = list(range(len(conns)))
    ep_gens: Dict[int, torch.Generator] = {}
    records: List[Dict[str, Any]] = []
    last_print = 0

    while active:
        waiting = []
        next_active = []
        for idx in active:
            tag, payload = conns[idx].recv()
            while tag == "done_ep":
                records.append(payload)
                ep_gens.pop(payload["ep_idx"], None)
                if len(records) - last_print >= 20 or len(records) == len(seeds):
                    succ_so_far = sum(1 for r in records if r["success"])
                    print(
                        f"  [{label}] {len(records):3d}/{len(seeds)} eps | SR={100.0*succ_so_far/len(records):5.1f}% "
                        f"({succ_so_far}/{len(records)}) | elapsed={time.perf_counter()-t_eval0:.1f}s",
                        flush=True,
                    )
                    last_print = len(records)
                tag, payload = conns[idx].recv()
            if tag == "obs":
                ep_idx, seed, obs = payload
                waiting.append((idx, ep_idx, obs))
                next_active.append(idx)
            elif tag == "finished":
                continue
            elif tag == "error":
                raise RuntimeError(f"[{label}] worker {idx} error: {payload}")
        if waiting:
            acts = sample_batch_per_episode_rng(
                actor,
                [o for _, _, o in waiting],
                [ep_i for _, ep_i, _ in waiting],
                ep_gens,
                base_sampling_seed=base_sampling_seed,
            )
            for (idx, _, _), act in zip(waiting, acts):
                conns[idx].send(("act", act))
        active = next_active

    t_eval = time.perf_counter() - t_eval0
    for c in conns:
        c.close()
    for p in procs:
        p.join(timeout=30)
    t_total = time.perf_counter() - t_all0

    records.sort(key=lambda r: r["ep_idx"])
    n_succ = sum(1 for r in records if r["success"])
    sr = 100.0 * n_succ / max(len(records), 1)
    return {
        "label": label,
        "rendering": render_cfg,
        "n_envs": n_envs,
        "n_episodes": len(records),
        "successes": n_succ,
        "success_rate_pct": round(sr, 2),
        "startup_sec": round(t_startup, 2),
        "eval_sec": round(t_eval, 2),
        "total_sec": round(t_total, 2),
        "total_min": round(t_total / 60.0, 2),
        "avg_steps_per_ep": round(float(np.mean([r["steps"] for r in records])), 1),
        "records": records,
    }


@torch.no_grad()
def measure_sigma_bc(
    actor: RAFEFPOActor,
    zarr_path: str,
    n_obs_samples: int = 32,
    n_latents: int = 16,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Measure pure-ODE action dispersion sigma_BC across M=16 independent x0 ~ N(0,I) per obs."""
    import zarr

    root = zarr.open(zarr_path, mode="r")
    pcs = root["data/point_cloud"]
    states = root["data/state"]
    ep_ends = [int(x) for x in root["meta/episode_ends"][:]]
    ep_starts = [0] + ep_ends[:-1]
    n_total = states.shape[0]
    n_obs_steps = int(actor.policy.n_obs_steps)

    # Pick n_obs_samples evenly spaced valid indices across the expert dataset
    indices = np.linspace(0, n_total - 1, n_obs_samples, dtype=int).tolist()
    obs_pc_list, obs_pos_list = [], []
    for idx in indices:
        # Find episode start so history padding doesn't cross episode boundary
        ep_s = 0
        for s, e in zip(ep_starts, ep_ends):
            if s <= idx < e:
                ep_s = s
                break
        frame_ids = [max(ep_s, idx - (n_obs_steps - 1 - k)) for k in range(n_obs_steps)]
        obs_pc_list.append(np.stack([np.asarray(pcs[f], dtype=np.float32) for f in frame_ids], axis=0))
        obs_pos_list.append(np.stack([np.asarray(states[f], dtype=np.float32) for f in frame_ids], axis=0))

    obs_t = {
        "point_cloud": torch.as_tensor(np.stack(obs_pc_list, axis=0), device=actor.device, dtype=torch.float32),
        "agent_pos": torch.as_tensor(np.stack(obs_pos_list, axis=0), device=actor.device, dtype=torch.float32),
    }

    features, plan = actor.encode(obs_t)  # [B, T_vis, C]
    B = features.shape[0]
    H, D = int(actor.policy.horizon), int(actor.policy.action_dim)
    start, end = actor.window

    gen = torch.Generator(device=actor.device).manual_seed(seed)
    norm_samples = []
    raw_samples = []
    dt = 1.0 / float(actor.inference_steps)

    for _ in range(n_latents):
        x = torch.randn((B, H, D), device=actor.device, dtype=torch.float32, generator=gen)
        for step in range(actor.inference_steps):
            t = torch.full((B,), step * dt, device=actor.device, dtype=torch.float32)
            x = x + actor.velocity(x, t, features, plan, dt=dt).float() * dt
            if actor.intermediate_clip is not None:
                x = x.clamp(-actor.intermediate_clip, actor.intermediate_clip)
        if actor.final_action_clip is not None:
            x = x.clamp(-actor.final_action_clip, actor.final_action_clip)
        raw = actor.policy.normalizer["action"].unnormalize(x)
        norm_samples.append(x[:, start:end].detach().cpu().numpy())
        raw_samples.append(raw[:, start:end].detach().cpu().numpy())

    # [M, B, H_exec, D]
    norm_arr = np.stack(norm_samples, axis=0)
    raw_arr = np.stack(raw_samples, axis=0)
    norm_std = norm_arr.std(axis=0, ddof=1)  # [B, H_exec, D]
    raw_std = raw_arr.std(axis=0, ddof=1)

    # First-step std vs full-horizon std
    return {
        "n_obs_samples": n_obs_samples,
        "n_latents_per_obs": n_latents,
        "exec_window": [start, end],
        "normalized_action_space": {
            "sigma_bc_mean": round(float(norm_std.mean()), 5),
            "sigma_bc_median": round(float(np.median(norm_std)), 5),
            "sigma_bc_p90": round(float(np.percentile(norm_std, 90)), 5),
            "sigma_bc_p95": round(float(np.percentile(norm_std, 95)), 5),
            "sigma_bc_max": round(float(norm_std.max()), 5),
            "sigma_bc_step0_mean": round(float(norm_std[:, 0, :].mean()), 5),
        },
        "raw_qpos_space": {
            "sigma_bc_mean": round(float(raw_std.mean()), 5),
            "sigma_bc_median": round(float(np.median(raw_std)), 5),
            "sigma_bc_p90": round(float(np.percentile(raw_std, 90)), 5),
            "sigma_bc_max": round(float(raw_std.max()), 5),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASK_SPECS.keys()))
    ap.add_argument("--small-ckpt", required=True)
    ap.add_argument("--orig-ckpt", required=True)
    ap.add_argument("--n-envs-default", type=int, default=16)
    ap.add_argument("--n-envs-rt", type=int, default=4)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    spec = TASK_SPECS[args.task]
    seeds_100 = load_val_seeds(args.task, 100)
    seeds_20 = seeds_100[:20]

    print(f"\n========== STAGE 2.2 EVAL: {args.task} (DiT-X-Small XYZ) ==========", flush=True)
    small_payload = load_payload(args.small_ckpt)
    small_policy, small_pcfg, small_key = load_policy(small_payload, "ema_model", "cuda:0")
    small_policy.eval()
    small_actor = RAFEFPOActor(
        small_policy, seed=0, inference_steps=None, final_action_clip=1.0, intermediate_clip=3.0
    ).eval()

    n_small_total = sum(p.numel() for p in small_policy.parameters())
    n_small_dit = sum(p.numel() for p in small_policy.model.parameters())
    n_small_enc = sum(p.numel() for p in small_policy.obs_encoder.parameters())
    ckpt_mib = Path(args.small_ckpt).stat().st_size / (1024 ** 2)
    print(
        f"[Small BC] ckpt={args.small_ckpt} ({ckpt_mib:.1f} MiB, key={small_key}) | "
        f"params={n_small_total/1e6:.3f}M (dit={n_small_dit/1e6:.3f}M, enc={n_small_enc/1e6:.3f}M) | "
        f"use_pc_color={small_policy.use_pc_color}",
        flush=True,
    )

    # 1. Measure sigma_BC on small BC
    sigma_small = measure_sigma_bc(small_actor, spec["zarr_path"])
    print(
        f"[sigma_BC Small] norm mean={sigma_small['normalized_action_space']['sigma_bc_mean']:.5f} "
        f"(med={sigma_small['normalized_action_space']['sigma_bc_median']:.5f}, "
        f"p90={sigma_small['normalized_action_space']['sigma_bc_p90']:.5f}) | "
        f"raw_qpos mean={sigma_small['raw_qpos_space']['sigma_bc_mean']:.5f}",
        flush=True,
    )

    # 2. 100 episodes under shader=default (parallel, no video)
    eval_default = run_parallel_eval(
        small_actor,
        args.task,
        seeds_100,
        render_cfg={"shader": "default", "samples_per_pixel": 1, "path_depth": 1, "denoiser": "none"},
        n_envs=args.n_envs_default,
        label=f"{args.task}/default_100ep",
    )

    # 3. First 20 episodes under shader=rt/32spp/depth=8/oidn (exact same seeds & per-ep RNG)
    eval_rt20 = run_parallel_eval(
        small_actor,
        args.task,
        seeds_20,
        render_cfg={"shader": "rt", "samples_per_pixel": 32, "path_depth": 8, "denoiser": "oidn"},
        n_envs=args.n_envs_rt,
        label=f"{args.task}/rt_20ep",
    )

    # Zero-domain-gap per-seed parity analysis on seeds[:20]
    def20 = {r["seed"]: r for r in eval_default["records"][:20]}
    rt20 = {r["seed"]: r for r in eval_rt20["records"]}
    both_succ = sum(1 for s in seeds_20 if def20[s]["success"] and rt20[s]["success"])
    both_fail = sum(1 for s in seeds_20 if (not def20[s]["success"]) and (not rt20[s]["success"]))
    def_only = sum(1 for s in seeds_20 if def20[s]["success"] and (not rt20[s]["success"]))
    rt_only = sum(1 for s in seeds_20 if (not def20[s]["success"]) and rt20[s]["success"])
    def20_sr = 100.0 * sum(1 for s in seeds_20 if def20[s]["success"]) / 20.0
    rt20_sr = eval_rt20["success_rate_pct"]
    parity = {
        "n_paired_seeds": 20,
        "default_first20_sr_pct": round(def20_sr, 2),
        "rt_first20_sr_pct": round(rt20_sr, 2),
        "sr_diff_default_minus_rt_pp": round(def20_sr - rt20_sr, 2),
        "exact_seed_agreement_count": both_succ + both_fail,
        "exact_seed_agreement_pct": round(100.0 * (both_succ + both_fail) / 20.0, 1),
        "both_success": both_succ,
        "both_fail": both_fail,
        "default_only_success": def_only,
        "rt_only_success": rt_only,
    }
    print(
        f"[Domain Gap Check {args.task}] default@20={def20_sr:.1f}% vs rt@20={rt20_sr:.1f}% "
        f"(diff={def20_sr-rt20_sr:+.1f}pp) | exact per-seed match={both_succ+both_fail}/20 "
        f"(both_succ={both_succ}, both_fail={both_fail}, def_only={def_only}, rt_only={rt_only})",
        flush=True,
    )

    del small_actor, small_policy, small_payload
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Measure sigma_BC on original 181M BC for direct comparison
    orig_payload = load_payload(args.orig_ckpt)
    orig_policy, _, orig_key = load_policy(orig_payload, "ema_model", "cuda:0")
    orig_policy.eval()
    orig_actor = RAFEFPOActor(
        orig_policy, seed=0, inference_steps=None, final_action_clip=1.0, intermediate_clip=3.0
    ).eval()
    sigma_orig = measure_sigma_bc(orig_actor, spec["zarr_path"])
    print(
        f"[sigma_BC Orig 181M] norm mean={sigma_orig['normalized_action_space']['sigma_bc_mean']:.5f} "
        f"(med={sigma_orig['normalized_action_space']['sigma_bc_median']:.5f}, "
        f"p90={sigma_orig['normalized_action_space']['sigma_bc_p90']:.5f}) | "
        f"raw_qpos mean={sigma_orig['raw_qpos_space']['sigma_bc_mean']:.5f}",
        flush=True,
    )

    out = {
        "task": args.task,
        "small_ckpt": args.small_ckpt,
        "small_ckpt_mib": round(ckpt_mib, 2),
        "small_params_M": {
            "total": round(n_small_total / 1e6, 3),
            "dit": round(n_small_dit / 1e6, 3),
            "dp3_encoder": round(n_small_enc / 1e6, 3),
        },
        "use_pc_color": False,
        "eval_default_100ep": {k: v for k, v in eval_default.items() if k != "records"},
        "eval_rt_20ep": {k: v for k, v in eval_rt20.items() if k != "records"},
        "rendering_domain_gap_20ep": parity,
        "sigma_bc_small": sigma_small,
        "sigma_bc_orig_181M": sigma_orig,
        "records_default_100ep": eval_default["records"],
        "records_rt_20ep": eval_rt20["records"],
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()

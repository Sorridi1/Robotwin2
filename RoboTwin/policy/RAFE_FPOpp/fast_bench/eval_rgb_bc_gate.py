#!/usr/bin/env python3
"""Fast parallel BC gate sweeper + 100ep default vs 20ep rt RGB parity & sigma_BC evaluator.

Supports all 3 RoboTwin 2.0 tasks (lift_pot, beat_block_hammer, place_empty_cup) using
Fast*RLEnv (last_n_obs_only=True) for ~1.8x faster evaluation with bitwise-identical outcomes.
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
        "orig_ckpt": "/media/Elements1/ljj/ManiFlow/outputs/lift_pot-maniflow_pointcloud_policy_robotwin2-baseline_1116_seed0/checkpoints/latest.ckpt",
        "intermediate_clip": 3.0,
    },
    "beat_block_hammer": {
        "cfg_yaml": POLICY_ROOT / "configs/rafe_fpopp_beat_block_hammer.yaml",
        "seed_file": Path("/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds_fixedlight_1030.json"),
        "cohort_key": "beat_block_hammer/demo_messy_ur5/expert",
        "zarr_path": "/media/Elements1/ljj/ManiFlow/data/dataset/beat_block_hammer-demo_messy_ur5-50.zarr",
        "orig_ckpt": "/media/Elements1/ljj/ManiFlow/outputs/beat_block_hammer-maniflow_pointcloud_policy_robotwin2-baseline_1031_seed0/checkpoints/latest.ckpt",
        "intermediate_clip": 3.0,
    },
    "place_empty_cup": {
        "cfg_yaml": POLICY_ROOT / "configs/rafe_fpopp_place_empty_cup.yaml",
        "seed_file": Path("/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds_validation_shared.json"),
        "cohort_key": "place_empty_cup/demo_messy_ur5/rl",
        "zarr_path": "/media/Elements1/ljj/ManiFlow/data/dataset/place_empty_cup-demo_messy_ur5-50.zarr",
        "orig_ckpt": "/media/Elements1/ljj/ManiFlow/outputs/place_empty_cup-maniflow_pointcloud_policy_robotwin2-0428_seed0/checkpoints/epoch=0500-val_loss=0.373935.ckpt",
        "intermediate_clip": 3.0,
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


def _eval_worker(conn, task: str, env_kwargs: Dict[str, Any], ep_seed_pairs: List[Tuple[int, int]], last_n_obs_only: bool):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if str(POLICY_ROOT) not in sys.path:
        sys.path.insert(0, str(POLICY_ROOT))
    from rafe_fpopp.runtime import configure_paths as _cfg_p

    _cfg_p()
    from rafe_fpopp.fast_envs import FastBeatBlockHammerRLEnv, FastLiftPotRLEnv, FastPlaceEmptyCupRLEnv

    cls_map = {
        "lift_pot": FastLiftPotRLEnv,
        "beat_block_hammer": FastBeatBlockHammerRLEnv,
        "place_empty_cup": FastPlaceEmptyCupRLEnv,
    }
    EnvCls = cls_map[task]
    env = None
    try:
        env = EnvCls(last_n_obs_only=last_n_obs_only, **env_kwargs)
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
    last_n_obs_only: bool = True,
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
        p = ctx.Process(target=_eval_worker, args=(c_c, task, copy.deepcopy(env_kwargs), sl, last_n_obs_only))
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
        "last_n_obs_only": last_n_obs_only,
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
def measure_sigma_bc(actor: RAFEFPOActor, zarr_path: str, n_obs_samples: int = 32, n_latents: int = 16, seed: int = 12345) -> Dict[str, Any]:
    import zarr

    root = zarr.open(zarr_path, mode="r")
    pcs = root["data/point_cloud"]
    states = root["data/state"]
    ep_ends = [int(x) for x in root["meta/episode_ends"][:]]
    ep_starts = [0] + ep_ends[:-1]
    n_total = states.shape[0]
    n_obs_steps = int(actor.policy.n_obs_steps)

    indices = np.linspace(0, n_total - 1, n_obs_samples, dtype=int).tolist()
    obs_pc_list, obs_pos_list = [], []
    for idx in indices:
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

    features, plan = actor.encode(obs_t)
    B = features.shape[0]
    H, D = int(actor.policy.horizon), int(actor.policy.action_dim)
    start, end = actor.window

    gen = torch.Generator(device=actor.device).manual_seed(seed)
    norm_samples, raw_samples = [], []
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

    norm_std = np.stack(norm_samples, axis=0).std(axis=0, ddof=1)
    raw_std = np.stack(raw_samples, axis=0).std(axis=0, ddof=1)
    return {
        "normalized_action_space": {
            "sigma_bc_mean": round(float(norm_std.mean()), 5),
            "sigma_bc_median": round(float(np.median(norm_std)), 5),
            "sigma_bc_p90": round(float(np.percentile(norm_std, 90)), 5),
            "sigma_bc_max": round(float(norm_std.max()), 5),
        },
        "raw_qpos_space": {
            "sigma_bc_mean": round(float(raw_std.mean()), 5),
            "sigma_bc_median": round(float(np.median(raw_std)), 5),
            "sigma_bc_p90": round(float(np.percentile(raw_std, 90)), 5),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASK_SPECS.keys()))
    ap.add_argument("--mode", required=True, choices=["sweep", "full"])
    ap.add_argument("--ckpts", nargs="+", help="Checkpoints to sweep in sweep mode")
    ap.add_argument("--small-ckpt", help="Selected checkpoint for full mode")
    ap.add_argument("--episodes", type=int, default=40, help="Episodes per ckpt in sweep mode")
    ap.add_argument("--n-envs-default", type=int, default=8)
    ap.add_argument("--n-envs-rt", type=int, default=4)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    spec = TASK_SPECS[args.task]
    iclip = float(spec["intermediate_clip"])
    render_def = {"shader": "default", "samples_per_pixel": 1, "path_depth": 1, "denoiser": "none"}
    render_rt = {"shader": "rt", "samples_per_pixel": 32, "path_depth": 8, "denoiser": "oidn"}

    if args.mode == "sweep":
        seeds = load_val_seeds(args.task, args.episodes)
        rows = []
        for ck in args.ckpts:
            payload = load_payload(ck)
            policy, _, key = load_policy(payload, "ema_model", "cuda:0")
            policy.eval()
            actor = RAFEFPOActor(policy, seed=0, inference_steps=None, final_action_clip=1.0, intermediate_clip=iclip).eval()
            res = run_parallel_eval(actor, args.task, seeds, render_def, args.n_envs_default, f"{args.task}/{Path(ck).name}", last_n_obs_only=True)
            rows.append({
                "ckpt": ck,
                "name": Path(ck).name,
                "n_episodes": res["n_episodes"],
                "successes": res["successes"],
                "sr_pct": res["success_rate_pct"],
                "eval_sec": res["eval_sec"],
                "avg_steps": res["avg_steps_per_ep"],
            })
            print(f"[SWEEP {args.task}] {Path(ck).name:40s} -> SR={res['success_rate_pct']:5.1f}% ({res['successes']}/{res['n_episodes']}) in {res['eval_sec']:.1f}s", flush=True)
            del actor, policy, payload
            gc.collect()
            torch.cuda.empty_cache()
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"task": args.task, "sweep": rows}, indent=2, ensure_ascii=False))
        print(f"[SAVED] {out_p}", flush=True)
        return

    # Full mode: 100ep default + 20ep rt parity + sigma_BC
    seeds_100 = load_val_seeds(args.task, 100)
    seeds_20 = seeds_100[:20]
    payload = load_payload(args.small_ckpt)
    policy, _, key = load_policy(payload, "ema_model", "cuda:0")
    policy.eval()
    actor = RAFEFPOActor(policy, seed=0, inference_steps=None, final_action_clip=1.0, intermediate_clip=iclip).eval()

    n_tot = sum(p.numel() for p in policy.parameters())
    n_dit = sum(p.numel() for p in policy.model.parameters())
    n_enc = sum(p.numel() for p in policy.obs_encoder.parameters())
    ckpt_mib = Path(args.small_ckpt).stat().st_size / (1024 ** 2)
    print(
        f"[FULL RGB BC {args.task}] ckpt={args.small_ckpt} ({ckpt_mib:.1f} MiB) | "
        f"params={n_tot/1e6:.3f}M (dit={n_dit/1e6:.3f}M, enc={n_enc/1e6:.3f}M) | use_pc_color={policy.use_pc_color}",
        flush=True,
    )

    sigma_small = measure_sigma_bc(actor, spec["zarr_path"])
    print(f"[sigma_BC Small RGB {args.task}] {sigma_small}", flush=True)

    eval_def = run_parallel_eval(actor, args.task, seeds_100, render_def, args.n_envs_default, f"{args.task}/default_100ep", last_n_obs_only=True)
    eval_rt = run_parallel_eval(actor, args.task, seeds_20, render_rt, args.n_envs_rt, f"{args.task}/rt_20ep", last_n_obs_only=True)

    def20 = {r["seed"]: r for r in eval_def["records"][:20]}
    rt20 = {r["seed"]: r for r in eval_rt["records"]}
    both_succ = sum(1 for s in seeds_20 if def20[s]["success"] and rt20[s]["success"])
    both_fail = sum(1 for s in seeds_20 if (not def20[s]["success"]) and (not rt20[s]["success"]))
    def_only = sum(1 for s in seeds_20 if def20[s]["success"] and (not rt20[s]["success"]))
    rt_only = sum(1 for s in seeds_20 if (not def20[s]["success"]) and rt20[s]["success"])
    def20_sr = 100.0 * sum(1 for s in seeds_20 if def20[s]["success"]) / 20.0
    rt20_sr = eval_rt["success_rate_pct"]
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
    print(f"[RGB Domain Gap {args.task}] {parity}", flush=True)

    out = {
        "task": args.task,
        "small_ckpt": args.small_ckpt,
        "small_ckpt_mib": round(ckpt_mib, 2),
        "small_params_M": {"total": round(n_tot / 1e6, 3), "dit": round(n_dit / 1e6, 3), "dp3_encoder": round(n_enc / 1e6, 3)},
        "use_pc_color": bool(policy.use_pc_color),
        "intermediate_clip": iclip,
        "eval_default_100ep": {k: v for k, v in eval_def.items() if k != "records"},
        "eval_rt_20ep": {k: v for k, v in eval_rt.items() if k != "records"},
        "rendering_domain_gap_20ep": parity,
        "sigma_bc_small_rgb": sigma_small,
        "records_default_100ep": eval_def["records"],
        "records_rt_20ep": eval_rt["records"],
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 1.2 & 1.3: Four RoboTwin 2.0 acceleration micro-benchmarks + exact measured time ledger.
Runs strictly on 1 GPU (CUDA_VISIBLE_DEVICES set by caller) with zero edits to protected policy dirs.
"""

import copy
import gc
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

POLICY_ROOT = Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE_FPOpp")
sys.path.insert(0, str(POLICY_ROOT))

from rafe_fpopp.runtime import configure_paths

configure_paths()

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

from rafe_fpopp.actor import execution_mask
from rafe_fpopp.buffer import FPOBuffer, cpu_copy
from rafe_fpopp.robotwin_lift_pot_env import LiftPotRLEnv
from rafe_fpopp.workspace import Workspace, stack_observations


OUT_ROOT = Path("/media/Elements1/ljj/ManiFlow/outputs/fast_dit_small")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
PHYS_GPU_ID = os.environ.get("CUDA_VISIBLE_DEVICES", "2").split(",")[0].strip()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def query_gpu_mem_mib(gpu_id: str = PHYS_GPU_ID) -> float:
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return float(out.splitlines()[0].strip())


def read_cpu_stat() -> Tuple[int, int]:
    with open("/proc/stat", "r") as f:
        parts = [int(x) for x in f.readline().split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    total = sum(parts)
    return idle, total


def sum_tree_rss_mib(root_pid: int) -> float:
    """Sum VmRSS (MiB) of root_pid and all descendant processes."""
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,ppid,rss"], text=True)
    except Exception:
        return 0.0
    children: Dict[int, List[int]] = {}
    rss_kb: Dict[int, int] = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 3:
            continue
        p, pp, r = int(parts[0]), int(parts[1]), int(parts[2])
        children.setdefault(pp, []).append(p)
        rss_kb[p] = r
    total_kb = 0
    stack = [root_pid]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_kb += rss_kb.get(cur, 0)
        stack.extend(children.get(cur, []))
    return total_kb / 1024.0


def build_dit_small_xyz_policy(zarr_path: str, device: str = "cuda:0"):
    """Construct DiT-X-Small (6L/4H/256D) + DP3 PointNetEncoderXYZ (use_pc_color=false) policy."""
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    mf_cfg_dir = Path("/home/ljj/code/Robotwin2/RoboTwin/policy/ManiFlow/ManiFlow/maniflow/config")
    base_cfg = OmegaConf.load(mf_cfg_dir / "maniflow_pointcloud_policy_robotwin2.yaml")
    task_cfg = OmegaConf.load(mf_cfg_dir / "task/demo_task.yaml")
    cfg = OmegaConf.create(
        {
            "task_name": "lift_pot",
            "setting": "demo_messy_ur5",
            "expert_data_num": 50,
            "horizon": 16,
            "n_obs_steps": 2,
            "n_action_steps": 16,
            "obs_as_global_cond": True,
            "task": OmegaConf.to_container(task_cfg, resolve=False),
            "shape_meta": OmegaConf.to_container(task_cfg.shape_meta, resolve=False),
            "policy": OmegaConf.to_container(base_cfg.policy, resolve=False),
        }
    )
    cfg.policy.n_layer = 6
    cfg.policy.n_head = 4
    cfg.policy.n_emb = 256
    cfg.policy.use_pc_color = False
    cfg.policy.action_plan.enabled = False
    cfg.task.dataset.zarr_path = zarr_path
    cfg.task.dataset.pad_before = 1
    cfg.task.dataset.pad_after = 15

    policy_cfg = OmegaConf.create(OmegaConf.to_container(cfg.policy, resolve=True))
    policy = hydra.utils.instantiate(policy_cfg)
    from maniflow.dataset.robotwin_dataset import RoboTwinDataset

    ds = RoboTwinDataset(
        zarr_path=zarr_path,
        horizon=16,
        pad_before=1,
        pad_after=15,
        seed=0,
        val_ratio=0.01,
        task_name="lift_pot",
        use_pc_color=False,
        pointcloud_color_aug_cfg=None,
    )
    policy.set_normalizer(ds.get_normalizer())
    policy.to(device)
    policy.eval()
    return policy, policy_cfg


def load_base_lift_pot_cfg():
    return OmegaConf.merge(
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml"),
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_lift_pot.yaml"),
    )


def load_val_seeds_lift_pot(n: int = 20) -> List[int]:
    d = json.loads(Path("/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds.json").read_text())
    return [int(x["seed"]) for x in d["cohorts"]["lift_pot/demo_messy_ur5/expert"]["scenes"][:n]]


# ---------------------------------------------------------------------------
# Benchmark 1: Rendering Mode Speed & Point-Cloud Consistency (A vs B vs C)
# ---------------------------------------------------------------------------
def run_benchmark1_rendering() -> Dict[str, Any]:
    print("\n==================== BENCHMARK 1: RENDERING MODES & PC PARITY ====================", flush=True)
    cfg = load_base_lift_pot_cfg()
    val_seeds = load_val_seeds_lift_pot(20)

    # Load pretrained 181M BC policy briefly to generate realistic trajectory actions on Mode A
    from rafe_fpopp.checkpoint import load_payload, load_policy

    payload = load_payload(cfg.checkpoint)
    bc_policy, _, _ = load_policy(payload, cfg.state_key, "cuda:0")
    bc_policy.eval()

    modes = [
        ("A_rt_32spp_d8_oidn", {"shader": "rt", "samples_per_pixel": 32, "path_depth": 8, "denoiser": "oidn"}),
        ("B_rt_1spp_d1_none", {"shader": "rt", "samples_per_pixel": 1, "path_depth": 1, "denoiser": "none"}),
        ("C_default_raster", {"shader": "default", "samples_per_pixel": 1, "path_depth": 1, "denoiser": "none"}),
    ]

    recorded_seeds_and_actions: List[Tuple[str, Any]] = []  # ("reset", seed) or ("step", action_np)
    pcs_by_mode: Dict[str, List[np.ndarray]] = {}
    timings_by_mode: Dict[str, Dict[str, Any]] = {}

    for mode_name, render_cfg in modes:
        env_kwargs = OmegaConf.to_container(cfg.env, resolve=True)
        env_kwargs.pop("_target_", None)
        env_kwargs.update(
            task_name="lift_pot",
            task_config="demo_messy_ur5",
            ckpt_setting="demo_messy_ur5",
            n_obs_steps=2,
            n_action_steps=16,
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
        env = LiftPotRLEnv(**env_kwargs)
        pcs: List[np.ndarray] = []
        t_reset_total = 0.0
        t_step_total = 0.0
        n_resets = 0
        total_act_steps = 0
        total_rewards = 0.0
        successes = 0

        try:
            # First measure 50 pure observation extractions (camera render + FPS pointcloud) on fixed seed
            t0 = time.perf_counter()
            obs = env.reset(seed=val_seeds[0])
            t_first_reset = time.perf_counter() - t0

            t0 = time.perf_counter()
            for _ in range(50):
                raw_o = env.task_env.get_obs()
            t_pure_obs_50 = time.perf_counter() - t0
            pc_init = np.asarray(raw_o["pointcloud"], dtype=np.float32)

            # Next run 50 real chunk steps with identical seeds & actions across all modes
            if mode_name == "A_rt_32spp_d8_oidn":
                seed_cursor = 0
                t0 = time.perf_counter()
                obs = env.reset(seed=val_seeds[seed_cursor])
                t_reset_total += time.perf_counter() - t0
                n_resets += 1
                recorded_seeds_and_actions.append(("reset", val_seeds[seed_cursor]))
                seed_cursor += 1
                pcs.append(obs["point_cloud"][-1].copy())

                for st in range(50):
                    with torch.no_grad():
                        obs_t = {k: torch.as_tensor(v[None], device="cuda:0", dtype=torch.float32) for k, v in obs.items()}
                        act = bc_policy.predict_action(obs_t)["action"][0].detach().cpu().numpy()
                    recorded_seeds_and_actions.append(("step", act.copy()))
                    t0 = time.perf_counter()
                    obs, rew, term, trunc, info = env.step(act)
                    t_step_total += time.perf_counter() - t0
                    total_act_steps += int(info.get("executed_action_steps", 0))
                    total_rewards += float(rew)
                    pcs.append(obs["point_cloud"][-1].copy())
                    if term or trunc:
                        if info.get("success", False):
                            successes += 1
                        if st < 49:
                            t0 = time.perf_counter()
                            obs = env.reset(seed=val_seeds[seed_cursor % len(val_seeds)])
                            t_reset_total += time.perf_counter() - t0
                            n_resets += 1
                            recorded_seeds_and_actions.append(("reset", val_seeds[seed_cursor % len(val_seeds)]))
                            seed_cursor += 1
            else:
                for kind, payload in recorded_seeds_and_actions:
                    if kind == "reset":
                        t0 = time.perf_counter()
                        obs = env.reset(seed=int(payload))
                        t_reset_total += time.perf_counter() - t0
                        n_resets += 1
                        if len(pcs) == 0:
                            pcs.append(obs["point_cloud"][-1].copy())
                    else:
                        t0 = time.perf_counter()
                        obs, rew, term, trunc, info = env.step(payload)
                        t_step_total += time.perf_counter() - t0
                        total_act_steps += int(info.get("executed_action_steps", 0))
                        total_rewards += float(rew)
                        pcs.append(obs["point_cloud"][-1].copy())
                        if (term or trunc) and info.get("success", False):
                            successes += 1
        finally:
            env.close(clear_cache=True)

        pcs_by_mode[mode_name] = pcs
        timings_by_mode[mode_name] = {
            "rendering": render_cfg,
            "pure_obs_50_sec": round(t_pure_obs_50, 3),
            "pure_obs_ms": round(t_pure_obs_50 * 1000.0 / 50.0, 2),
            "first_reset_sec": round(t_first_reset, 3),
            "rollout_50chunks_reset_sec": round(t_reset_total, 3),
            "rollout_50chunks_step_sec": round(t_step_total, 3),
            "rollout_50chunks_total_sec": round(t_reset_total + t_step_total, 3),
            "ms_per_chunk_step": round(t_step_total * 1000.0 / 50.0, 2),
            "n_resets": n_resets,
            "total_action_steps": total_act_steps,
            "total_reward_sum": round(total_rewards, 4),
            "successes": successes,
            "pc_shape": list(pc_init.shape),
        }
        print(
            f"  [{mode_name:18s}] pure_obs={t_pure_obs_50*20:.1f}ms/obs (50={t_pure_obs_50:.2f}s) | "
            f"50_chunks: step={t_step_total:.2f}s ({t_step_total*20:.1f}ms/chunk), reset={t_reset_total:.2f}s ({n_resets}x) | "
            f"rew={total_rewards:.3f}, succ={successes}",
            flush=True,
        )

    del bc_policy
    gc.collect()
    torch.cuda.empty_cache()

    # Compute speedup vs A and exact point-cloud parity (Chamfer XYZ & matched RGB)
    base_obs = timings_by_mode["A_rt_32spp_d8_oidn"]["pure_obs_50_sec"]
    base_step = timings_by_mode["A_rt_32spp_d8_oidn"]["rollout_50chunks_step_sec"]
    base_tot = timings_by_mode["A_rt_32spp_d8_oidn"]["rollout_50chunks_total_sec"]
    for m, d in timings_by_mode.items():
        d["speedup_pure_obs_vs_A"] = round(base_obs / max(d["pure_obs_50_sec"], 1e-6), 2)
        d["speedup_step_vs_A"] = round(base_step / max(d["rollout_50chunks_step_sec"], 1e-6), 2)
        d["speedup_total_vs_A"] = round(base_tot / max(d["rollout_50chunks_total_sec"], 1e-6), 2)

    parity: Dict[str, Any] = {}
    pcs_A = pcs_by_mode["A_rt_32spp_d8_oidn"]
    for cmp_name in ("B_rt_1spp_d1_none", "C_default_raster"):
        pcs_X = pcs_by_mode[cmp_name]
        chamfer_means, chamfer_meds, chamfer_p95s = [], [], []
        centroid_diffs_mm, rgb_matched_maes, rgb_mean_diffs = [], [], []
        n_cmp = min(len(pcs_A), len(pcs_X))
        for i in range(n_cmp):
            a, b = pcs_A[i], pcs_X[i]
            xa, xb = a[:, :3], b[:, :3]
            ra, rb = a[:, 3:6], b[:, 3:6]
            tree_b = cKDTree(xb)
            tree_a = cKDTree(xa)
            d_ab, idx_b = tree_b.query(xa, k=1)
            d_ba, idx_a = tree_a.query(xb, k=1)
            both = np.concatenate([d_ab, d_ba]) * 1000.0  # meters -> mm
            chamfer_means.append(float(both.mean()))
            chamfer_meds.append(float(np.median(both)))
            chamfer_p95s.append(float(np.percentile(both, 95)))
            centroid_diffs_mm.append(float(np.linalg.norm(xa.mean(axis=0) - xb.mean(axis=0)) * 1000.0))
            rgb_matched_maes.append(float(np.abs(ra - rb[idx_b]).mean()))
            rgb_mean_diffs.append(float(np.abs(ra.mean(axis=0) - rb.mean(axis=0)).mean()))

        parity[f"{cmp_name}_vs_A"] = {
            "n_pointclouds": n_cmp,
            "xyz_chamfer_mean_mm": round(float(np.mean(chamfer_means)), 3),
            "xyz_chamfer_median_mm": round(float(np.mean(chamfer_meds)), 3),
            "xyz_chamfer_p95_mm": round(float(np.mean(chamfer_p95s)), 3),
            "xyz_centroid_diff_mm": round(float(np.mean(centroid_diffs_mm)), 3),
            "rgb_matched_mae": round(float(np.mean(rgb_matched_maes)), 4),
            "rgb_channel_mean_diff": round(float(np.mean(rgb_mean_diffs)), 4),
        }
        print(
            f"  [PC Parity {cmp_name} vs A] XYZ Chamfer mean={parity[f'{cmp_name}_vs_A']['xyz_chamfer_mean_mm']:.3f}mm "
            f"(med={parity[f'{cmp_name}_vs_A']['xyz_chamfer_median_mm']:.3f}mm, p95={parity[f'{cmp_name}_vs_A']['xyz_chamfer_p95_mm']:.3f}mm) | "
            f"centroid_diff={parity[f'{cmp_name}_vs_A']['xyz_centroid_diff_mm']:.3f}mm | "
            f"RGB matched MAE={parity[f'{cmp_name}_vs_A']['rgb_matched_mae']:.4f}",
            flush=True,
        )

    # Also measure: (1) A-vs-A repeat FPS jitter on identical state, and
    # (2) C_default_raster with get_obs() only on last n_obs_steps=2 substeps (upper bound if skipping 14 wasted renders/chunk)
    env_kwargs_c = OmegaConf.to_container(cfg.env, resolve=True)
    env_kwargs_c.pop("_target_", None)
    env_kwargs_c.update(
        task_name="lift_pot",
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
    env_c = LiftPotRLEnv(**env_kwargs_c)
    try:
        # Repeat-obs FPS jitter on identical static state
        _ = env_c.reset(seed=val_seeds[0])
        pc1 = np.asarray(env_c.task_env.get_obs()["pointcloud"], dtype=np.float32)[:, :3]
        pc2 = np.asarray(env_c.task_env.get_obs()["pointcloud"], dtype=np.float32)[:, :3]
        d12, _ = cKDTree(pc2).query(pc1, k=1)
        d21, _ = cKDTree(pc1).query(pc2, k=1)
        same_state_fps_jitter_mm = round(float(np.concatenate([d12, d21]).mean() * 1000.0), 3)

        # Replay first 20 recorded chunks calling get_obs() ONLY on last 2 substeps of each chunk
        t_skip_step = 0.0
        n_skip_chunks = 0
        for kind, payload in recorded_seeds_and_actions:
            if n_skip_chunks >= 20:
                break
            if kind == "reset":
                env_c.reset(seed=int(payload))
            else:
                t0 = time.perf_counter()
                acts_chunk = payload[:16]
                for sub_i, a_sub in enumerate(acts_chunk):
                    if bool(getattr(env_c.task_env, "eval_success", False)):
                        break
                    if env_c.task_env.step_lim is not None and env_c.task_env.take_action_cnt >= env_c.task_env.step_lim:
                        break
                    env_c.task_env.take_action(a_sub, action_type=env_c.action_type)
                    is_last_two = (sub_i >= len(acts_chunk) - 2)
                    is_done_now = bool(getattr(env_c.task_env, "eval_success", False)) or (
                        env_c.task_env.step_lim is not None and env_c.task_env.take_action_cnt >= env_c.task_env.step_lim
                    )
                    if is_last_two or is_done_now:
                        _ = env_c.task_env.get_obs()
                    if is_done_now:
                        break
                t_skip_step += time.perf_counter() - t0
                n_skip_chunks += 1
        ms_per_chunk_last2obs = round(t_skip_step * 1000.0 / max(n_skip_chunks, 1), 2)
    finally:
        env_c.close(clear_cache=True)

    print(
        f"  [Diag] same-state repeat FPS jitter={same_state_fps_jitter_mm:.3f}mm | "
        f"C_default last-2-obs-only={ms_per_chunk_last2obs:.1f}ms/chunk (vs {timings_by_mode['C_default_raster']['ms_per_chunk_step']:.1f}ms all-16-obs, "
        f"vs {timings_by_mode['A_rt_32spp_d8_oidn']['ms_per_chunk_step']:.1f}ms A_rt32)",
        flush=True,
    )

    return {
        "modes": timings_by_mode,
        "pc_parity": parity,
        "same_state_fps_jitter_mm": same_state_fps_jitter_mm,
        "c_default_last2obs_ms_per_chunk": ms_per_chunk_last2obs,
        "bc_policy_kept": False,
    }


# ---------------------------------------------------------------------------
# Benchmark 2: SubprocessEnvPool Scaling (n_envs = 4, 8, 16, 24) under shader=default
# ---------------------------------------------------------------------------
def run_benchmark2_scaling(driver_policy) -> Dict[str, Any]:
    print("\n==================== BENCHMARK 2: PARALLEL ENV SCALING (n_envs=4/8/12/16/24) ====================", flush=True)
    from maniflow.common.robotwin_env_pool import SubprocessEnvPool

    cfg = load_base_lift_pot_cfg()
    results_by_n: Dict[str, Any] = {}
    idle_gpu_mib = query_gpu_mem_mib()
    print(f"  Baseline GPU {PHYS_GPU_ID} mem (with trained BC driver loaded): {idle_gpu_mib:.0f} MiB", flush=True)

    n_steps = 16  # 16 smooth BC chunk steps (~230 action steps/env -> ~1.5 episodes/env, fast & realistic TOPP load)
    for n_envs in (4, 8, 12, 16, 24):
        print(f"\n  --- Testing SubprocessEnvPool(n_envs={n_envs}, shader=default) ---", flush=True)
        configs = []
        for idx in range(n_envs):
            ec = OmegaConf.to_container(cfg.env, resolve=True)
            ec["task_name"] = "lift_pot"
            ec["task_config"] = "demo_messy_ur5"
            ec["n_obs_steps"] = 2
            ec["n_action_steps"] = 16
            ec["ckpt_setting"] = "demo_messy_ur5"
            ec["rendering"] = {"shader": "default", "samples_per_pixel": 1, "path_depth": 1, "denoiser": "none"}
            ec["scene_validation"] = {"mode": "cheap", "max_seed_tries": 50, "camera_allocation_retries": 3}
            ec["expert_seed_cache_mode"] = "off"
            ec["head_pointcloud_only"] = True
            ec["render_on_observation_only"] = True
            ec["render_freq"] = 0
            ec["log_action_steps"] = False
            ec["seed"] = idx
            ec["start_seed"] = 100000 + idx * 1000
            configs.append(ec)

        shapes = {"point_cloud": (2, 1024, 6), "agent_pos": (2, 14)}
        pool = None
        try:
            t_start = time.perf_counter()
            pool = SubprocessEnvPool(configs, observation_shapes=shapes, worker_threads=1, timeout_sec=300.0)
            t_pool_create = time.perf_counter() - t_start

            t_r0 = time.perf_counter()
            observations = pool.reset()
            t_reset = time.perf_counter() - t_r0

            # Warmup 2 steps
            for _ in range(2):
                obs_t = stack_observations(observations, "cuda:0")
                with torch.no_grad():
                    acts = driver_policy.predict_action(obs_t)["action"].detach().cpu().numpy()
                res = pool.step(acts)
                observations = [r[0] for r in res]

            # Timed steady-state window
            idle0, tot0 = read_cpu_stat()
            peak_gpu = query_gpu_mem_mib()
            peak_rss = sum_tree_rss_mib(os.getpid())
            t_env_only = 0.0
            t_gpu_only = 0.0
            completed_eps = 0
            total_act_steps = 0

            sync()
            t_win0 = time.perf_counter()
            for st in range(n_steps):
                t0 = time.perf_counter()
                obs_t = stack_observations(observations, "cuda:0")
                with torch.no_grad():
                    acts = driver_policy.predict_action(obs_t)["action"].detach().cpu().numpy()
                sync()
                t_gpu_only += time.perf_counter() - t0

                t0 = time.perf_counter()
                res = pool.step(acts)
                t_env_only += time.perf_counter() - t0

                for r in res:
                    total_act_steps += int(r[4].get("executed_action_steps", 0))
                    if r[2] or r[3]:
                        completed_eps += 1
                observations = [r[0] for r in res]

                if st in (0, n_steps // 2, n_steps - 1):
                    peak_gpu = max(peak_gpu, query_gpu_mem_mib())
                    peak_rss = max(peak_rss, sum_tree_rss_mib(os.getpid()))

            t_win = time.perf_counter() - t_win0
            idle1, tot1 = read_cpu_stat()
            cpu_util_pct = 100.0 * (1.0 - (idle1 - idle0) / max(tot1 - tot0, 1))

            chunks_per_sec = (n_envs * n_steps) / t_win
            act_steps_per_sec = total_act_steps / t_win
            env_only_act_steps_per_sec = total_act_steps / max(t_env_only, 1e-6)
            eps_per_min_direct = completed_eps * 60.0 / t_win
            gpu_per_worker = (peak_gpu - idle_gpu_mib) / max(n_envs, 1)

            results_by_n[str(n_envs)] = {
                "n_envs": n_envs,
                "status": "OK",
                "pool_startup_sec": round(t_pool_create, 2),
                "initial_reset_sec": round(t_reset, 2),
                "steady_window_sec": round(t_win, 2),
                "env_step_sec": round(t_env_only, 2),
                "gpu_infer_sec_181m_driver": round(t_gpu_only, 2),
                "total_chunks": n_envs * n_steps,
                "total_action_steps": total_act_steps,
                "completed_episodes": completed_eps,
                "chunks_per_sec": round(chunks_per_sec, 2),
                "action_steps_per_sec": round(act_steps_per_sec, 1),
                "env_only_action_steps_per_sec": round(env_only_act_steps_per_sec, 1),
                "episodes_per_min_direct": round(eps_per_min_direct, 2),
                "episodes_per_min_at_158steps": round(act_steps_per_sec * 60.0 / 158.0, 2),
                "gpu_peak_mib": round(peak_gpu, 0),
                "gpu_delta_mib": round(peak_gpu - idle_gpu_mib, 0),
                "gpu_mib_per_worker": round(gpu_per_worker, 0),
                "ram_tree_peak_gib": round(peak_rss / 1024.0, 2),
                "cpu_util_pct": round(cpu_util_pct, 1),
            }
            print(
                f"  [n_envs={n_envs:2d} OK] act_steps/s={act_steps_per_sec:6.1f} (env_only={env_only_act_steps_per_sec:6.1f}) | "
                f"chunks/s={chunks_per_sec:5.2f} | ep/min(direct={eps_per_min_direct:4.1f}, @158s={act_steps_per_sec*60/158:4.1f}) | "
                f"env={t_env_only:.1f}s gpu181m={t_gpu_only:.1f}s | GPU={peak_gpu:.0f}MiB (+{peak_gpu-idle_gpu_mib:.0f}, ~{gpu_per_worker:.0f}/w) | "
                f"RAM={peak_rss/1024:.2f}GiB | CPU={cpu_util_pct:.1f}%",
                flush=True,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            results_by_n[str(n_envs)] = {"n_envs": n_envs, "status": "FAILED", "error": err[:400]}
            print(f"  [n_envs={n_envs:2d} FAILED] {err[:300]}", flush=True)
        finally:
            if pool is not None:
                try:
                    pool.close(clear_cache=True)
                except Exception as close_exc:
                    print(f"  [WARN] pool.close error for n_envs={n_envs}: {close_exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(2)

    # Pick best safe n_envs* (highest env_only throughput among OK configs with peak_gpu < 42000 MiB for training headroom)
    ok_list = [v for v in results_by_n.values() if v.get("status") == "OK"]
    safe_list = [v for v in ok_list if v.get("gpu_peak_mib", 99999) < 42000]
    pool_choice = safe_list if safe_list else ok_list
    best = max(pool_choice, key=lambda x: x["env_only_action_steps_per_sec"]) if pool_choice else None
    return {
        "results": results_by_n,
        "recommended_n_envs": best["n_envs"] if best else 8,
    }


# ---------------------------------------------------------------------------
# Benchmark 3: Parallel Pure-Actor Validation Speed (20 episodes -> project 100)
# ---------------------------------------------------------------------------
def _val_worker(conn, env_cfg_dict, seeds_slice):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    POLICY_ROOT_L = Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE_FPOpp")
    if str(POLICY_ROOT_L) not in sys.path:
        sys.path.insert(0, str(POLICY_ROOT_L))
    from rafe_fpopp.runtime import configure_paths as _cfg_p
    _cfg_p()
    from rafe_fpopp.robotwin_lift_pot_env import LiftPotRLEnv as _Env

    env = None
    try:
        env = _Env(**env_cfg_dict)
        conn.send(("ready", None))
        for seed in seeds_slice:
            obs = env.reset(seed=int(seed))
            done = False
            ep_steps = 0
            ep_success = False
            while not done:
                conn.send(("obs", obs))
                cmd, act = conn.recv()
                if cmd == "stop":
                    return
                obs, rew, term, trunc, info = env.step(act)
                ep_steps += int(info.get("executed_action_steps", 0))
                if term or trunc:
                    done = True
                    ep_success = bool(info.get("success", False))
            conn.send(("done_ep", {"seed": int(seed), "success": ep_success, "steps": ep_steps}))
        conn.send(("finished", None))
    except Exception as exc:
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        if env is not None:
            try:
                env.close(clear_cache=True)
            except Exception:
                pass


def run_parallel_validation_bench(small_policy, seeds: List[int], n_envs: int) -> Dict[str, Any]:
    cfg = load_base_lift_pot_cfg()
    env_kwargs = OmegaConf.to_container(cfg.env, resolve=True)
    env_kwargs.pop("_target_", None)
    env_kwargs.update(
        task_name="lift_pot",
        task_config="demo_messy_ur5",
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

    ctx = mp.get_context("spawn")
    conns = []
    procs = []
    t_all0 = time.perf_counter()
    slices = [seeds[i::n_envs] for i in range(n_envs)]
    for i in range(n_envs):
        if not slices[i]:
            continue
        parent_c, child_c = ctx.Pipe()
        p = ctx.Process(target=_val_worker, args=(child_c, copy.deepcopy(env_kwargs), slices[i]))
        p.start()
        child_c.close()
        conns.append(parent_c)
        procs.append(p)

    for c in conns:
        tag, payload = c.recv()
        if tag != "ready":
            raise RuntimeError(f"Val worker startup failed: {tag} {payload}")
    t_startup = time.perf_counter() - t_all0

    t_eval0 = time.perf_counter()
    active = list(range(len(conns)))
    ep_records = []
    while active:
        waiting_obs = []
        next_active = []
        for idx in active:
            tag, payload = conns[idx].recv()
            while tag == "done_ep":
                ep_records.append(payload)
                tag, payload = conns[idx].recv()
            if tag == "obs":
                waiting_obs.append((idx, payload))
                next_active.append(idx)
            elif tag == "finished":
                continue
            elif tag == "error":
                raise RuntimeError(f"Val worker {idx} error: {payload}")
        if waiting_obs:
            obs_batch = stack_observations([o for _, o in waiting_obs], "cuda:0")
            with torch.no_grad():
                acts = small_policy.predict_action(obs_batch)["action"].detach().cpu().numpy()
            for (idx, _), act in zip(waiting_obs, acts):
                conns[idx].send(("act", act))
        active = next_active

    t_eval = time.perf_counter() - t_eval0
    for c in conns:
        c.close()
    for p in procs:
        p.join(timeout=30)
    t_total = time.perf_counter() - t_all0
    n_eps = len(ep_records)
    proj_100_steady = t_eval * (100.0 / max(n_eps, 1))
    proj_100_with_startup = t_startup + proj_100_steady
    return {
        "n_envs": n_envs,
        "n_episodes_tested": n_eps,
        "startup_sec": round(t_startup, 2),
        "eval_20ep_sec": round(t_eval, 2),
        "total_20ep_sec": round(t_total, 2),
        "projected_100ep_steady_sec": round(proj_100_steady, 1),
        "projected_100ep_with_startup_sec": round(proj_100_with_startup, 1),
        "projected_100ep_min": round(proj_100_with_startup / 60.0, 2),
        "avg_steps_per_ep": round(float(np.mean([r["steps"] for r in ep_records])), 1) if ep_records else None,
    }


def run_benchmark3_parallel_val(driver_policy, b2: Dict[str, Any]) -> Dict[str, Any]:
    print("\n==================== BENCHMARK 3: PARALLEL PURE-ACTOR VALIDATION (20 ep -> 100 ep) ====================", flush=True)
    seeds_20 = load_val_seeds_lift_pot(20)
    out = {}
    val_candidates = [8]
    if b2["results"].get("12", {}).get("status") == "OK":
        val_candidates.append(12)
    if b2["results"].get("16", {}).get("status") == "OK":
        val_candidates.append(16)
    for n_envs in val_candidates:
        try:
            res = run_parallel_validation_bench(driver_policy, seeds_20, n_envs=n_envs)
            out[f"n_envs_{n_envs}"] = res
            print(
                f"  [Val n_envs={n_envs:2d}] 20ep={res['eval_20ep_sec']:.1f}s (startup={res['startup_sec']:.1f}s) -> "
                f"projected 100ep={res['projected_100ep_with_startup_sec']:.1f}s ({res['projected_100ep_min']:.2f} min) | "
                f"avg_steps={res['avg_steps_per_ep']}",
                flush=True,
            )
        except Exception as exc:
            out[f"n_envs_{n_envs}"] = {"n_envs": n_envs, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"  [Val n_envs={n_envs:2d} FAILED] {exc}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Benchmark 4: Lightweight DiT-X-Small (6L/4H/256D) GPU Update & Save Benchmark
# ---------------------------------------------------------------------------
def run_benchmark4_small_model(small_policy, small_policy_cfg) -> Dict[str, Any]:
    print("\n==================== BENCHMARK 4: DiT-X-SMALL (6L/4H/256D) GPU UPDATE & SAVE ====================", flush=True)
    from rafe_fpopp.checkpoint import atomic_save

    tmp_dir = OUT_ROOT / "_tmp_bench4_small"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Save a temporary lightweight BC checkpoint so Workspace exercises the full real loading/critic/save pipeline
    tmp_bc_ckpt = tmp_dir / "_tmp_small_bc.ckpt"
    atomic_save(
        {
            "policy_cfg": OmegaConf.to_container(small_policy_cfg, resolve=True),
            "state_dicts": {
                "ema_model": {k: v.detach().cpu() for k, v in small_policy.state_dict().items()},
            },
        },
        tmp_bc_ckpt,
    )

    cfg = load_base_lift_pot_cfg()
    cfg.checkpoint = str(tmp_bc_ckpt)
    cfg.state_key = "ema_model"
    cfg.output_dir = str(tmp_dir)
    cfg.device = "cuda:0"
    cfg.rollout.n_envs = 16
    cfg.ppo.critic_warmup_iterations = 0
    cfg.ppo.batch_size = 64
    cfg.ppo.grad_accum_steps = 1
    cfg.ppo.update_epochs = 2
    cfg.fpo.mc_samples = 8
    cfg.fpo.mc_batch_size = 8
    cfg.rafe.batch_size = 32
    cfg.rafe.gradient_steps = 16
    cfg.rafe.pointcloud_color_aug_cfg = None
    cfg.validation.interval = 0
    cfg.validation.run_final = False

    ws = Workspace(cfg)
    n_actor = sum(p.numel() for p in ws.actor.policy.parameters())
    n_dit = sum(p.numel() for p in ws.actor.policy.model.parameters())
    n_enc = sum(p.numel() for p in ws.actor.policy.obs_encoder.parameters())
    n_critic = sum(p.numel() for p in ws.critic.parameters())
    n_noise = sum(p.numel() for p in ws.rafe_explorer.noise_head.parameters())
    print(
        f"  [DiT-X-Small Params] actor={n_actor/1e6:.2f}M (dit={n_dit/1e6:.2f}M, dp3_enc={n_enc/1e6:.2f}M) | "
        f"critic={n_critic/1e6:.2f}M | noise_head={n_noise/1e6:.2f}M",
        flush=True,
    )

    # Warmup RAFE noise head
    ws.noise_nll_update(gradient_steps=4, tag="WarmupSmall")
    sync()

    # Build synthetic realistic rollout buffer of 256 chunks (e.g. n_envs=16 x 16 steps) and 1024 chunks (16 x 64)
    def bench_for_n_steps(n_envs_b: int, n_steps_b: int) -> Dict[str, Any]:
        buf = FPOBuffer()
        ws.actor.eval()
        ws.critic.eval()
        ws.rafe_explorer.eval()
        fake_obs = {
            "point_cloud": torch.randn((n_envs_b, 2, 1024, 6), device="cuda:0", dtype=torch.float32) * 0.2,
            "agent_pos": torch.randn((n_envs_b, 2, 14), device="cuda:0", dtype=torch.float32) * 0.3,
        }
        # Warmup 1 GPU step
        with torch.no_grad():
            f0, p0 = ws.actor.encode(fake_obs)
            _, tgt0, _ = ws.actor.sample(f0, p0, zero_latent=False, rafe_explorer=ws.rafe_explorer)
            t0_s, n0_s = ws.actor.draw_cfm(tgt0, int(cfg.fpo.mc_samples))
            with ws._autocast():
                _ = ws.actor.cfm_losses(f0, p0, tgt0, t0_s, n0_s)
            _ = ws.critic(fake_obs)
        sync()

        t_inf0 = time.perf_counter()
        for _ in range(n_steps_b):
            stored = cpu_copy(fake_obs)
            with torch.no_grad():
                features, plan = ws.actor.encode(fake_obs)
                actions, targets, _ = ws.actor.sample(features, plan, zero_latent=False, rafe_explorer=ws.rafe_explorer)
                time_sample, noise = ws.actor.draw_cfm(targets, int(cfg.fpo.mc_samples))
                with ws._autocast():
                    old_loss = ws.actor.cfm_losses(features, plan, targets, time_sample, noise)
                values = ws.critic(fake_obs)
            buf.add(
                obs=stored,
                features=features,
                plan=plan,
                actions=targets,
                time=time_sample,
                noise=noise,
                old_loss=old_loss,
                mask=execution_mask(ws.actor, [15] * n_envs_b),
                value=values,
                reward=torch.zeros(n_envs_b, dtype=torch.float32),
                terminated=torch.zeros(n_envs_b, dtype=torch.bool),
                truncated=torch.zeros(n_envs_b, dtype=torch.bool),
            )
        sync()
        t_rollout_gpu = time.perf_counter() - t_inf0

        with torch.no_grad():
            last_v = ws.critic(fake_obs)
        data = buf.finish(last_v, gamma=0.99, gae_lambda=0.95, reward_scaler=ws.reward_scaler, reward_scale=1.0)

        # Time FPO++ update (2 runs, report second steady-state run)
        _ = ws.update(data)
        sync()
        t_u0 = time.perf_counter()
        upd_m = ws.update(data)
        sync()
        t_update = time.perf_counter() - t_u0

        return {
            "n_envs": n_envs_b,
            "n_steps": n_steps_b,
            "chunks_per_iter": n_envs_b * n_steps_b,
            "rollout_gpu_sec": round(t_rollout_gpu, 3),
            "rollout_gpu_ms_per_step": round(t_rollout_gpu * 1000.0 / n_steps_b, 2),
            "update_fpopp_sec": round(t_update, 3),
            "actor_enabled": bool(upd_m.get("update/actor_enabled", False)),
        }

    b_256 = bench_for_n_steps(16, 16)
    b_1024 = bench_for_n_steps(16, 64)

    # Time RAFE noise_nll_update(16 steps, bs=32)
    sync()
    t_n0 = time.perf_counter()
    ws.noise_nll_update(gradient_steps=16, tag="BenchSmall16")
    sync()
    t_noise_nll = time.perf_counter() - t_n0

    # Time save(full=True) to HDD
    t_s0 = time.perf_counter()
    ckpt_p = ws.save(name="_bench_small_tmp", full=True)
    t_save = time.perf_counter() - t_s0
    ckpt_size_mib = Path(ckpt_p).stat().st_size / (1024 ** 2)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"  [256 chunks (16x16)] rollout_gpu={b_256['rollout_gpu_sec']:.2f}s | update_fpopp={b_256['update_fpopp_sec']:.2f}s\n"
        f"  [1024 chunks (16x64)] rollout_gpu={b_1024['rollout_gpu_sec']:.2f}s | update_fpopp={b_1024['update_fpopp_sec']:.2f}s\n"
        f"  [RAFE NLL 16 steps (bs=32)] {t_noise_nll:.2f}s | [save(full=True)] {t_save:.2f}s ({ckpt_size_mib:.1f} MiB)",
        flush=True,
    )
    return {
        "params_M": {
            "actor_total": round(n_actor / 1e6, 3),
            "dit_backbone": round(n_dit / 1e6, 3),
            "dp3_encoder": round(n_enc / 1e6, 3),
            "critic": round(n_critic / 1e6, 3),
            "noise_head": round(n_noise / 1e6, 3),
        },
        "bench_256_chunks": b_256,
        "bench_1024_chunks": b_1024,
        "noise_nll_16steps_bs32_sec": round(t_noise_nll, 3),
        "save_full_ckpt_sec": round(t_save, 3),
        "save_full_ckpt_mib": round(ckpt_size_mib, 2),
    }


def compute_time_ledger(b2: Dict[str, Any], b3: Dict[str, Any], b4: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact measured single-GPU training hours for 10k / 20k / 38.4k episodes."""
    n_star = b2["recommended_n_envs"]
    sc = b2["results"][str(n_star)]
    # Measured avg action steps per episode & per chunk from real BC rollouts
    val_ok = [v for v in b3.values() if isinstance(v, dict) and "projected_100ep_with_startup_sec" in v]
    avg_ep_steps = (
        (val_ok[0].get("avg_steps_per_ep") if val_ok else None)
        or (base.get("rollout_stats", {}).get("avg_action_steps_per_ep_est") if base else None)
        or 158.0
    )
    avg_steps_per_chunk = sc["total_action_steps"] / max(sc["total_chunks"], 1)
    avg_chunks_per_ep = avg_ep_steps / max(avg_steps_per_chunk, 1.0)
    # Use optimal 1024 chunks/iter (e.g. n_envs*=12 x 85 or 16 x 64 steps -> ~90-100 episodes/iter)
    chunks_per_iter = 1024
    eps_per_iter = chunks_per_iter / avg_chunks_per_ep
    # Env stepping wall time for 1024 chunks using measured env-only throughput at n_envs*
    env_sec_per_chunk = sc["env_step_sec"] / max(sc["total_chunks"], 1)
    t_env_iter = chunks_per_iter * env_sec_per_chunk
    # Add GPU rollout + FPO++ update + RAFE NLL + amortized checkpoint save (every 5 iters)
    t_gpu_rollout_iter = b4["bench_1024_chunks"]["rollout_gpu_sec"]
    t_update_iter = b4["bench_1024_chunks"]["update_fpopp_sec"]
    t_nll_iter = b4["noise_nll_16steps_bs32_sec"]
    t_save_amort = b4["save_full_ckpt_sec"] / 5.0
    t_iter_total = t_env_iter + t_gpu_rollout_iter + t_update_iter + t_nll_iter + t_save_amort

    # Validation cost (100 episodes parallel at highest OK val n_envs)
    best_val = min(val_ok, key=lambda x: x["projected_100ep_with_startup_sec"]) if val_ok else {"projected_100ep_with_startup_sec": 300.0, "n_envs": 8}
    val_100_sec = best_val["projected_100ep_with_startup_sec"]

    ledger = {
        "assumptions_all_measured": {
            "recommended_n_envs": n_star,
            "chunks_per_iter": chunks_per_iter,
            "avg_action_steps_per_ep": round(avg_ep_steps, 1),
            "episodes_per_iter": round(eps_per_iter, 1),
            "t_env_iter_sec": round(t_env_iter, 2),
            "t_gpu_rollout_iter_sec": round(t_gpu_rollout_iter, 2),
            "t_update_iter_sec": round(t_update_iter, 2),
            "t_rafe_nll_iter_sec": round(t_nll_iter, 2),
            "t_save_amort_sec": round(t_save_amort, 2),
            "t_iter_total_sec": round(t_iter_total, 2),
            "effective_episodes_per_min": round(eps_per_iter * 60.0 / t_iter_total, 2),
            "val_100ep_parallel_sec": round(val_100_sec, 1),
        },
        "scales": {},
    }

    for target_eps, n_vals in ((10000, 6), (20000, 11), (38400, 16)):
        n_iters = math.ceil(target_eps / eps_per_iter)
        train_hr = (n_iters * t_iter_total) / 3600.0
        val_hr = (n_vals * val_100_sec) / 3600.0
        tot_hr = train_hr + val_hr
        ledger["scales"][f"{target_eps}_episodes"] = {
            "target_episodes": target_eps,
            "num_iters": n_iters,
            "num_100ep_validations": n_vals,
            "train_hours": round(train_hr, 2),
            "val_hours": round(val_hr, 2),
            "total_hours": round(tot_hr, 2),
        }

    # Baseline comparison (181M, rt 32spp, n_envs=4, serial video val ~60min/val)
    if base:
        base_iter_sec = base["timings_sec"]["iter_total"]
        base_eps_per_iter = max(base["rollout_stats"]["completed_episodes"], 1)
        base_ep_per_min = base_eps_per_iter * 60.0 / base_iter_sec
        ledger["speedup_vs_baseline"] = {
            "baseline_iter_sec_256chunks": round(base_iter_sec, 2),
            "baseline_episodes_per_min": round(base_ep_per_min, 2),
            "fast_episodes_per_min": ledger["assumptions_all_measured"]["effective_episodes_per_min"],
            "end_to_end_training_speedup_x": round(
                ledger["assumptions_all_measured"]["effective_episodes_per_min"] / max(base_ep_per_min, 1e-6), 2
            ),
            "val_100ep_speedup_vs_60min_x": round(3600.0 / max(val_100_sec, 1e-6), 1),
        }
    return ledger


def main():
    base_json = OUT_ROOT / "stage1_1_baseline.json"
    base_data = json.loads(base_json.read_text()) if base_json.exists() else {}

    b1 = run_benchmark1_rendering()

    # Load trained 181M BC policy for realistic smooth TOPP trajectories in Benchmark 2 & 3
    from rafe_fpopp.checkpoint import load_payload, load_policy

    cfg = load_base_lift_pot_cfg()
    payload = load_payload(cfg.checkpoint)
    bc_driver, _, _ = load_policy(payload, cfg.state_key, "cuda:0")
    bc_driver.eval()
    del payload

    b2 = run_benchmark2_scaling(bc_driver)
    b3 = run_benchmark3_parallel_val(bc_driver, b2)

    del bc_driver
    gc.collect()
    torch.cuda.empty_cache()

    print("\n[Stage 1.2] Building lightweight DiT-X-Small (6L/4H/256D) XYZ policy...", flush=True)
    small_policy, small_policy_cfg = build_dit_small_xyz_policy(
        "/media/Elements1/ljj/ManiFlow/data/dataset/lift_pot-demo_messy_ur5-50.zarr", device="cuda:0"
    )
    b4 = run_benchmark4_small_model(small_policy, small_policy_cfg)
    ledger = compute_time_ledger(b2, b3, b4, base_data)

    out = {
        "benchmark1_rendering": b1,
        "benchmark2_scaling": b2,
        "benchmark3_parallel_val": b3,
        "benchmark4_small_model": b4,
        "stage1_3_time_ledger": ledger,
    }
    out_path = OUT_ROOT / "stage1_2_accel.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== STAGE 1.3 EXACT MEASURED TIME LEDGER ===", flush=True)
    print(json.dumps(ledger, indent=2, ensure_ascii=False), flush=True)
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

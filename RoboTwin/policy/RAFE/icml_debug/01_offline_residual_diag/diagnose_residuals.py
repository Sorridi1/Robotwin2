#!/usr/bin/env python3
"""Isolated offline diagnostic for RAFE residual distribution, perturbed-obs sensitivity,
contact-phase contrast, and variance-floored NLL fitting (zero modification to RAFE repo)."""

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import dill
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

RAFE_ROOT = Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE")
sys.path.insert(0, str(RAFE_ROOT / "ManiFlow"))

from maniflow.model.rl.ppo_maniflow_pointcloud import (
    ActionConditionedResidualNoiseHead,
    compute_expert_interpolation_state,
)
from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import (
    TrainReinFlowRLRoboTwinWorkspace,
)


def perturb_obs(obs_dict, pc_std: float, state_std: float, generator: torch.Generator):
    if pc_std <= 0.0 and state_std <= 0.0:
        return obs_dict
    out = {}
    for k, v in obs_dict.items():
        if k == "point_cloud" and pc_std > 0.0:
            v2 = v.clone()
            # Only perturb XYZ coordinates (first 3 channels), leave RGB unchanged
            noise = torch.randn(v2[..., :3].shape, device=v2.device, dtype=v2.dtype, generator=generator) * pc_std
            v2[..., :3] = v2[..., :3] + noise
            out[k] = v2
        elif k == "agent_pos" and state_std > 0.0:
            v2 = v.clone()
            noise = torch.randn(v2.shape, device=v2.device, dtype=v2.dtype, generator=generator) * state_std
            out[k] = v2 + noise
        else:
            out[k] = v
    return out


def collect_batches(dataset, batch_size: int, num_batches: int, seed: int = 1234):
    """Deterministically sample non-overlapping windows with episode metadata."""
    g = torch.Generator().manual_seed(seed)
    n = len(dataset)
    perm = torch.randperm(n, generator=g).tolist()
    ends = np.asarray(dataset.replay_buffer.episode_ends)
    batches = []
    for b_idx in range(num_batches):
        idxs = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
        if len(idxs) < batch_size:
            break
        items = [dataset[i] for i in idxs]
        obs = {}
        for k in items[0]["obs"].keys():
            obs[k] = torch.stack([torch.as_tensor(it["obs"][k]) for it in items], dim=0)
        action = torch.stack([torch.as_tensor(it["action"]) for it in items], dim=0)

        progress_list = []
        gripper_delta_list = []
        for i, it in zip(idxs, items):
            win = [int(x) for x in dataset.sampler.indices[i]]
            frame = win[0]
            ep = int(np.searchsorted(ends, frame, side="right"))
            ep_start = int(ends[ep - 1]) if ep > 0 else 0
            ep_end = int(ends[ep])
            prog = float(frame - ep_start) / max(1.0, float(ep_end - ep_start - 1))
            progress_list.append(min(1.0, max(0.0, prog)))
            act_np = np.asarray(it["action"])
            # Dual-arm UR5 layout: left gripper=6, right gripper=13
            g_delta = 0.0
            if act_np.shape[-1] >= 14:
                g_delta = float(max(np.ptp(act_np[:, 6]), np.ptp(act_np[:, 13])))
            elif act_np.shape[-1] == 7:
                g_delta = float(np.ptp(act_np[:, 6]))
            gripper_delta_list.append(g_delta)

        batches.append({
            "obs": obs,
            "action": action,
            "progress": np.asarray(progress_list, dtype=np.float32),
            "gripper_delta": np.asarray(gripper_delta_list, dtype=np.float32),
        })
    return batches


@torch.no_grad()
def evaluate_residuals(actor, batches, device, pc_std=0.0, state_std=0.0, seed=2026):
    actor.eval()
    gen_x0 = torch.Generator(device=device).manual_seed(seed)
    gen_obs = torch.Generator(device=device).manual_seed(seed + 77)
    K = actor.inference_steps
    dt = 1.0 / K

    all_res = []     # [N, K, H, D]
    all_sig = []     # [N, K, H, D]
    all_prog = []
    all_gdelta = []

    for batch in batches:
        obs_dev = {k: v.to(device=device, dtype=actor.dtype) for k, v in batch["obs"].items()}
        obs_dev = perturb_obs(obs_dev, pc_std=pc_std, state_std=state_std, generator=gen_obs)
        raw_action = batch["action"].to(device=device, dtype=actor.dtype)
        action = actor.base_actor.normalizer["action"].normalize(raw_action).to(device=device, dtype=actor.dtype)
        vis_cond, cond_emb = actor._encode_obs(obs_dev)
        x0 = torch.randn(action.shape, device=device, dtype=actor.dtype, generator=gen_x0)

        res_steps = []
        sig_steps = []
        for step in range(K):
            t = torch.full((action.shape[0],), step * dt, device=device, dtype=actor.dtype)
            xt = compute_expert_interpolation_state(x0, action, t)
            target = compute_expert_interpolation_state(x0, action, t + dt)
            mean, sigma, _ = actor.gaussian_transition(
                xt, step, vis_cond, cond_emb, learn_exploration_noise=False, detach_mean=True
            )
            res_steps.append((target.float() - mean.float()).cpu())
            sig_steps.append(sigma.float().cpu())

        all_res.append(torch.stack(res_steps, dim=1))  # [B, K, H, D]
        all_sig.append(torch.stack(sig_steps, dim=1))
        all_prog.append(batch["progress"])
        all_gdelta.append(batch["gripper_delta"])

    res = torch.cat(all_res, dim=0).numpy()  # [N, K, H, D]
    sig = torch.cat(all_sig, dim=0).numpy()
    prog = np.concatenate(all_prog, axis=0)
    gdelta = np.concatenate(all_gdelta, axis=0)

    abs_res = np.abs(res)
    sq_res = res ** 2

    per_step = []
    for k in range(K):
        r_k = abs_res[:, k]
        rms_k = float(np.sqrt(sq_res[:, k].mean()))
        sig_k = float(sig[:, k].mean())
        per_step.append({
            "step": k,
            "rms": round(rms_k, 6),
            "abs_mean": round(float(r_k.mean()), 6),
            "p50": round(float(np.percentile(r_k, 50)), 6),
            "p90": round(float(np.percentile(r_k, 90)), 6),
            "pct_below_003": round(float((r_k < 0.003).mean() * 100.0), 2),
            "pct_above_060": round(float((r_k > 0.060).mean() * 100.0), 2),
            "sigma_mean": round(sig_k, 6),
            "calib_ratio_sigma_over_rms": round(sig_k / max(rms_k, 1e-12), 3),
        })

    # Contact proxy vs free-space (gripper activity > 0.05)
    contact_mask = gdelta > 0.05
    free_mask = ~contact_mask
    contact_stats = {
        "n_contact": int(contact_mask.sum()),
        "n_free": int(free_mask.sum()),
        "contact_rms": round(float(np.sqrt(sq_res[contact_mask].mean())), 6) if contact_mask.any() else None,
        "free_rms": round(float(np.sqrt(sq_res[free_mask].mean())), 6) if free_mask.any() else None,
        "contact_over_free_ratio": (
            round(float(np.sqrt(sq_res[contact_mask].mean()) / max(np.sqrt(sq_res[free_mask].mean()), 1e-12)), 3)
            if contact_mask.any() and free_mask.any() else None
        ),
    }

    # Episode progress bins
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    prog_bins = {}
    for lo, hi in bins:
        m = (prog >= lo) & (prog < hi)
        if m.any():
            prog_bins[f"{int(lo*100)}-{int(min(hi,1.0)*100)}%"] = {
                "n": int(m.sum()),
                "rms": round(float(np.sqrt(sq_res[m].mean())), 6),
            }

    # Horizon & arm vs gripper
    H = res.shape[2]
    horizon_rms = {f"h{h}": round(float(np.sqrt(sq_res[:, :, h, :].mean())), 6) for h in [0, 3, 7, 11, H - 1]}
    D = res.shape[3]
    if D == 14:
        arm_dims = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        grip_dims = [6, 13]
        dim_groups = {
            "arm_rms": round(float(np.sqrt(sq_res[..., arm_dims].mean())), 6),
            "gripper_rms": round(float(np.sqrt(sq_res[..., grip_dims].mean())), 6),
        }
    else:
        dim_groups = {"all_rms": round(float(np.sqrt(sq_res.mean())), 6)}

    overall_rms = float(np.sqrt(sq_res.mean()))
    return {
        "overall": {
            "rms": round(overall_rms, 6),
            "abs_mean": round(float(abs_res.mean()), 6),
            "p25": round(float(np.percentile(abs_res, 25)), 6),
            "p50": round(float(np.percentile(abs_res, 50)), 6),
            "p75": round(float(np.percentile(abs_res, 75)), 6),
            "p90": round(float(np.percentile(abs_res, 90)), 6),
            "p95": round(float(np.percentile(abs_res, 95)), 6),
            "pct_below_003": round(float((abs_res < 0.003).mean() * 100.0), 2),
            "pct_above_060": round(float((abs_res > 0.060).mean() * 100.0), 2),
            "sigma_mean": round(float(sig.mean()), 6),
            "calib_ratio": round(float(sig.mean()) / max(overall_rms, 1e-12), 3),
        },
        "per_step": per_step,
        "contact_vs_free": contact_stats,
        "progress_bins": prog_bins,
        "horizon_rms": horizon_rms,
        "dim_groups": dim_groups,
    }


def dry_run_noise_fit(actor, train_batches, val_batches, device, sigma_floor: float, lr: float,
                      steps_count: int = 32, base_sigma: float = 0.015, sigma_min: float = 0.003,
                      sigma_max: float = 0.06, weight_decay: float = 1e-2):
    """Offline dry-run: train a fresh TCN noise head with constant base_sigma + variance-floored NLL."""
    actor.eval()
    actor.base_actor.eval()
    K = actor.inference_steps
    dt = 1.0 / K

    head = ActionConditionedResidualNoiseHead(
        cond_dim=actor.noise_head.cond_proj.in_features,
        action_horizon=actor.horizon,
        action_dim=actor.action_dim,
        noise_backbone="tcn",
        noise_output_mode="full",
        action_conditioned_noise=True,
        model_dim=128,
        time_dim=16,
        action_embed_dim=64,
        activation="mish",
        zero_init_output=True,
        use_horizon_pos_emb=True,
        tcn_kernel_size=3,
        tcn_num_layers=2,
    ).to(device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    log_base = math.log(base_sigma)
    log_min = math.log(sigma_min)
    log_max = math.log(sigma_max)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    gen = torch.Generator(device=device).manual_seed(999)

    for it in range(steps_count):
        batch = train_batches[it % len(train_batches)]
        obs_dev = {k: v.to(device=device, dtype=actor.dtype) for k, v in batch["obs"].items()}
        raw_action = batch["action"].to(device=device, dtype=actor.dtype)
        with torch.no_grad():
            action = actor.base_actor.normalizer["action"].normalize(raw_action).to(device=device, dtype=actor.dtype)
            vis_cond, cond_emb = actor._encode_obs(obs_dev)
            x0 = torch.randn(action.shape, device=device, dtype=actor.dtype, generator=gen)

        opt.zero_grad(set_to_none=True)
        step_losses = []
        for step in range(K):
            t = torch.full((action.shape[0],), step * dt, device=device, dtype=actor.dtype)
            xt = compute_expert_interpolation_state(x0, action, t)
            target = compute_expert_interpolation_state(x0, action, t + dt)
            with torch.no_grad():
                vel = actor._velocity(actor.base_actor, xt, t, vis_cond)
                mean = xt + vel * dt
                if actor.denoised_clip_value is not None:
                    mean = mean.clamp(-actor.denoised_clip_value, actor.denoised_clip_value)
                sq_err = (target.float() - mean.float()).square()

            delta = head.predict_delta(cond_emb.float(), t.float(), xt.float())
            log_sigma = (log_base + delta).clamp(log_min, log_max)
            sigma = log_sigma.exp()
            nll = 0.5 * (sq_err + sigma_floor ** 2) / (sigma.square() + 1e-12) + log_sigma
            step_losses.append(nll.mean())

        loss = torch.stack(step_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

    elapsed = time.time() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # Evaluate on held-out val_batches
    head.eval()
    val_sig = [[] for _ in range(K)]
    val_tgt = [[] for _ in range(K)]
    sat_lo, sat_hi, deltas = [], [], []
    gen_val = torch.Generator(device=device).manual_seed(4242)
    with torch.no_grad():
        for batch in val_batches:
            obs_dev = {k: v.to(device=device, dtype=actor.dtype) for k, v in batch["obs"].items()}
            raw_action = batch["action"].to(device=device, dtype=actor.dtype)
            action = actor.base_actor.normalizer["action"].normalize(raw_action).to(device=device, dtype=actor.dtype)
            vis_cond, cond_emb = actor._encode_obs(obs_dev)
            x0 = torch.randn(action.shape, device=device, dtype=actor.dtype, generator=gen_val)
            for step in range(K):
                t = torch.full((action.shape[0],), step * dt, device=device, dtype=actor.dtype)
                xt = compute_expert_interpolation_state(x0, action, t)
                target = compute_expert_interpolation_state(x0, action, t + dt)
                vel = actor._velocity(actor.base_actor, xt, t, vis_cond)
                mean = xt + vel * dt
                if actor.denoised_clip_value is not None:
                    mean = mean.clamp(-actor.denoised_clip_value, actor.denoised_clip_value)
                sq_err = (target.float() - mean.float()).square()
                delta = head.predict_delta(cond_emb.float(), t.float(), xt.float())
                log_sigma = (log_base + delta).clamp(log_min, log_max)
                sigma = log_sigma.exp()
                val_sig[step].append(sigma.cpu())
                val_tgt[step].append((sq_err + sigma_floor ** 2).cpu())
                sat_lo.append((sigma <= sigma_min * 1.001).float().mean().item())
                sat_hi.append((sigma >= sigma_max * 0.999).float().mean().item())
                deltas.append(delta.abs().mean().item())

    per_step_fit = []
    for k in range(K):
        s_k = torch.cat(val_sig[k], dim=0).mean().item()
        t_k = math.sqrt(torch.cat(val_tgt[k], dim=0).mean().item())
        per_step_fit.append({
            "step": k,
            "pred_sigma": round(s_k, 5),
            "opt_sigma": round(t_k, 5),
            "calib": round(s_k / max(t_k, 1e-12), 3),
        })

    return {
        "sigma_floor": sigma_floor,
        "lr": lr,
        "steps": steps_count,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(peak_mem_mb, 1),
        "delta_abs_mean": round(float(np.mean(deltas)), 4),
        "sat_lower_pct": round(float(np.mean(sat_lo) * 100.0), 2),
        "sat_upper_pct": round(float(np.mean(sat_hi) * 100.0), 2),
        "per_step_fit": per_step_fit,
    }


def run_task(task_name: str, rl_ckpt: Path, zarr_path: Path, device: torch.device, out_dir: Path):
    print(f"\n================ TASK: {task_name} ================", flush=True)
    payload = torch.load(str(rl_ckpt), pickle_module=dill, map_location="cpu")
    cfg = copy.deepcopy(payload["cfg"])
    cfg.training.device = str(device)
    cfg.rl.actor.actor_old_device = str(device)
    cfg.rl.ppo.use_amp = False
    cfg.logging.mode = "disabled"
    cfg.rl.noise_guidance.dataset_path = str(zarr_path)

    with tempfile.TemporaryDirectory(prefix=f"icml_diag_{task_name}_") as tmp:
        ws = TrainReinFlowRLRoboTwinWorkspace(cfg, output_dir=tmp)
        dataset = ws.expert_data.dataset
        print(f"Loaded dataset: {len(dataset)} windows, {len(dataset.replay_buffer.episode_ends)} episodes", flush=True)
        batches = collect_batches(dataset, batch_size=16, num_batches=16, seed=1234)
        train_batches, val_batches = batches[:12], batches[12:]

        # 1) Pretrained actor (it=0) — freshly loaded inside ws.__init__
        print("Evaluating Pretrained Actor (it=0): clean + 3 perturbation levels...", flush=True)
        it0_clean = evaluate_residuals(ws.ppo_actor, batches, device, pc_std=0.0, state_std=0.0)
        it0_mild = evaluate_residuals(ws.ppo_actor, batches, device, pc_std=0.002, state_std=0.005)
        it0_med = evaluate_residuals(ws.ppo_actor, batches, device, pc_std=0.005, state_std=0.010)
        it0_strong = evaluate_residuals(ws.ppo_actor, batches, device, pc_std=0.010, state_std=0.020)

        # 2) Fine-tuned RAFE actor (it=100)
        print("Loading fine-tuned RAFE latest_rl.ckpt (it=100)...", flush=True)
        ws.ppo_actor.load_state_dict(payload["ppo_actor"], strict=True)
        it100_clean = evaluate_residuals(ws.ppo_actor, batches, device, pc_std=0.0, state_std=0.0)
        it100_mild = evaluate_residuals(ws.ppo_actor, batches, device, pc_std=0.002, state_std=0.005)

        # 3) Dry-run fitting on it=100 actor
        print("Running offline TCN dry-run fitting (constant base=0.015, batch=16, 32 steps)...", flush=True)
        dry_runs = []
        for sf, lr in [
            (0.0, 3e-6),
            (0.0, 1e-4),
            (0.006, 1e-4),
            (0.008, 1e-4),
            (0.010, 1e-4),
            (0.008, 3e-4),
        ]:
            res_fit = dry_run_noise_fit(
                ws.ppo_actor, train_batches, val_batches, device,
                sigma_floor=sf, lr=lr, steps_count=32, base_sigma=0.015,
            )
            dry_runs.append(res_fit)
            print(
                f"  sf={sf:.3f}, lr={lr:.0e} | {res_fit['elapsed_sec']}s, {res_fit['peak_vram_mb']}MB | "
                f"delta={res_fit['delta_abs_mean']}, sat_lo={res_fit['sat_lower_pct']}% | "
                f"step0={res_fit['per_step_fit'][0]['pred_sigma']}/{res_fit['per_step_fit'][0]['opt_sigma']} "
                f"step4={res_fit['per_step_fit'][4]['pred_sigma']}/{res_fit['per_step_fit'][4]['opt_sigma']} "
                f"step9={res_fit['per_step_fit'][9]['pred_sigma']}/{res_fit['per_step_fit'][9]['opt_sigma']}",
                flush=True,
            )

        # Also test dry-run on it=0 actor for sf=0.0 vs sf=0.008 at lr=1e-4
        print("Running offline TCN dry-run on Pretrained (it=0) actor...", flush=True)
        ws0 = TrainReinFlowRLRoboTwinWorkspace(cfg, output_dir=tmp)
        dry_runs_it0 = []
        for sf in [0.0, 0.006, 0.008, 0.010]:
            res_fit = dry_run_noise_fit(
                ws0.ppo_actor, train_batches, val_batches, device,
                sigma_floor=sf, lr=1e-4, steps_count=32, base_sigma=0.015,
            )
            dry_runs_it0.append(res_fit)
            print(
                f"  [it=0] sf={sf:.3f}, lr=1e-4 | delta={res_fit['delta_abs_mean']}, "
                f"sat_lo={res_fit['sat_lower_pct']}% | "
                f"step0={res_fit['per_step_fit'][0]['pred_sigma']}/{res_fit['per_step_fit'][0]['opt_sigma']} "
                f"step4={res_fit['per_step_fit'][4]['pred_sigma']}/{res_fit['per_step_fit'][4]['opt_sigma']} "
                f"step9={res_fit['per_step_fit'][9]['pred_sigma']}/{res_fit['per_step_fit'][9]['opt_sigma']}",
                flush=True,
            )

    report = {
        "task": task_name,
        "checkpoint": str(rl_ckpt),
        "dataset": str(zarr_path),
        "it0_clean": it0_clean,
        "it0_mild_pc002_st005": it0_mild,
        "it0_med_pc005_st010": it0_med,
        "it0_strong_pc010_st020": it0_strong,
        "it100_clean": it100_clean,
        "it100_mild_pc002_st005": it100_mild,
        "dry_runs_it100": dry_runs,
        "dry_runs_it0": dry_runs_it0,
    }
    out_file = out_dir / f"diag_{task_name}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_file}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            "place_empty_cup",
            Path("/media/Elements1/ljj/ManiFlow/outputs/place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-rafe_1112_seed0/checkpoints/latest_rl.ckpt"),
            Path("/media/Elements1/ljj/ManiFlow/data/dataset/place_empty_cup-demo_messy_ur5-50.zarr"),
        ),
        (
            "beat_block_hammer",
            Path("/media/Elements1/ljj/ManiFlow/outputs/beat_block_hammer-reinflow_rl_pointcloud_robotwin2_beat_block_hammer-rafe-hammer_seed0/checkpoints/latest_rl.ckpt"),
            Path("/media/Elements1/ljj/ManiFlow/data/dataset/beat_block_hammer-demo_messy_ur5-50.zarr"),
        ),
    ]
    for name, ckpt, zarr in tasks:
        run_task(name, ckpt, zarr, device, out_dir)


if __name__ == "__main__":
    main()

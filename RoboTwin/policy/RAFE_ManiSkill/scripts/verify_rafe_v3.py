#!/usr/bin/env python3
"""Offline calibration & 3x-drift invariance verification for Stage-Normalized RAFE (v3).

Evaluates RAFE v3 on strictly held-out validation demonstrations (D_val, 50 unseen demos)
for both Milestone 1 BC checkpoints (StackCube-v1 & PegInsertionSide-v1) under:
  1) Original BC weights (it=0)
  2) Simulated 3x-residual-RMS drifted Actor weights (mimicking online RL policy drift)
  3) Contrast vs raw_nll ablation under 3x drift (demonstrating zero budget inflation)
"""

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rafe_ms.data.dataset import ManiSkillChunkDataset
from rafe_ms.data.demo_pipeline import load_split_manifest
from rafe_ms.rl.ppo_actor import PPOFlowActor, compute_expert_interpolation_state
from rafe_ms.utils.checkpoint import load_policy_checkpoint
from rafe_ms.utils.seed import ensure_ms_asset_dir, seed_everything


@torch.no_grad()
def measure_residual_rms(actor: PPOFlowActor, ds: ManiSkillChunkDataset, n_batches: int = 8, batch_size: int = 64) -> float:
    actor.eval()
    gen = torch.Generator(device=actor.device).manual_seed(4242)
    K = actor.inference_steps
    dt = 1.0 / K
    sq_sum = 0.0
    cnt = 0
    for _ in range(n_batches):
        batch = ds.sample_batch(batch_size=min(batch_size, len(ds)), device=actor.device, generator=gen)
        action = actor.base_actor.normalizer["action"].normalize(batch["action"].to(actor.device))
        vis_cond, cond_emb = actor.encode_obs(batch["obs"], detach=True)
        x0 = torch.randn(action.shape, device=actor.device, dtype=actor.dtype, generator=gen)
        for step in range(K):
            t = torch.full((action.shape[0],), step * dt, device=actor.device, dtype=actor.dtype)
            xt = compute_expert_interpolation_state(x0, action, t)
            target = compute_expert_interpolation_state(x0, action, t + dt)
            if actor.denoised_clip_value is not None:
                target = target.clamp(-actor.denoised_clip_value, actor.denoised_clip_value)
            if step == K - 1 and actor.final_action_clip_value is not None:
                target = target.clamp(-actor.final_action_clip_value, actor.final_action_clip_value)
            mean, _, _ = actor.gaussian_transition(xt, step, vis_cond, cond_emb, learn_exploration_noise=False, detach_mean=True)
            diff = target.float() - mean.float()
            sq_sum += float(diff.square().sum().item())
            cnt += diff.numel()
    return math.sqrt(sq_sum / max(cnt, 1))


def apply_calibrated_drift(actor: PPOFlowActor, val_ds: ManiSkillChunkDataset, target_rms_mult: float = 3.0) -> Tuple[float, float]:
    """Perturb base_actor.model weights cleanly until held-out residual RMS reaches ~target_rms_mult x."""
    base_rms = measure_residual_rms(actor, val_ds)
    orig_sd = copy.deepcopy(actor.base_actor.model.state_dict())
    noise_gen = torch.Generator(device=actor.device).manual_seed(2026)

    # Pre-generate unit-scaled per-parameter noise directions proportional to weight std
    dirs = {}
    for k, v in orig_sd.items():
        if v.is_floating_point() and v.ndim >= 2:
            scale = max(float(v.float().std().item()), 1e-3)
            dirs[k] = torch.randn(v.shape, device=v.device, dtype=v.dtype, generator=noise_gen) * scale

    lo, hi = 0.0, 1.0
    # Bracket hi so RMS >= target
    for _ in range(8):
        with torch.no_grad():
            for k, d in dirs.items():
                actor.base_actor.model.state_dict()[k].copy_(orig_sd[k] + hi * d)
        cur = measure_residual_rms(actor, val_ds)
        if cur >= base_rms * target_rms_mult:
            break
        hi *= 2.0

    # Binary search to hit ~target_rms_mult x accurately
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        with torch.no_grad():
            for k, d in dirs.items():
                actor.base_actor.model.state_dict()[k].copy_(orig_sd[k] + mid * d)
        cur = measure_residual_rms(actor, val_ds)
        if cur < base_rms * target_rms_mult:
            lo = mid
        else:
            hi = mid

    final_rms = measure_residual_rms(actor, val_ds)
    return base_rms, final_rms


def fit_noise_head(
    actor: PPOFlowActor,
    train_ds: ManiSkillChunkDataset,
    steps: int = 128,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
) -> Dict[str, float]:
    assert actor.noise_head is not None
    opt = torch.optim.AdamW(actor.noise_head_parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator(device=actor.device).manual_seed(999)
    actor.base_actor.eval()
    actor.noise_head.train()
    last_m: Dict[str, float] = {}
    for _ in range(steps):
        batch = train_ds.sample_batch(batch_size=batch_size, device=actor.device, generator=gen)
        loss, last_m = actor.compute_expert_interpolation_noise_loss(batch, sample_all_steps=True, generator=gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.noise_head_parameters(), 1.0)
        opt.step()
    return last_m


@torch.no_grad()
def evaluate_heldout_calibration(
    actor: PPOFlowActor,
    val_ds: ManiSkillChunkDataset,
    n_batches: int = 12,
    batch_size: int = 64,
) -> Dict[str, float]:
    """Evaluate predicted sigma vs ground-truth residual on strictly held-out val demos."""
    actor.eval()
    K = actor.inference_steps
    dt = 1.0 / K
    lower = max(actor.sigma_min, actor.min_sampling_denoising_std)
    upper = max(actor.sigma_max, actor.min_sampling_denoising_std)
    gen = torch.Generator(device=actor.device).manual_seed(7777)

    rel_by_k = [[] for _ in range(K)]
    res_by_k = [[] for _ in range(K)]
    sig_by_k = [[] for _ in range(K)]
    base_by_k = [[] for _ in range(K)]

    for _ in range(n_batches):
        batch = val_ds.sample_batch(batch_size=min(batch_size, len(val_ds)), device=actor.device, generator=gen)
        action = actor.base_actor.normalizer["action"].normalize(batch["action"].to(actor.device))
        vis_cond, cond_emb = actor.encode_obs(batch["obs"], detach=True)
        x0 = torch.randn(action.shape, device=actor.device, dtype=actor.dtype, generator=gen)
        for step in range(K):
            t = torch.full((action.shape[0],), step * dt, device=actor.device, dtype=actor.dtype)
            xt = compute_expert_interpolation_state(x0, action, t)
            target = compute_expert_interpolation_state(x0, action, t + dt)
            if actor.denoised_clip_value is not None:
                target = target.clamp(-actor.denoised_clip_value, actor.denoised_clip_value)
            if step == K - 1 and actor.final_action_clip_value is not None:
                target = target.clamp(-actor.final_action_clip_value, actor.final_action_clip_value)
            mean, sigma, _ = actor.gaussian_transition(
                xt, step, vis_cond, cond_emb, learn_exploration_noise=False, detach_mean=True
            )
            base = actor.compute_base_sigma(step, tuple(xt.shape), device=actor.device, dtype=torch.float32).clamp(lower, upper)
            sig_f = sigma.float()
            rel_by_k[step].append((sig_f / base).cpu())
            res_by_k[step].append((target.float() - mean.float()).abs().cpu())
            sig_by_k[step].append(sig_f.cpu())
            base_by_k[step].append(base.cpu())

    corrs, spear_corrs, spreads, top_bot = [], [], [], []
    budgets = {}
    sig_means = {}
    all_sigs = []

    for k in range(K):
        rk = torch.cat(rel_by_k[k]).numpy().ravel()
        ek = torch.cat(res_by_k[k]).numpy().ravel()
        sk = torch.cat(sig_by_k[k]).numpy().ravel()
        bk = torch.cat(base_by_k[k]).numpy().ravel()
        all_sigs.append(sk)

        rk64 = rk.astype(np.float64)
        ek64 = ek.astype(np.float64)
        valid_corr = (float(np.ptp(rk64)) > 1e-6) and (float(np.ptp(ek64)) > 1e-6)
        corr_k = float(np.corrcoef(rk64, ek64)[0, 1]) if valid_corr else 0.0
        spear_k = float(spearmanr(rk64, ek64).statistic) if valid_corr else 0.0
        corrs.append(corr_k)
        spear_corrs.append(spear_k)
        q90, q10 = float(np.percentile(rk, 90)), float(np.percentile(rk, 10))
        spreads.append(q90 / max(q10, 1e-6))
        tb = float(rk[ek >= np.percentile(ek, 80)].mean() / max(rk[ek <= np.percentile(ek, 20)].mean(), 1e-8))
        top_bot.append(tb)
        budgets[k] = float(sk.mean() / max(bk.mean(), 1e-12))
        sig_means[k] = float(sk.mean())

    sig_flat = np.concatenate(all_sigs)
    sat_lo = float((sig_flat <= lower * (1.0 + 1e-4)).mean()) * 100.0
    sat_hi = float((sig_flat >= upper * (1.0 - 1e-4)).mean()) * 100.0

    return {
        "sigma_s0": sig_means[0],
        "sigma_s4": sig_means[min(4, K - 1)],
        "sigma_s9": sig_means[K - 1],
        "budget_s0": budgets[0],
        "budget_s4": budgets[min(4, K - 1)],
        "budget_s9": budgets[K - 1],
        "budget_mean": float(np.mean(list(budgets.values()))),
        "spread_p90_p10": float(np.mean(spreads)),
        "corr": float(np.mean(corrs)),
        "spearman": float(np.mean(spear_corrs)),
        "top20_bot20": float(np.mean(top_bot)),
        "sat_lo_pct": sat_lo,
        "sat_hi_pct": sat_hi,
    }


def verify_checkpoint(label: str, ckpt_path: str, device: str = "cuda", fit_steps: int = 128) -> Dict[str, Dict[str, float]]:
    print(f"\n==================== RAFE v3 Calibration: {label} ====================", flush=True)
    seed_everything(0)
    policy, cfg, payload = load_policy_checkpoint(ckpt_path, device=device)
    ensure_ms_asset_dir(cfg.paths.data_root)
    manifest = load_split_manifest(payload["manifest_path"])

    train_ds = ManiSkillChunkDataset(
        manifest["h5_path"],
        manifest["train_traj_keys"],
        obs_mode=cfg.env.obs_mode,
        horizon=policy.horizon,
        n_obs_steps=policy.n_obs_steps,
        preload_device=device,
    )
    val_ds = ManiSkillChunkDataset(
        manifest["h5_path"],
        manifest["val_traj_keys"],
        obs_mode=cfg.env.obs_mode,
        horizon=policy.horizon,
        n_obs_steps=policy.n_obs_steps,
        preload_device=device,
    )

    # 1) RAFE v3 (stage_norm) at it=0
    actor_v3 = PPOFlowActor(
        base_actor=copy.deepcopy(policy),
        method_mode="rafe",
        rafe_loss_mode="stage_norm",
        rafe_alpha=0.25,
        rafe_ema_decay=0.90,
        rafe_ratio_sq_max=9.0,
        noise_backbone="tcn",
        noise_time_scale=1000.0,
        base_sigma_schedule="linear",
        base_sigma_max=0.025,
        base_sigma_min=0.012,
        sigma_min=0.006,
        sigma_max=0.06,
        min_sampling_denoising_std=0.006,
        denoised_clip_value=3.0,
        final_action_clip_value=1.0,
    ).to(device)
    fit_noise_head(actor_v3, train_ds, steps=fit_steps, batch_size=32)
    res_it0 = evaluate_heldout_calibration(actor_v3, val_ds)
    rms_it0 = measure_residual_rms(actor_v3, val_ds)
    print(
        f"  [v3 it=0      ] raw_rms={rms_it0:.5f} | "
        f"sigma(s0/s4/s9)={res_it0['sigma_s0']:.4f}/{res_it0['sigma_s4']:.4f}/{res_it0['sigma_s9']:.4f} | "
        f"budget(s0/s4/s9)={res_it0['budget_s0']:.2f}/{res_it0['budget_s4']:.2f}/{res_it0['budget_s9']:.2f} | "
        f"spread={res_it0['spread_p90_p10']:.2f}x | pearson={res_it0['corr']:.3f} | spearman={res_it0['spearman']:.3f} | "
        f"top20/bot20={res_it0['top20_bot20']:.2f}x | sat(lo/hi)={res_it0['sat_lo_pct']:.2f}%/{res_it0['sat_hi_pct']:.2f}%",
        flush=True,
    )

    # 2) RAFE v3 (stage_norm) under simulated 3x residual RMS drift
    base_rms, drifted_rms = apply_calibrated_drift(actor_v3, val_ds, target_rms_mult=3.0)
    actor_v3.reset_rafe_ema()
    fit_noise_head(actor_v3, train_ds, steps=fit_steps, batch_size=32)
    res_drift = evaluate_heldout_calibration(actor_v3, val_ds)
    print(
        f"  [v3 3x-drift  ] raw_rms={drifted_rms:.5f} ({drifted_rms/base_rms:.2f}x) | "
        f"sigma(s0/s4/s9)={res_drift['sigma_s0']:.4f}/{res_drift['sigma_s4']:.4f}/{res_drift['sigma_s9']:.4f} | "
        f"budget(s0/s4/s9)={res_drift['budget_s0']:.2f}/{res_drift['budget_s4']:.2f}/{res_drift['budget_s9']:.2f} | "
        f"spread={res_drift['spread_p90_p10']:.2f}x | pearson={res_drift['corr']:.3f} | spearman={res_drift['spearman']:.3f} | "
        f"top20/bot20={res_drift['top20_bot20']:.2f}x | sat(lo/hi)={res_drift['sat_lo_pct']:.2f}%/{res_drift['sat_hi_pct']:.2f}%",
        flush=True,
    )

    # 3) Contrast: raw_nll ablation under the exact same 3x drifted actor!
    actor_raw = PPOFlowActor(
        base_actor=copy.deepcopy(actor_v3.base_actor),
        method_mode="rafe",
        rafe_loss_mode="raw_nll",
        rafe_sigma_floor=0.008,
        noise_backbone="tcn",
        noise_time_scale=1000.0,
        base_sigma_schedule="linear",
        base_sigma_max=0.025,
        base_sigma_min=0.012,
        sigma_min=0.006,
        sigma_max=0.06,
        min_sampling_denoising_std=0.006,
        denoised_clip_value=3.0,
        final_action_clip_value=1.0,
    ).to(device)
    fit_noise_head(actor_raw, train_ds, steps=fit_steps, batch_size=32)
    res_raw = evaluate_heldout_calibration(actor_raw, val_ds)
    print(
        f"  [raw_nll 3x   ] raw_rms={drifted_rms:.5f} ({drifted_rms/base_rms:.2f}x) | "
        f"sigma(s0/s4/s9)={res_raw['sigma_s0']:.4f}/{res_raw['sigma_s4']:.4f}/{res_raw['sigma_s9']:.4f} | "
        f"budget(s0/s4/s9)={res_raw['budget_s0']:.2f}/{res_raw['budget_s4']:.2f}/{res_raw['budget_s9']:.2f} | "
        f"spread={res_raw['spread_p90_p10']:.2f}x | pearson={res_raw['corr']:.3f} | spearman={res_raw['spearman']:.3f} | "
        f"top20/bot20={res_raw['top20_bot20']:.2f}x | sat(lo/hi)={res_raw['sat_lo_pct']:.2f}%/{res_raw['sat_hi_pct']:.2f}%",
        flush=True,
    )

    # Assertions for RAFE v3 acceptance targets
    for tag, r in [("it=0", res_it0), ("3x-drift", res_drift)]:
        for sk in ("budget_s0", "budget_s4", "budget_s9"):
            assert 0.75 <= r[sk] <= 1.05, f"{label} {tag} {sk}={r[sk]:.3f} out of [0.75, 1.05]"
        assert r["spread_p90_p10"] > 1.4, f"{label} {tag} spread={r['spread_p90_p10']:.2f}x <= 1.4x"
        assert r["spearman"] > 0.35 and max(r["corr"], r["spearman"]) > 0.25, (
            f"{label} {tag} held-out corr too low: pearson={r['corr']:.3f}, spearman={r['spearman']:.3f}"
        )
        assert r["sat_lo_pct"] < 1.0 and r["sat_hi_pct"] < 1.0, (
            f"{label} {tag} saturation too high: lo={r['sat_lo_pct']:.2f}%, hi={r['sat_hi_pct']:.2f}%"
        )

    print(f"  [PASS] {label} RAFE v3 calibration & 3x-drift invariance verified!", flush=True)
    return {"it0": res_it0, "drift_3x": res_drift, "raw_nll_3x": res_raw}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify RAFE v3 offline calibration on StackCube & PegInsertionSide")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()

    out_bc = Path("/media/Elements1/ljj/RAFE_ManiSkill/outputs/bc")
    verify_checkpoint(
        "StackCube-v1 (pd_ee_delta_pos, n=150)",
        str(out_bc / "bc_StackCube-v1_ee_pos_n150_fp32_seed0/checkpoints/best.ckpt"),
        device=args.device,
        fit_steps=args.steps,
    )
    verify_checkpoint(
        "PegInsertionSide-v1 (pd_joint_delta_pos, n=500)",
        str(out_bc / "bc_PegInsertionSide-v1_rl_joint_delta_n500_fp32_seed0/checkpoints/best.ckpt"),
        device=args.device,
        fit_steps=args.steps,
    )
    print("\nALL RAFE v3 OFFLINE CALIBRATION VERIFICATIONS PASSED!", flush=True)


if __name__ == "__main__":
    main()

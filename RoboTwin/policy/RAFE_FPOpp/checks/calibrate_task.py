#!/usr/bin/env python3
"""Generic Stage 1 calibration for RAFE-FPO++ on any RoboTwin 2.0 task config.

Measures:
1. RAFE v3 offline 1x / 3x-drift invariance (spread, budget, sat_hi, relative sigma drift, finite).
2. 3-tier base_sigma (A/B/C) vs deterministic BC (zero-latent ODE) & stochastic ODE over 16 matched
   real RoboTwin 2.0 episodes: rollout SR, episode reward, max task progress, clip frac, and
   chunk action dispersion (std across K=8 samples on matched observations).
3. bc_anchor_coeff (0.01 / 0.02 / 0.05) gradient norm ratio ||coeff * g_anc|| / ||g_fpo|| using
   the task's real actor_lr and real collected rollout batch.
"""

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rafe_fpopp.runtime import POLICY_ROOT, configure_paths

configure_paths()

import numpy as np
from omegaconf import OmegaConf
import torch

from rafe_fpopp.actor import RAFEFPOActor, execution_mask
from rafe_fpopp.checkpoint import load_payload, load_policy
from rafe_fpopp.loss import surrogate_loss
from rafe_fpopp.rafe_explorer import ExpertZarrIterator, RAFEExplorer
from rafe_fpopp.workspace import load_training_scene_pool, stack_observations


TIERS = [
    {"name": "Tier_A (0.025->0.012)", "short": "A", "max": 0.025, "min": 0.012, "smin": 0.006, "smax": 0.06},
    {"name": "Tier_B (0.035->0.015)", "short": "B", "max": 0.035, "min": 0.015, "smin": 0.006, "smax": 0.08},
    {"name": "Tier_C (0.042->0.012)", "short": "C", "max": 0.042, "min": 0.012, "smin": 0.006, "smax": 0.08},
]


def make_env_pool(cfg, n_envs=4):
    from maniflow.common.robotwin_env_pool import SubprocessEnvPool

    pool = load_training_scene_pool(cfg)
    if pool is not None:
        ordered = np.random.default_rng(int(cfg.seed)).permutation(pool["seeds"]).tolist()
    start = cfg.rollout.get("start_seed")
    start = int(start) if start is not None else 100000 * (int(cfg.seed) + 1)

    configs = []
    for idx in range(n_envs):
        ecfg = OmegaConf.to_container(cfg.env, resolve=True)
        ecfg.update(
            task_name=cfg.task_name,
            task_config=cfg.task_config,
            n_obs_steps=int(cfg.n_obs_steps),
            n_action_steps=int(cfg.n_action_steps),
            ckpt_setting=cfg.task_config,
            seed=int(cfg.seed) + idx,
            start_seed=start + idx * int(cfg.rollout.env_seed_stride),
        )
        if pool is not None:
            ecfg.update(
                start_seed=0,
                training_scene_seeds=ordered[idx::n_envs],
                training_scene_fingerprint=pool["scene_fingerprint"],
                expert_seed_cache_mode="off",
            )
            ecfg["scene_validation"] = OmegaConf.create(ecfg["scene_validation"])
        configs.append(ecfg)

    shapes = {key: (int(cfg.n_obs_steps), *meta.shape) for key, meta in cfg.shape_meta.obs.items()}
    return SubprocessEnvPool(configs, observation_shapes=shapes, worker_threads=1, timeout_sec=1800.0)


def eval_rollout(cfg, actor, rafe_explorer, zero_latent=False, n_episodes=16, collect_records=False):
    """Run n_episodes matched RoboTwin 2.0 episodes across 4 parallel envs."""
    n_envs = 4
    envs = make_env_pool(cfg, n_envs=n_envs)
    actor.rng.manual_seed(2026)
    try:
        obs_list = envs.reset()
        completed = 0
        successes = 0
        ep_returns = []
        ep_lens = []
        ep_max_progress = []
        running_ret = [0.0] * n_envs
        running_len = [0] * n_envs
        running_prog = [0.0] * n_envs
        clip_fracs = []
        sample_records = []
        probe_obs = []

        while completed < n_episodes:
            obs = stack_observations(obs_list, actor.device)
            if collect_records and len(probe_obs) < 8:
                probe_obs.append({k: v[:1].detach().cpu() for k, v in obs.items()})
            with torch.no_grad():
                features, plan = actor.encode(obs)
                actions, targets, clip_frac = actor.sample(
                    features, plan, zero_latent=zero_latent, rafe_explorer=rafe_explorer
                )
            clip_fracs.append(float(clip_frac))
            results = envs.step(actions.detach().cpu().numpy())
            for i, (next_obs, rew, term, trunc, info) in enumerate(results):
                running_ret[i] += float(rew)
                running_len[i] += int(info.get("executed_action_steps", 0))
                tp = info.get("task_progress")
                if isinstance(tp, dict) and "progress" in tp:
                    running_prog[i] = max(running_prog[i], float(tp["progress"]))
                elif "progress" in info:
                    running_prog[i] = max(running_prog[i], float(info["progress"]))
                if collect_records and len(sample_records) < 16:
                    sample_records.append(
                        (
                            features[i : i + 1].detach().cpu(),
                            plan[i : i + 1].detach().cpu() if plan is not None else None,
                            targets[i : i + 1].detach().cpu(),
                            int(info.get("executed_action_steps", 1)),
                            float(rew),
                        )
                    )
                if term or trunc:
                    if completed < n_episodes:
                        completed += 1
                        succ = bool(info.get("success", False))
                        successes += int(succ)
                        ep_returns.append(running_ret[i])
                        ep_lens.append(running_len[i])
                        ep_max_progress.append(1.0 if succ and running_prog[i] == 0.0 else running_prog[i])
                    running_ret[i] = 0.0
                    running_len[i] = 0.0
                    running_prog[i] = 0.0
            obs_list = [r[0] for r in results]

        out = {
            "episodes": completed,
            "successes": successes,
            "success_rate": successes / max(completed, 1),
            "return_mean": float(np.mean(ep_returns)) if ep_returns else 0.0,
            "progress_max_mean": float(np.mean(ep_max_progress)) if ep_max_progress else 0.0,
            "len_mean": float(np.mean(ep_lens)) if ep_lens else 0.0,
            "action_clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        }
        return out, sample_records, probe_obs
    finally:
        envs.close()


@torch.no_grad()
def measure_action_dispersion(actor, rafe_explorer, probe_obs, num_samples=8):
    """Measure normalized chunk action std across K=8 stochastic draws vs zero-latent deterministic BC."""
    if not probe_obs:
        return {"action_std_mean": 0.0, "l2_from_det_mean": 0.0}
    obs = {k: torch.cat([o[k] for o in probe_obs], dim=0).to(actor.device) for k in probe_obs[0]}
    features, plan = actor.encode(obs)
    start, end = actor.window

    _, det_targets, _ = actor.sample(features, plan, zero_latent=True, rafe_explorer=None)
    det_exec = det_targets[:, start:end, :].float()

    actor.rng.manual_seed(999)
    draws = []
    for _ in range(num_samples):
        _, tgt, _ = actor.sample(features, plan, zero_latent=False, rafe_explorer=rafe_explorer)
        draws.append(tgt[:, start:end, :].float())
    stacked = torch.stack(draws, dim=0)  # [K, B, Ta, D]
    std_mean = float(stacked.std(dim=0, unbiased=False).mean().item())
    l2_from_det = float((stacked - det_exec[None]).pow(2).sum(dim=-1).sqrt().mean().item())
    return {"action_std_mean": std_mean, "l2_from_det_mean": l2_from_det}


def calibrate_tier(tier, actor, expert_data, eval_batches, autocast_ctx):
    explorer = RAFEExplorer(
        cond_dim=int(actor.policy.obs_feature_dim),
        action_horizon=int(actor.policy.horizon),
        action_dim=int(actor.policy.action_dim),
        inference_steps=int(actor.inference_steps),
        base_sigma_schedule="linear",
        base_sigma_max=tier["max"],
        base_sigma_min=tier["min"],
        sigma_min=tier["smin"],
        sigma_max=tier["smax"],
        noise_backbone="tcn",
        noise_output_mode="full",
        noise_time_scale=1000.0,
        alpha=0.25,
        ema_decay=0.90,
        ratio_sq_max=9.0,
        renorm_clamped_ratio=True,
        seed=0,
        device=str(actor.device),
    )
    opt = torch.optim.AdamW(explorer.trainable_parameters(), lr=3e-4, weight_decay=1e-2)

    t0 = time.perf_counter()
    explorer.train()
    for _ in range(64):
        batch = expert_data.next_batch()
        opt.zero_grad(set_to_none=True)
        loss, _ = explorer.compute_expert_interpolation_noise_loss(
            actor=actor, batch=batch, update_ema=True, autocast_ctx=autocast_ctx
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(explorer.trainable_parameters(), 1.0)
        opt.step()
    warmup_sec = time.perf_counter() - t0

    def eval_offline(mod, scale=1.0):
        mod.eval()
        agg = {}
        gen = torch.Generator(device=actor.device).manual_seed(777)
        with torch.no_grad():
            for b in eval_batches:
                _, m = mod.compute_expert_interpolation_noise_loss(
                    actor=actor,
                    batch=b,
                    generator=gen,
                    update_ema=False,
                    autocast_ctx=autocast_ctx,
                    residual_scale_override=scale,
                    compute_correlations=True,
                )
                for k, v in m.items():
                    agg[k] = agg.get(k, 0.0) + float(v)
        return {k: v / len(eval_batches) for k, v in agg.items()}

    off_1x = eval_offline(explorer, scale=1.0)

    explorer_3x = copy.deepcopy(explorer)
    opt_3x = torch.optim.AdamW(explorer_3x.trainable_parameters(), lr=3e-4, weight_decay=1e-2)
    explorer_3x.train()
    for _ in range(32):
        batch = expert_data.next_batch()
        opt_3x.zero_grad(set_to_none=True)
        loss, _ = explorer_3x.compute_expert_interpolation_noise_loss(
            actor=actor,
            batch=batch,
            update_ema=True,
            autocast_ctx=autocast_ctx,
            residual_scale_override=3.0,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(explorer_3x.trainable_parameters(), 1.0)
        opt_3x.step()
    off_3x = eval_offline(explorer_3x, scale=3.0)

    sig1 = off_1x["noise_sigma_mean"]
    sig3 = off_3x["noise_sigma_mean"]
    rel_drift_3x = abs(sig3 - sig1) / max(sig1, 1e-12)
    all_finite = all(math.isfinite(v) for v in off_1x.values()) and all(math.isfinite(v) for v in off_3x.values())
    off_3x["sigma_rel_drift_vs_1x"] = rel_drift_3x
    off_3x["all_finite"] = all_finite
    return explorer, warmup_sec, off_1x, off_3x


def calibrate_bc_anchor(cfg, actor, sample_records, autocast_ctx):
    """Measure ||coeff * g_anc|| / ||g_fpo|| for 0.01/0.02/0.05 using task's real actor_lr."""
    actor_lr = float(cfg.ppo.actor_lr)
    work_policy = copy.deepcopy(actor.policy).to(actor.device).eval()
    ref_model = copy.deepcopy(actor.policy.model).to(actor.device).eval()
    ref_model.requires_grad_(False)
    work_actor = RAFEFPOActor(work_policy, seed=99, **OmegaConf.to_container(cfg.actor, resolve=True)).eval()
    opt = torch.optim.AdamW(
        work_actor.trainable_parameters(),
        lr=actor_lr,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        eps=float(cfg.ppo.get("actor_eps", 1e-5)),
    )

    n_use = min(8, len(sample_records))
    features = torch.cat([r[0] for r in sample_records[:n_use]], dim=0).to(actor.device)
    plan = (
        torch.cat([r[1] for r in sample_records[:n_use]], dim=0).to(actor.device)
        if sample_records[0][1] is not None
        else None
    )
    targets = torch.cat([r[2] for r in sample_records[:n_use]], dim=0).to(actor.device)
    executed = [r[3] for r in sample_records[:n_use]]
    mask = execution_mask(work_actor, executed)
    adv = torch.tensor([1.0, -1.0, 0.8, -0.8, 1.2, -1.2, 0.5, -0.5][:n_use], device=actor.device)

    with torch.no_grad():
        t_s, n_s = work_actor.draw_cfm(targets, 8)

    def compute_old_loss():
        with torch.no_grad():
            ol = []
            for s in range(0, 8, 2):
                with autocast_ctx():
                    ol.append(
                        work_actor.cfm_losses(
                            features[:4],
                            plan[:4] if plan is not None else None,
                            targets[:4],
                            t_s[:4, s : s + 2],
                            n_s[:4, s : s + 2],
                        )
                    )
            return torch.cat(ol, dim=1)

    old_loss_4 = compute_old_loss()

    def measure_ratio():
        opt.zero_grad(set_to_none=True)
        for s in range(0, 8, 2):
            with autocast_ctx():
                cur = work_actor.cfm_losses(
                    features[:4],
                    plan[:4] if plan is not None else None,
                    targets[:4],
                    t_s[:4, s : s + 2],
                    n_s[:4, s : s + 2],
                )
                loss_pg, _ = surrogate_loss(
                    old_loss_4[:, s : s + 2], cur, mask[:4], adv[:4], clip_coef=0.01, old_loss_cap=4.0, logratio_cap=5.0
                )
            (loss_pg * 0.25).backward()
        g_pg = math.sqrt(
            sum(p.grad.detach().float().square().sum().item() for p in work_actor.trainable_parameters() if p.grad is not None)
        )

        opt.zero_grad(set_to_none=True)
        gen = torch.Generator(device=actor.device).manual_seed(42)
        with autocast_ctx():
            anc = work_actor.bc_anchor_loss(
                features[:4], plan[:4] if plan is not None else None, targets[:4], ref_model, generator=gen
            )
        anc.backward()
        g_anc = math.sqrt(
            sum(p.grad.detach().float().square().sum().item() for p in work_actor.trainable_parameters() if p.grad is not None)
        )
        opt.zero_grad(set_to_none=True)
        return float(anc.detach().item()), g_pg, g_anc

    results = {"actor_lr": actor_lr}
    step_done = 0
    for milestone in (1, 16, 64, 160):
        while step_done < milestone:
            if step_done % 16 == 0:
                old_loss_4 = compute_old_loss()
            opt.zero_grad(set_to_none=True)
            for s in range(0, 8, 2):
                with autocast_ctx():
                    cur = work_actor.cfm_losses(
                        features[:4],
                        plan[:4] if plan is not None else None,
                        targets[:4],
                        t_s[:4, s : s + 2],
                        n_s[:4, s : s + 2],
                    )
                    loss_pg, _ = surrogate_loss(
                        old_loss_4[:, s : s + 2], cur, mask[:4], adv[:4], clip_coef=0.01, old_loss_cap=4.0, logratio_cap=5.0
                    )
                (loss_pg * 0.25).backward()
            torch.nn.utils.clip_grad_norm_(list(work_actor.trainable_parameters()), 1.0)
            opt.step()
            step_done += 1
        anc_val, g_pg, g_anc = measure_ratio()
        results[f"after_{milestone}_steps"] = {
            "anc_loss": anc_val,
            "g_fpo_norm": g_pg,
            "g_anc_norm_raw": g_anc,
            "ratio_0.01": (0.01 * g_anc) / max(g_pg, 1e-12),
            "ratio_0.02": (0.02 * g_anc) / max(g_pg, 1e-12),
            "ratio_0.05": (0.05 * g_anc) / max(g_pg, 1e-12),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-episodes", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml"),
        OmegaConf.load(args.config),
    )
    cfg.device = args.device
    task_name = str(cfg.task_name)
    out_json = (
        args.out_json
        if args.out_json is not None
        else Path(f"/media/Elements1/ljj/ManiFlow/outputs/rafe_fpopp_calibration/calibration_{task_name}.json")
    )

    payload = load_payload(cfg.checkpoint)
    policy, policy_cfg, _ = load_policy(payload, cfg.state_key, args.device)
    cfg.policy = policy_cfg
    cfg.n_obs_steps, cfg.horizon, cfg.n_action_steps = (
        int(policy.n_obs_steps),
        int(policy.horizon),
        int(policy.n_action_steps),
    )
    cfg.shape_meta = OmegaConf.create(policy.shape_meta) if hasattr(policy, "shape_meta") else policy_cfg.shape_meta

    actor = RAFEFPOActor(policy, seed=7183, **OmegaConf.to_container(cfg.actor, resolve=True)).eval()
    autocast_ctx = lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    expert_data = ExpertZarrIterator(
        zarr_path=str(cfg.rafe.expert_dataset_path),
        horizon=int(policy.horizon),
        n_obs_steps=int(policy.n_obs_steps),
        n_action_steps=int(policy.n_action_steps),
        action_dim=int(policy.action_dim),
        batch_size=16,
        seed=0,
        val_ratio=0.01,
        use_pc_color=bool(getattr(policy, "use_pc_color", True)),
        pointcloud_color_aug_cfg=None,
        task_name=task_name,
    )
    eval_batches = [expert_data.next_batch() for _ in range(4)]

    print(f"================ CALIBRATING {task_name} ================", flush=True)
    print(f"=== [Part 1] Deterministic BC (zero-latent ODE, {args.n_episodes} eps) ===", flush=True)
    det_rollout, sample_records, probe_obs = eval_rollout(
        cfg, actor, rafe_explorer=None, zero_latent=True, n_episodes=args.n_episodes, collect_records=True
    )
    ode_disp = measure_action_dispersion(actor, rafe_explorer=None, probe_obs=probe_obs)
    det_rollout["ode_stoch_action_std"] = ode_disp["action_std_mean"]
    det_rollout["ode_stoch_l2_from_det"] = ode_disp["l2_from_det_mean"]
    print(
        f"  Deterministic BC: sr={det_rollout['success_rate']*100:.1f}% ({det_rollout['successes']}/{det_rollout['episodes']}) "
        f"| ret={det_rollout['return_mean']:.3f} | prog={det_rollout['progress_max_mean']:.3f} "
        f"| len={det_rollout['len_mean']:.1f} | clip={det_rollout['action_clip_frac']*100:.2f}% "
        f"| ODE(x0~N) std={ode_disp['action_std_mean']:.4f} l2={ode_disp['l2_from_det_mean']:.4f}",
        flush=True,
    )

    tier_results = []
    for tier in TIERS:
        print(f"\n=== [Part 2] {task_name} | {tier['name']} ===", flush=True)
        explorer, warmup_sec, off_1x, off_3x = calibrate_tier(tier, actor, expert_data, eval_batches, autocast_ctx)
        print(
            f"  Offline 1x ({warmup_sec:.1f}s): rms={off_1x['noise_residual_rms']:.4f} | "
            f"budget(s0/s4/s9)={off_1x['noise_budget_ratio_by_step/0']:.2f}/{off_1x['noise_budget_ratio_by_step/4']:.2f}/{off_1x['noise_budget_ratio_by_step/9']:.2f} | "
            f"spread={off_1x['noise_rel_spread_p90_p10_mean']:.2f}x | "
            f"pearson={off_1x['noise_pearson_mean']:.3f} spearman={off_1x['noise_spearman_mean']:.3f} | "
            f"sat(lo/hi)={off_1x['noise_sigma_at_lower_bound_ratio']*100:.2f}%/{off_1x['noise_sigma_at_upper_bound_ratio']*100:.2f}%",
            flush=True,
        )
        print(
            f"  Offline 3x-drift: rms={off_3x['noise_residual_rms']:.4f} | "
            f"budget(s0/s4/s9)={off_3x['noise_budget_ratio_by_step/0']:.2f}/{off_3x['noise_budget_ratio_by_step/4']:.2f}/{off_3x['noise_budget_ratio_by_step/9']:.2f} | "
            f"spread={off_3x['noise_rel_spread_p90_p10_mean']:.2f}x | "
            f"sat(lo/hi)={off_3x['noise_sigma_at_lower_bound_ratio']*100:.2f}%/{off_3x['noise_sigma_at_upper_bound_ratio']*100:.2f}% | "
            f"drift_3x={off_3x['sigma_rel_drift_vs_1x']*100:.2f}% | finite={off_3x['all_finite']}",
            flush=True,
        )
        disp = measure_action_dispersion(actor, rafe_explorer=explorer, probe_obs=probe_obs)
        rollout, _, _ = eval_rollout(
            cfg, actor, rafe_explorer=explorer, zero_latent=False, n_episodes=args.n_episodes, collect_records=False
        )
        rollout.update(disp)
        print(
            f"  Real {args.n_episodes}-ep Rollout: sr={rollout['success_rate']*100:.1f}% ({rollout['successes']}/{rollout['episodes']}) "
            f"| ret={rollout['return_mean']:.3f} | prog={rollout['progress_max_mean']:.3f} "
            f"| len={rollout['len_mean']:.1f} | clip={rollout['action_clip_frac']*100:.2f}% "
            f"| disp_std={disp['action_std_mean']:.4f} l2_det={disp['l2_from_det_mean']:.4f}",
            flush=True,
        )
        tier_results.append(
            {
                "tier": tier,
                "warmup_sec": warmup_sec,
                "offline_1x": off_1x,
                "offline_3x": off_3x,
                "rollout_16ep": rollout,
            }
        )

    print(f"\n=== [Part 3] {task_name} | bc_anchor_coeff Gradient Ratio (lr={cfg.ppo.actor_lr}) ===", flush=True)
    anchor_results = calibrate_bc_anchor(cfg, actor, sample_records, autocast_ctx)
    for k, v in anchor_results.items():
        if isinstance(v, dict):
            print(
                f"  {k}: anc_loss={v['anc_loss']:.6e} | ||g_fpo||={v['g_fpo_norm']:.4f} | ||g_anc_raw||={v['g_anc_norm_raw']:.4f} | "
                f"r(0.01)={v['ratio_0.01']*100:.2f}% | r(0.02)={v['ratio_0.02']*100:.2f}% | r(0.05)={v['ratio_0.05']*100:.2f}%",
                flush=True,
            )

    summary = {
        "task_name": task_name,
        "config": str(args.config),
        "det_bc_rollout_16ep": det_rollout,
        "tiers": tier_results,
        "bc_anchor": anchor_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[CALIBRATION SAVED] {out_json}", flush=True)


if __name__ == "__main__":
    main()

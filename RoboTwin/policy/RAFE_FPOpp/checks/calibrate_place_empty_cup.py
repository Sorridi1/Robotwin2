#!/usr/bin/env python3
"""Phase 1 Gate 2: Calibrate base_sigma (3 tiers: offline 1x/3x + real 16-ep rollout) & bc_anchor_coeff."""

import argparse
from contextlib import nullcontext
import copy
import json
import math
import os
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
from rafe_fpopp.workspace import stack_observations


TIERS = [
    {"name": "A (0.025->0.012)", "max": 0.025, "min": 0.012, "smin": 0.006, "smax": 0.06},
    {"name": "B (0.035->0.015)", "max": 0.035, "min": 0.015, "smin": 0.006, "smax": 0.08},
    {"name": "C (0.042->0.012)", "max": 0.042, "min": 0.012, "smin": 0.006, "smax": 0.08},
]


def make_env_pool(cfg, n_envs=4, start_seed=900000):
    from maniflow.common.robotwin_env_pool import SubprocessEnvPool

    configs = []
    for idx in range(n_envs):
        ecfg = OmegaConf.to_container(cfg.env, resolve=True)
        ecfg.update(
            task_name=cfg.task_name,
            task_config=cfg.task_config,
            n_obs_steps=int(cfg.n_obs_steps),
            n_action_steps=int(cfg.n_action_steps),
            ckpt_setting=cfg.task_config,
            seed=idx,
            start_seed=start_seed + idx * 1000,
        )
        configs.append(ecfg)
    shapes = {key: (int(cfg.n_obs_steps), *meta.shape) for key, meta in cfg.shape_meta.obs.items()}
    return SubprocessEnvPool(configs, observation_shapes=shapes, worker_threads=1, timeout_sec=1800.0)


def eval_rollout_16ep(cfg, actor, rafe_explorer, n_episodes=16, start_seed=900000):
    """Run exact matched n_episodes real place_empty_cup rollouts (4 parallel envs)."""
    n_envs = 4
    envs = make_env_pool(cfg, n_envs=n_envs, start_seed=start_seed)
    actor.rng.manual_seed(2026)
    try:
        obs_list = envs.reset()
        completed = 0
        successes = 0
        ep_returns = []
        ep_lens = []
        running_ret = [0.0] * n_envs
        running_len = [0] * n_envs
        clip_fracs = []
        all_targets = []
        collected_batch = []

        while completed < n_episodes:
            obs = stack_observations(obs_list, actor.device)
            with torch.no_grad():
                features, plan = actor.encode(obs)
                actions, targets, clip_frac = actor.sample(
                    features, plan, zero_latent=False, rafe_explorer=rafe_explorer
                )
            clip_fracs.append(float(clip_frac))
            all_targets.append(targets.detach().cpu())
            results = envs.step(actions.detach().cpu().numpy())
            for i, (next_obs, rew, term, trunc, info) in enumerate(results):
                running_ret[i] += float(rew)
                running_len[i] += int(info.get("executed_action_steps", 0))
                if len(collected_batch) < 16 and completed < 4:
                    collected_batch.append(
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
                        successes += int(bool(info.get("success", False)))
                        ep_returns.append(running_ret[i])
                        ep_lens.append(running_len[i])
                    running_ret[i] = 0.0
                    running_len[i] = 0
            obs_list = [r[0] for r in results]

        return {
            "episodes": completed,
            "successes": successes,
            "success_rate": successes / max(completed, 1),
            "return_mean": float(np.mean(ep_returns)) if ep_returns else 0.0,
            "len_mean": float(np.mean(ep_lens)) if ep_lens else 0.0,
            "action_clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "chunks": len(clip_fracs),
            "sample_records": collected_batch,
        }
    finally:
        envs.close()


def calibrate_tier(tier, cfg, actor, expert_data, eval_batches, autocast_ctx):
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

    # 1. Warmup 64 steps on expert Zarr.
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

    def eval_offline(scale=1.0):
        explorer.eval()
        agg = {}
        gen = torch.Generator(device=actor.device).manual_seed(777)
        with torch.no_grad():
            for b in eval_batches:
                _, m = explorer.compute_expert_interpolation_noise_loss(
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

    off_1x = eval_offline(scale=1.0)

    # Simulate 3x actor drift: 32 alternating refresh steps with 3x residual scaling.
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

    explorer_3x.eval()
    agg3 = {}
    gen3 = torch.Generator(device=actor.device).manual_seed(777)
    with torch.no_grad():
        for b in eval_batches:
            _, m = explorer_3x.compute_expert_interpolation_noise_loss(
                actor=actor,
                batch=b,
                generator=gen3,
                update_ema=False,
                autocast_ctx=autocast_ctx,
                residual_scale_override=3.0,
                compute_correlations=True,
            )
            for k, v in m.items():
                agg3[k] = agg3.get(k, 0.0) + float(v)
    off_3x = {k: v / len(eval_batches) for k, v in agg3.items()}

    return explorer, warmup_sec, off_1x, off_3x


def calibrate_bc_anchor(cfg, actor, sample_records, autocast_ctx):
    """Measure ||coeff * g_anc|| / ||g_pg|| after realistic FPO++ updates (16 & 64 steps)."""
    work_policy = copy.deepcopy(actor.policy).to(actor.device).eval()
    ref_model = copy.deepcopy(actor.policy.model).to(actor.device).eval()
    ref_model.requires_grad_(False)
    work_actor = RAFEFPOActor(work_policy, seed=99, **OmegaConf.to_container(cfg.actor, resolve=True)).eval()
    opt = torch.optim.AdamW(work_actor.trainable_parameters(), lr=3e-6, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-5)

    features = torch.cat([r[0] for r in sample_records[:8]], dim=0).to(actor.device)
    plan = torch.cat([r[1] for r in sample_records[:8]], dim=0).to(actor.device) if sample_records[0][1] is not None else None
    targets = torch.cat([r[2] for r in sample_records[:8]], dim=0).to(actor.device)
    executed = [r[3] for r in sample_records[:8]]
    mask = execution_mask(work_actor, executed)
    adv = torch.tensor([1.0, -1.0, 0.8, -0.8, 1.2, -1.2, 0.5, -0.5], device=actor.device)

    with torch.no_grad():
        t_s, n_s = work_actor.draw_cfm(targets, 8)
        old_losses = []
        for s in range(0, 8, 2):
            with autocast_ctx():
                old_losses.append(work_actor.cfm_losses(features[:4], plan[:4] if plan is not None else None, targets[:4], t_s[:4, s:s+2], n_s[:4, s:s+2]))
        old_loss_4 = torch.cat(old_losses, dim=1)

    def measure_ratio():
        # 1) Policy gradient norm ||g_pg|| on 4-sample microbatch (8 MC samples).
        opt.zero_grad(set_to_none=True)
        for s in range(0, 8, 2):
            with autocast_ctx():
                cur = work_actor.cfm_losses(features[:4], plan[:4] if plan is not None else None, targets[:4], t_s[:4, s:s+2], n_s[:4, s:s+2])
                loss_pg, _ = surrogate_loss(old_loss_4[:, s:s+2], cur, mask[:4], adv[:4], clip_coef=0.01, old_loss_cap=4.0, logratio_cap=5.0)
            (loss_pg * 0.25).backward()
        g_pg_sq = sum(p.grad.detach().float().square().sum().item() for p in work_actor.trainable_parameters() if p.grad is not None)
        g_pg_norm = math.sqrt(g_pg_sq)

        # 2) Raw BC anchor gradient norm ||g_anc|| (for coeff=1.0).
        opt.zero_grad(set_to_none=True)
        gen = torch.Generator(device=actor.device).manual_seed(42)
        with autocast_ctx():
            anc = work_actor.bc_anchor_loss(features[:4], plan[:4] if plan is not None else None, targets[:4], ref_model, generator=gen)
        anc.backward()
        g_anc_sq = sum(p.grad.detach().float().square().sum().item() for p in work_actor.trainable_parameters() if p.grad is not None)
        g_anc_norm = math.sqrt(g_anc_sq)
        opt.zero_grad(set_to_none=True)
        return float(anc.detach().item()), g_pg_norm, g_anc_norm

    results = {}
    step_done = 0
    for milestone in (1, 16, 64):
        while step_done < milestone:
            opt.zero_grad(set_to_none=True)
            # Recompute old_loss every 16 steps (like a new rollout iteration).
            if step_done % 16 == 0:
                with torch.no_grad():
                    ol = []
                    for s in range(0, 8, 2):
                        with autocast_ctx():
                            ol.append(work_actor.cfm_losses(features[:4], plan[:4] if plan is not None else None, targets[:4], t_s[:4, s:s+2], n_s[:4, s:s+2]))
                    old_loss_4 = torch.cat(ol, dim=1)
            for s in range(0, 8, 2):
                with autocast_ctx():
                    cur = work_actor.cfm_losses(features[:4], plan[:4] if plan is not None else None, targets[:4], t_s[:4, s:s+2], n_s[:4, s:s+2])
                    loss_pg, _ = surrogate_loss(old_loss_4[:, s:s+2], cur, mask[:4], adv[:4], clip_coef=0.01, old_loss_cap=4.0, logratio_cap=5.0)
                (loss_pg * 0.25).backward()
            torch.nn.utils.clip_grad_norm_(list(work_actor.trainable_parameters()), 1.0)
            opt.step()
            step_done += 1
        anc_val, g_pg, g_anc = measure_ratio()
        results[f"after_{milestone}_steps"] = {
            "anc_loss": anc_val,
            "g_pg_norm": g_pg,
            "g_anc_norm_raw": g_anc,
            "ratio_coeff_0.02": (0.02 * g_anc) / max(g_pg, 1e-12),
            "ratio_coeff_0.01": (0.01 * g_anc) / max(g_pg, 1e-12),
            "ratio_coeff_0.0": 0.0,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-episodes", type=int, default=16)
    parser.add_argument("--only-anchor", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("/media/Elements1/ljj/ManiFlow/outputs/rafe_fpopp/calibration_place_empty_cup.json"))
    args = parser.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml"),
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_place_empty_cup.yaml"),
    )
    cfg.device = args.device
    payload = load_payload(cfg.checkpoint)
    policy, policy_cfg, _ = load_policy(payload, cfg.state_key, args.device)
    cfg.policy = policy_cfg
    cfg.n_obs_steps, cfg.horizon, cfg.n_action_steps = int(policy.n_obs_steps), int(policy.horizon), int(policy.n_action_steps)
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
        task_name=str(cfg.task_name),
    )
    # Fixed 4-batch offline eval set (64 expert windows).
    eval_batches = [expert_data.next_batch() for _ in range(4)]

    if args.only_anchor:
        # Build realistic 8-sample batch from expert zarr observations + actor rollout actions.
        batch = eval_batches[0]
        obs = {k: v[:8, : int(cfg.n_obs_steps)].to(actor.device, dtype=torch.float32) for k, v in batch["obs"].items()}
        with torch.no_grad():
            features, plan = actor.encode(obs)
            _, targets, _ = actor.sample(features, plan, zero_latent=False, rafe_explorer=None)
        exec_len = actor.window[1] - actor.window[0]
        sample_records = [
            (
                features[i : i + 1].detach().cpu(),
                plan[i : i + 1].detach().cpu() if plan is not None else None,
                targets[i : i + 1].detach().cpu(),
                exec_len,
                0.0,
            )
            for i in range(8)
        ]
        print("=== [Part 3] Calibrating bc_anchor_coeff Gradient Norm Ratio ===", flush=True)
        anchor_results = calibrate_bc_anchor(cfg, actor, sample_records, autocast_ctx)
        for k, v in anchor_results.items():
            print(
                f"  {k}: anc_loss={v['anc_loss']:.6e} | ||g_pg||={v['g_pg_norm']:.4f} | ||g_anc_raw||={v['g_anc_norm_raw']:.4f} | "
                f"ratio(0.02)={v['ratio_coeff_0.02']*100:.2f}% | ratio(0.01)={v['ratio_coeff_0.01']*100:.2f}%",
                flush=True,
            )
        return

    print("=== [Part 1] Pure ODE Baseline (16-ep real place_empty_cup rollout) ===", flush=True)
    ode_rollout = eval_rollout_16ep(cfg, actor, rafe_explorer=None, n_episodes=args.n_episodes)
    sample_records = ode_rollout.pop("sample_records")
    print(
        f"  ODE Baseline: sr={ode_rollout['success_rate']*100:.1f}% ({ode_rollout['successes']}/{ode_rollout['episodes']}) "
        f"| ret={ode_rollout['return_mean']:.3f} | len={ode_rollout['len_mean']:.1f} | clip={ode_rollout['action_clip_frac']*100:.2f}%",
        flush=True,
    )

    tier_results = []
    for tier in TIERS:
        print(f"\n=== [Part 2] Calibrating Tier {tier['name']} ===", flush=True)
        explorer, warmup_sec, off_1x, off_3x = calibrate_tier(
            tier, cfg, actor, expert_data, eval_batches, autocast_ctx
        )
        print(
            f"  Offline 1x ({warmup_sec:.1f}s warmup): rms={off_1x['noise_residual_rms']:.4f} | "
            f"budget(s0/s4/s9)={off_1x['noise_budget_ratio_by_step/0']:.2f}/{off_1x['noise_budget_ratio_by_step/4']:.2f}/{off_1x['noise_budget_ratio_by_step/9']:.2f} | "
            f"spread={off_1x['noise_rel_spread_p90_p10_mean']:.2f}x | "
            f"pearson={off_1x['noise_pearson_mean']:.3f} spearman={off_1x['noise_spearman_mean']:.3f} top/bot={off_1x['noise_top20_bot20_mean']:.2f}x | "
            f"sat(lo/hi)={off_1x['noise_sigma_at_lower_bound_ratio']*100:.2f}%/{off_1x['noise_sigma_at_upper_bound_ratio']*100:.2f}%",
            flush=True,
        )
        print(
            f"  Offline 3x-drift: rms={off_3x['noise_residual_rms']:.4f} | "
            f"budget(s0/s4/s9)={off_3x['noise_budget_ratio_by_step/0']:.2f}/{off_3x['noise_budget_ratio_by_step/4']:.2f}/{off_3x['noise_budget_ratio_by_step/9']:.2f} | "
            f"spread={off_3x['noise_rel_spread_p90_p10_mean']:.2f}x | "
            f"pearson={off_3x['noise_pearson_mean']:.3f} spearman={off_3x['noise_spearman_mean']:.3f} top/bot={off_3x['noise_top20_bot20_mean']:.2f}x | "
            f"sat(lo/hi)={off_3x['noise_sigma_at_lower_bound_ratio']*100:.2f}%/{off_3x['noise_sigma_at_upper_bound_ratio']*100:.2f}%",
            flush=True,
        )
        rollout = eval_rollout_16ep(cfg, actor, rafe_explorer=explorer, n_episodes=args.n_episodes)
        rollout.pop("sample_records", None)
        print(
            f"  Real 16-ep Rollout: sr={rollout['success_rate']*100:.1f}% ({rollout['successes']}/{rollout['episodes']}) "
            f"| ret={rollout['return_mean']:.3f} | len={rollout['len_mean']:.1f} | clip={rollout['action_clip_frac']*100:.2f}%",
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

    print("\n=== [Part 3] Calibrating bc_anchor_coeff Gradient Norm Ratio ===", flush=True)
    anchor_results = calibrate_bc_anchor(cfg, actor, sample_records, autocast_ctx)
    for k, v in anchor_results.items():
        print(
            f"  {k}: anc_loss={v['anc_loss']:.6e} | ||g_pg||={v['g_pg_norm']:.4f} | ||g_anc_raw||={v['g_anc_norm_raw']:.4f} | "
            f"ratio(0.02)={v['ratio_coeff_0.02']*100:.2f}% | ratio(0.01)={v['ratio_coeff_0.01']*100:.2f}%",
            flush=True,
        )

    summary = {
        "ode_rollout_16ep": ode_rollout,
        "tiers": tier_results,
        "bc_anchor": anchor_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[CALIBRATION SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

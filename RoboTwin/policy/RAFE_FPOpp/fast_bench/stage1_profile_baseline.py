#!/usr/bin/env python3
"""Stage 1.1: Exact stage-by-stage timing profile of 1 full baseline RAFE-FPO++ iteration
on RoboTwin 2.0 (lift_pot, 181M model, n_envs=4, n_steps=64, shader=rt/spp=32/depth=8/oidn).
"""

import json
import os
import shutil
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

from rafe_fpopp.buffer import FPOBuffer, cpu_copy
from rafe_fpopp.actor import execution_mask
from rafe_fpopp.workspace import Workspace, stack_observations


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    out_root = Path("/media/Elements1/ljj/ManiFlow/outputs/fast_dit_small")
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / "_tmp_profile_baseline"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.merge(
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml"),
        OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_lift_pot.yaml"),
    )
    cfg.output_dir = str(tmp_dir)
    cfg.device = "cuda:0"
    # Force Actor + Critic backprop on iteration 1 to profile real steady-state training iter
    cfg.ppo.critic_warmup_iterations = 0
    cfg.validation.interval = 0
    cfg.validation.run_final = False

    print("[Stage 1.1] Initializing baseline Workspace (181M, lift_pot, rt/32spp/depth8/oidn, n_envs=4)...", flush=True)
    t_init0 = time.perf_counter()
    ws = Workspace(cfg)
    sync()
    t_init = time.perf_counter() - t_init0

    n_actor_params = sum(p.numel() for p in ws.actor.policy.parameters())
    n_dit_params = sum(p.numel() for p in ws.actor.policy.model.parameters())
    n_enc_params = sum(p.numel() for p in ws.actor.policy.obs_encoder.parameters())
    n_critic_params = sum(p.numel() for p in ws.critic.parameters())
    n_noise_params = sum(p.numel() for p in ws.rafe_explorer.noise_head.parameters()) if ws.rafe_explorer is not None else 0
    print(
        f"[Stage 1.1] Params: actor={n_actor_params/1e6:.2f}M (dit={n_dit_params/1e6:.2f}M, enc={n_enc_params/1e6:.2f}M) | "
        f"critic={n_critic_params/1e6:.2f}M | noise_head={n_noise_params/1e6:.2f}M | init={t_init:.2f}s",
        flush=True,
    )

    # Brief 4-step noise head warmup so noise_head / EMA are initialized cleanly
    ws.noise_nll_update(gradient_steps=4, tag="InitWarmup")
    sync()

    # Create SubprocessEnvPool (n_envs=4)
    t_pool0 = time.perf_counter()
    envs = ws._make_envs()
    t_pool_create = time.perf_counter() - t_pool0
    print(f"[Stage 1.1] SubprocessEnvPool(n_envs={cfg.rollout.n_envs}) created in {t_pool_create:.2f}s", flush=True)

    try:
        # 1. Profile collect() with fine-grained timing
        buffer = FPOBuffer()
        ws.actor.eval()
        ws.critic.eval()
        if ws.rafe_explorer is not None:
            ws.rafe_explorer.eval()
        rollout_zero_latent = bool(cfg.fpo.get("rollout_zero_latent", False))

        t_reset0 = time.perf_counter()
        observations = envs.reset()
        t_env_reset = time.perf_counter() - t_reset0
        ws._remember_resets(envs.last_reset_infos)

        t_env_step = 0.0
        t_gpu_encode = 0.0
        t_gpu_sample = 0.0
        t_gpu_old_cfm = 0.0
        t_gpu_critic = 0.0
        t_cpu_overhead = 0.0

        episodes = 0
        successes = 0
        action_steps = 0
        n_steps = int(cfg.rollout.n_steps)
        n_envs = int(cfg.rollout.n_envs)

        t_collect_start = time.perf_counter()
        for step_idx in range(n_steps):
            t0 = time.perf_counter()
            obs = stack_observations(observations, ws.device)
            stored_obs = cpu_copy(obs)
            sync()
            t_cpu_overhead += time.perf_counter() - t0

            with torch.no_grad():
                t0 = time.perf_counter()
                features, plan = ws.actor.encode(obs)
                sync()
                t_gpu_encode += time.perf_counter() - t0

                t0 = time.perf_counter()
                actions, targets, clipping = ws.actor.sample(
                    features,
                    plan,
                    zero_latent=rollout_zero_latent,
                    rafe_explorer=ws.rafe_explorer if ws.rafe_enabled else None,
                )
                sync()
                t_gpu_sample += time.perf_counter() - t0

                t0 = time.perf_counter()
                time_sample, noise = ws.actor.draw_cfm(targets, int(cfg.fpo.mc_samples))
                old_losses = []
                for start in range(0, noise.shape[1], int(cfg.fpo.mc_batch_size)):
                    end = start + int(cfg.fpo.mc_batch_size)
                    with ws._autocast():
                        old_losses.append(
                            ws.actor.cfm_losses(
                                features, plan, targets, time_sample[:, start:end], noise[:, start:end]
                            )
                        )
                old_loss = torch.cat(old_losses, dim=1)
                sync()
                t_gpu_old_cfm += time.perf_counter() - t0

                t0 = time.perf_counter()
                values = ws.critic(obs)
                sync()
                t_gpu_critic += time.perf_counter() - t0

            t0 = time.perf_counter()
            act_np = actions.detach().cpu().numpy()
            t_cpu_overhead += time.perf_counter() - t0

            t0 = time.perf_counter()
            results = envs.step(act_np)
            t_env_step += time.perf_counter() - t0

            t0 = time.perf_counter()
            infos = [r[4] for r in results]
            executed = [int(info["executed_action_steps"]) for info in infos]
            buffer.add(
                obs=stored_obs,
                features=features,
                plan=plan,
                actions=targets,
                time=time_sample,
                noise=noise,
                old_loss=old_loss,
                mask=execution_mask(ws.actor, executed),
                value=values,
                reward=torch.tensor([r[1] for r in results], dtype=torch.float32),
                terminated=torch.tensor([r[2] for r in results]),
                truncated=torch.tensor([r[3] for r in results]),
            )
            action_steps += sum(executed)
            ws._remember_resets(infos)
            episodes += sum(bool(r[2] or r[3]) for r in results)
            successes += sum(bool(r[4].get("success", False)) and bool(r[2] or r[3]) for r in results)
            observations = [r[0] for r in results]
            t_cpu_overhead += time.perf_counter() - t0

            if (step_idx + 1) in (1, 16, 32, 48, 64):
                el = time.perf_counter() - t_collect_start
                print(
                    f"  [Rollout {step_idx+1:2d}/{n_steps}] elapsed={el:5.1f}s | env_step={t_env_step:5.1f}s | "
                    f"gpu_inf={t_gpu_encode+t_gpu_sample+t_gpu_old_cfm+t_gpu_critic:5.1f}s | ep={episodes} | act_steps={action_steps}",
                    flush=True,
                )

        t0 = time.perf_counter()
        with torch.no_grad():
            last_values = ws.critic(stack_observations(observations, ws.device))
        sync()
        t_gpu_critic += time.perf_counter() - t0

        t0 = time.perf_counter()
        data = buffer.finish(
            last_values,
            gamma=float(cfg.ppo.gamma),
            gae_lambda=float(cfg.ppo.gae_lambda),
            reward_scaler=ws.reward_scaler,
            reward_scale=float(cfg.ppo.reward_scale_const),
        )
        t_cpu_overhead += time.perf_counter() - t0
    finally:
        envs.close()

    t_env_total = t_env_reset + t_env_step
    t_rollout_gpu_total = t_gpu_encode + t_gpu_sample + t_gpu_old_cfm + t_gpu_critic

    # 2. Profile workspace.update(data) (FPO++ Actor + Critic backprop)
    sync()
    t0 = time.perf_counter()
    upd_metrics = ws.update(data)
    sync()
    t_update = time.perf_counter() - t0
    print(f"[Stage 1.1] workspace.update() (181M Actor+Critic): {t_update:.2f}s | actor_enabled={upd_metrics.get('update/actor_enabled')}", flush=True)

    # 3. Profile noise_nll_update(16 steps)
    sync()
    t0 = time.perf_counter()
    nll_metrics = ws.noise_nll_update(gradient_steps=int(cfg.rafe.gradient_steps), tag="Profile16")
    sync()
    t_noise_nll = time.perf_counter() - t0
    print(f"[Stage 1.1] noise_nll_update(16 steps): {t_noise_nll:.2f}s", flush=True)

    # 4. Profile save() to HDD
    t0 = time.perf_counter()
    ckpt_path = ws.save(name="_bench_tmp", full=True)
    t_save = time.perf_counter() - t0
    ckpt_size_mb = Path(ckpt_path).stat().st_size / (1024 ** 2)
    print(f"[Stage 1.1] save(full=True): {t_save:.2f}s | size={ckpt_size_mb:.1f} MiB ({ckpt_size_mb/1024:.2f} GiB)", flush=True)

    t_iter_total = t_env_total + t_rollout_gpu_total + t_cpu_overhead + t_update + t_noise_nll + t_save
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

    result = {
        "task": "lift_pot",
        "model_params_M": {
            "actor_total": round(n_actor_params / 1e6, 3),
            "dit_backbone": round(n_dit_params / 1e6, 3),
            "dp3_encoder": round(n_enc_params / 1e6, 3),
            "critic": round(n_critic_params / 1e6, 3),
            "noise_head": round(n_noise_params / 1e6, 3),
        },
        "config": {
            "n_envs": n_envs,
            "n_steps": n_steps,
            "chunks_per_iter": n_envs * n_steps,
            "rendering": OmegaConf.to_container(cfg.env.rendering, resolve=True),
            "ppo_batch_size": int(cfg.ppo.batch_size),
            "ppo_grad_accum": int(cfg.ppo.grad_accum_steps),
            "ppo_update_epochs": int(cfg.ppo.update_epochs),
            "fpo_mc_samples": int(cfg.fpo.mc_samples),
            "fpo_mc_batch_size": int(cfg.fpo.mc_batch_size),
            "rafe_gradient_steps": int(cfg.rafe.gradient_steps),
        },
        "rollout_stats": {
            "completed_episodes": episodes,
            "successes": successes,
            "action_steps": action_steps,
            "avg_action_steps_per_chunk": round(action_steps / max(n_envs * n_steps, 1), 2),
            "avg_action_steps_per_ep_est": round(action_steps / max(episodes, 1), 2) if episodes > 0 else None,
        },
        "timings_sec": {
            "env_reset": round(t_env_reset, 3),
            "env_step": round(t_env_step, 3),
            "env_total": round(t_env_total, 3),
            "rollout_gpu_encode": round(t_gpu_encode, 3),
            "rollout_gpu_sample": round(t_gpu_sample, 3),
            "rollout_gpu_old_cfm": round(t_gpu_old_cfm, 3),
            "rollout_gpu_critic": round(t_gpu_critic, 3),
            "rollout_gpu_total": round(t_rollout_gpu_total, 3),
            "rollout_cpu_overhead": round(t_cpu_overhead, 3),
            "update_fpopp": round(t_update, 3),
            "noise_nll_update": round(t_noise_nll, 3),
            "save_ckpt_hdd": round(t_save, 3),
            "iter_total": round(t_iter_total, 3),
            "pool_startup_once": round(t_pool_create, 3),
        },
        "shares_pct": {
            "env_reset_plus_step": round(100.0 * t_env_total / t_iter_total, 2),
            "rollout_gpu_total": round(100.0 * t_rollout_gpu_total / t_iter_total, 2),
            "rollout_cpu_overhead": round(100.0 * t_cpu_overhead / t_iter_total, 2),
            "update_fpopp": round(100.0 * t_update / t_iter_total, 2),
            "noise_nll_update": round(100.0 * t_noise_nll / t_iter_total, 2),
            "save_ckpt_hdd": round(100.0 * t_save / t_iter_total, 2),
        },
        "ckpt_size_mib": round(ckpt_size_mb, 2),
        "peak_torch_vram_mib": round(peak_vram_mib, 1),
    }

    out_json = out_root / "stage1_1_baseline.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== STAGE 1.1 BASELINE BREAKDOWN ===", flush=True)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)

    # Clean temporary workspace dir
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[SAVED] {out_json}", flush=True)


if __name__ == "__main__":
    main()

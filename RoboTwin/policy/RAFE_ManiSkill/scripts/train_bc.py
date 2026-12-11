#!/usr/bin/env python3
"""BC Pretraining for Lightweight ManiFlow DiT-X-Small (~10M) on ManiSkill 3."""

import argparse
import copy
import math
import sys
import time
from pathlib import Path
from typing import Dict

from omegaconf import OmegaConf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rafe_ms.utils.seed import ensure_ms_asset_dir, seed_everything
from rafe_ms.utils.config import load_config, resolve_paths, save_config
from rafe_ms.utils.logger import MetricsLogger
from rafe_ms.utils.checkpoint import save_policy_checkpoint
from rafe_ms.data.demo_pipeline import load_split_manifest
from rafe_ms.data.dataset import ManiSkillChunkDataset
from rafe_ms.models.ema import EMAModel
from rafe_ms.models.maniflow_policy import ManiFlowPolicy
from rafe_ms.envs.evaluator import ParallelEvaluator


def _resolve_manifest_path(cfg) -> Path:
    if cfg.data.manifest_path:
        p = Path(cfg.data.manifest_path)
        if not p.exists():
            raise FileNotFoundError(f"Configured manifest_path not found: {p}")
        return p
    candidate = (
        Path(cfg.paths.demos_dir)
        / cfg.env.task_id
        / cfg.data.demo_source
        / f"split.{cfg.env.obs_mode}.{cfg.env.control_mode}.train{int(cfg.data.num_train_demos)}_val{int(cfg.data.num_val_demos)}.json"
    )
    if not candidate.exists():
        raise FileNotFoundError(
            f"Demo split manifest not found at {candidate}. Run scripts/prepare_demos.py first!"
        )
    return candidate


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def _compute_val_loss(
    policy: ManiFlowPolicy,
    val_ds: ManiSkillChunkDataset,
    batch_size: int,
    device: torch.device,
    num_batches: int = 8,
) -> Dict[str, float]:
    was_training = policy.training
    policy.eval()
    gen = torch.Generator(device=device if val_ds._preloaded_actions is not None else "cpu")
    gen.manual_seed(12345)
    totals: Dict[str, float] = {}
    for _ in range(num_batches):
        batch = val_ds.sample_batch(batch_size=min(batch_size, len(val_ds)), device=device, generator=gen)
        _, metrics = policy.compute_loss(batch, ema_policy=policy)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + float(v)
    if was_training:
        policy.train()
    return {f"val/{k}": v / num_batches for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ManiFlow DiT-X-Small BC policy on ManiSkill 3")
    parser.add_argument("--task", type=str, required=True, help="Task config name (e.g. stack_cube, peg_insertion_side)")
    parser.add_argument("--base", type=str, default=None, help="Optional custom base.yaml path")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()

    cfg = load_config(base_config=args.base, task_config=args.task, overrides=args.overrides)
    ensure_ms_asset_dir(cfg.paths.data_root)
    resolve_paths(cfg)
    seed_everything(int(cfg.seed))

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    manifest_path = _resolve_manifest_path(cfg)
    manifest = load_split_manifest(str(manifest_path))

    run_name = cfg.bc.run_name or (
        f"bc_{cfg.env.task_id}_{cfg.env.obs_mode}_{cfg.env.control_mode}"
        f"_n{manifest['num_train']}_emb{cfg.model.backbone.n_emb}_seed{cfg.seed}"
    )
    run_dir = Path(cfg.paths.outputs_dir) / "bc" / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    logger = MetricsLogger(
        run_dir=run_dir,
        wandb_cfg=OmegaConf.to_container(cfg.wandb, resolve=True),
        config_dict=OmegaConf.to_container(cfg, resolve=True),
    )

    preload_dev = device if (bool(cfg.data.preload_to_gpu) and cfg.env.obs_mode == "state") else None
    print(f"[BC] Loading train dataset ({manifest['num_train']} demos) from {manifest['h5_path']} ...", flush=True)
    train_ds = ManiSkillChunkDataset(
        h5_path=manifest["h5_path"],
        traj_keys=manifest["train_traj_keys"],
        obs_mode=cfg.env.obs_mode,
        horizon=int(cfg.model.horizon),
        n_obs_steps=int(cfg.model.n_obs_steps),
        preload_device=preload_dev,
    )
    val_ds = ManiSkillChunkDataset(
        h5_path=manifest["h5_path"],
        traj_keys=manifest["val_traj_keys"],
        obs_mode=cfg.env.obs_mode,
        horizon=int(cfg.model.horizon),
        n_obs_steps=int(cfg.model.n_obs_steps),
        preload_device=preload_dev,
    )
    print(
        f"[BC] Train samples={len(train_ds)} ({manifest['num_train']} demos), "
        f"Val samples={len(val_ds)} ({manifest['num_val']} demos), "
        f"obs_meta={train_ds.obs_meta}, action_dim={train_ds.action_dim}",
        flush=True,
    )

    normalizer = train_ds.fit_normalizer(
        action_mode=str(cfg.data.action_norm_mode),
        obs_mode_norm=str(cfg.data.obs_norm_mode),
        obs_min_std=float(cfg.data.get("obs_norm_min_std", 0.02)),
        obs_clip=float(cfg.data.get("obs_norm_clip", 10.0)),
    )

    policy = ManiFlowPolicy(
        obs_mode=cfg.env.obs_mode,
        obs_meta=train_ds.obs_meta,
        action_dim=train_ds.action_dim,
        horizon=int(cfg.model.horizon),
        n_obs_steps=int(cfg.model.n_obs_steps),
        n_action_steps=int(cfg.model.n_action_steps),
        num_inference_steps=int(cfg.model.num_inference_steps),
        encoder_cfg=OmegaConf.to_container(cfg.model.obs_encoder, resolve=True),
        backbone_cfg=OmegaConf.to_container(cfg.model.backbone, resolve=True),
        flow_batch_ratio=float(cfg.model.flow_batch_ratio),
        consistency_batch_ratio=float(cfg.model.consistency_batch_ratio),
        denoise_timesteps=int(cfg.model.denoise_timesteps),
        sample_t_mode_flow=str(cfg.model.sample_t_mode_flow),
        sample_t_mode_consistency=str(cfg.model.sample_t_mode_consistency),
        sample_dt_mode_consistency=str(cfg.model.sample_dt_mode_consistency),
        sample_target_t_mode=str(cfg.model.sample_target_t_mode),
        denoised_clip_value=cfg.model.denoised_clip_value,
        final_action_clip_value=cfg.model.final_action_clip_value,
    )
    policy.set_normalizer(normalizer)
    policy.to(device)

    param_counts = policy.count_parameters()
    print(
        f"[BC] ManiFlow DiT-X params: total={param_counts['total']/1e6:.2f}M "
        f"(backbone={param_counts['backbone']/1e6:.2f}M, obs_encoder={param_counts['obs_encoder']/1e6:.3f}M)",
        flush=True,
    )

    ema_policy = copy.deepcopy(policy).to(device)
    ema = EMAModel(
        ema_policy,
        inv_gamma=float(cfg.bc.ema_inv_gamma),
        power=float(cfg.bc.ema_power),
        max_value=float(cfg.bc.ema_decay_max),
    )

    optimizer = policy.get_optimizer(
        lr=float(cfg.bc.lr),
        weight_decay=float(cfg.bc.weight_decay),
        betas=tuple(cfg.bc.betas),
    )

    eval_save_results = bool(cfg.env.get("eval_save_results", True))
    eval_save_videos = bool(cfg.env.get("eval_save_videos", False))
    eval_num_videos = int(cfg.env.get("eval_num_videos", 64)) if eval_save_videos else 0

    evaluator = ParallelEvaluator(
        task_id=cfg.env.task_id,
        num_envs=int(cfg.env.eval_num_envs),
        num_episodes=int(cfg.env.eval_num_episodes),
        obs_mode=cfg.env.obs_mode,
        control_mode=cfg.env.control_mode,
        reward_mode=cfg.env.reward_mode,
        sim_backend=cfg.env.sim_backend,
        max_episode_steps=int(cfg.env.max_episode_steps),
        reconfiguration_freq=int(cfg.env.eval_reconfiguration_freq),
        n_obs_steps=int(cfg.model.n_obs_steps),
        n_action_steps=int(cfg.model.n_action_steps),
        eval_seed_base=int(cfg.env.eval_seed_base),
        clip_actions=bool(cfg.env.clip_actions),
        record_video=eval_save_videos,
        video_width=int(cfg.env.get("eval_video_width", 256)),
        video_height=int(cfg.env.get("eval_video_height", 256)),
        video_fps=int(cfg.env.get("eval_video_fps", 20)),
    )

    total_steps = int(cfg.bc.num_steps)
    batch_size = int(cfg.bc.batch_size)
    best_sr = -1.0
    t_start = time.perf_counter()
    running_loss = 0.0
    running_flow = 0.0
    running_ct = 0.0
    running_cnt = 0

    try:
        policy.train()
        for step in range(1, total_steps + 1):
            lr = _cosine_lr(
                step - 1,
                total_steps=total_steps,
                warmup_steps=int(cfg.bc.warmup_steps),
                base_lr=float(cfg.bc.lr),
                min_lr=float(cfg.bc.min_lr),
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            batch = train_ds.sample_batch(batch_size=batch_size, device=device)
            loss, loss_dict = policy.compute_loss(batch, ema_policy=ema.averaged_model)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float(cfg.bc.grad_clip_norm))
            optimizer.step()
            ema.step(policy)

            running_loss += loss_dict["bc_loss"]
            running_flow += loss_dict["loss_flow"]
            running_ct += loss_dict["loss_ct"]
            running_cnt += 1

            log_record: Dict[str, float] = {}
            should_log = (step % int(cfg.bc.log_interval) == 0) or (step == total_steps)
            should_val = (step % int(cfg.bc.val_interval) == 0) or (step == total_steps)
            should_eval = (step % int(cfg.bc.eval_interval) == 0) or (step == total_steps)
            should_save = (step % int(cfg.bc.save_interval) == 0) or (step == total_steps)

            if should_log:
                log_record.update(
                    {
                        "train/bc_loss": running_loss / max(running_cnt, 1),
                        "train/loss_flow": running_flow / max(running_cnt, 1),
                        "train/loss_ct": running_ct / max(running_cnt, 1),
                        "train/lr": lr,
                        "train/grad_norm": float(grad_norm.item()),
                        "train/ema_decay": float(ema.decay),
                    }
                )
                running_loss = running_flow = running_ct = 0.0
                running_cnt = 0

            eval_pol = ema.averaged_model if bool(cfg.bc.use_ema_for_eval) else policy

            if should_val:
                val_metrics = _compute_val_loss(eval_pol, val_ds, batch_size=batch_size, device=device)
                log_record.update(val_metrics)

            eval_metrics: Dict[str, float] = {}
            if should_eval:
                eval_dir = (run_dir / "evals" / f"step_{step:06d}") if eval_save_results else None
                eval_metrics = evaluator.evaluate(
                    eval_pol,
                    save_dir=eval_dir,
                    num_videos=eval_num_videos,
                )
                log_record.update(eval_metrics)
                sr = eval_metrics["eval/success_rate"]
                if sr >= best_sr:
                    best_sr = sr
                    save_policy_checkpoint(
                        ckpt_dir / "best.ckpt",
                        policy=eval_pol,
                        cfg=cfg,
                        step=step,
                        manifest_path=str(manifest_path),
                        eval_metrics=eval_metrics,
                        raw_policy=policy,
                    )

            if should_save:
                save_policy_checkpoint(
                    ckpt_dir / f"step_{step:06d}.ckpt",
                    policy=eval_pol,
                    cfg=cfg,
                    step=step,
                    manifest_path=str(manifest_path),
                    eval_metrics=eval_metrics,
                    raw_policy=policy,
                )

            if log_record:
                logger.log(log_record, step=step)
                if should_eval or (step % (int(cfg.bc.log_interval) * 5) == 0):
                    elapsed = time.perf_counter() - t_start
                    parts = [
                        f"[BC {cfg.env.task_id}] step={step:5d}/{total_steps} ({elapsed:5.1f}s)",
                        f"loss={log_record.get('train/bc_loss', float('nan')):.4f}",
                    ]
                    if "val/bc_loss" in log_record:
                        parts.append(f"val={log_record['val/bc_loss']:.4f}")
                    if "eval/success_rate" in log_record:
                        parts.append(
                            f"eval_sr={log_record['eval/success_rate']*100:.1f}% "
                            f"(best={best_sr*100:.1f}%, ret={log_record['eval/return_mean']:.2f}, "
                            f"len={log_record['eval/episode_len_mean']:.1f}, "
                            f"eval_t={log_record['eval/time_sec']:.2f}s, "
                            f"fps={log_record['eval/env_fps']:.0f})"
                        )
                    print(" | ".join(parts), flush=True)

        save_policy_checkpoint(
            ckpt_dir / "last.ckpt",
            policy=ema.averaged_model if bool(cfg.bc.use_ema_for_eval) else policy,
            cfg=cfg,
            step=total_steps,
            manifest_path=str(manifest_path),
            eval_metrics=eval_metrics,
            raw_policy=policy,
        )
        print(
            f"\n[BC DONE] {run_dir} | best_eval_sr={best_sr*100:.1f}% | "
            f"total_time={time.perf_counter() - t_start:.1f}s | "
            f"peak_vram={torch.cuda.max_memory_allocated()/1024**2:.1f} MiB",
            flush=True,
        )
    finally:
        evaluator.close()
        logger.close()


if __name__ == "__main__":
    main()

"""On-policy chunk collection, orthogonal RAFE-FPO++ updates, checkpointing and validation."""

from contextlib import nullcontext
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np
from omegaconf import OmegaConf
import torch

from .actor import RAFEFPOActor, execution_mask
from .buffer import FPOBuffer, cpu_copy
from .checkpoint import (
    FORMAT,
    atomic_save,
    load_payload,
    load_policy,
    restore_rng,
    rng_state,
    verify_pure_actor_checkpoint,
)
from .loss import surrogate_loss
from .rafe_explorer import ExpertZarrIterator, RAFEExplorer
from .results import result_directory
from .runtime import POLICY_ROOT, ROBOTWIN_ROOT


def stack_observations(observations, device):
    return {
        key: torch.as_tensor(np.stack([obs[key] for obs in observations]), device=device, dtype=torch.float32)
        for key in observations[0]
    }


def source_fingerprint(task_name=None):
    paths = list((POLICY_ROOT / "rafe_fpopp").glob("*.py")) + [
        POLICY_ROOT / "train.py",
        POLICY_ROOT / "deploy_policy.py",
        POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml",
        ROBOTWIN_ROOT / "policy/ManiFlow/ManiFlow/maniflow/policy/maniflow_pointcloud_policy.py",
        ROBOTWIN_ROOT / "policy/ManiFlow/ManiFlow/maniflow/env/robotwin/robotwin_rl_env.py",
        ROBOTWIN_ROOT / "policy/ManiFlow/ManiFlow/maniflow/env/robotwin/scene_validator.py",
        ROBOTWIN_ROOT / "policy/ManiFlow/ManiFlow/maniflow/common/robotwin_env_pool.py",
        ROBOTWIN_ROOT / "envs/_base_task.py",
    ]
    if task_name:
        path = ROBOTWIN_ROOT / "envs" / f"{task_name}.py"
        if path.is_file():
            paths.append(path)
    if task_name == "beat_block_hammer":
        paths.append(
            ROBOTWIN_ROOT / "policy/RAFE/ManiFlow/maniflow/env/robotwin/beat_block_hammer_reward.py"
        )
    elif task_name == "lift_pot":
        directory = ROBOTWIN_ROOT / "policy/RAFE/ManiFlow/maniflow/env/robotwin"
        paths.extend([directory / "robotwin_rl_env.py", directory / "lift_pot_reward.py"])
    return {
        str(path.relative_to(ROBOTWIN_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
        if path.is_file()
    }


def load_training_scene_pool(cfg):
    count = cfg.rollout.get("training_scene_count")
    if count is None:
        return None
    from script.eval_seed_bank import SharedTrainingSeedBank

    bank = SharedTrainingSeedBank(cfg.rollout.training_scene_bank, cfg.task_name, cfg.task_config)
    pool = bank.load_pool()
    if pool is None or len(pool["seeds"]) < count:
        raise ValueError(f"Need {count} expert training scenes in {bank.path}#training_cohorts/{bank.key}")
    return {"seeds": pool["seeds"][:count], "scene_fingerprint": pool["scene_fingerprint"]}


class Workspace:
    def __init__(self, cfg, policy=None, critic=None, expert_data=None):
        """Policy/critic/expert_data injection permits fast isolated unit tests."""
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this process. Use GPU runtime or --device cpu for tests.")
        random.seed(int(cfg.seed))
        np.random.seed(int(cfg.seed))
        torch.manual_seed(int(cfg.seed))

        self.iteration, self.action_steps, self.decision_steps = 0, 0, 0
        self.best_score = -math.inf
        self.next_seeds = None
        self.training_seeds = set()
        self.training_scene_pool = load_training_scene_pool(cfg)
        self.policy_cfg = None
        self.initial_checkpoint = None
        self.noise_update_steps = 0
        self.rafe_warmup_complete = False
        self._last_noise_metrics = {}

        resume = load_payload(cfg.resume) if cfg.resume else None
        if resume is not None and resume.get("format") != FORMAT:
            raise ValueError("--resume requires a full RAFE-FPO++ training checkpoint")
        if policy is None:
            payload = resume if resume is not None else load_payload(cfg.checkpoint)
            policy, self.policy_cfg, selected_key = load_policy(
                payload, "model" if resume else cfg.state_key, cfg.device
            )
            self.initial_checkpoint = (
                resume["initial_checkpoint"]
                if resume is not None
                else {"path": str(Path(cfg.checkpoint).expanduser().resolve()), "state_key": selected_key}
            )
            if resume is None:
                stat = Path(cfg.checkpoint).expanduser().stat()
                self.initial_checkpoint.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            cfg.policy = self.policy_cfg

        policy = policy.to(self.device)
        cfg.n_obs_steps, cfg.horizon = int(policy.n_obs_steps), int(policy.horizon)
        cfg.n_action_steps = int(policy.n_action_steps)
        cfg.shape_meta = OmegaConf.create(policy.shape_meta) if hasattr(policy, "shape_meta") else cfg.policy.shape_meta

        self.actor = RAFEFPOActor(
            policy,
            seed=int(cfg.seed) + 7183,
            **OmegaConf.to_container(cfg.actor, resolve=True),
        )

        # Frozen pretrained DiT-X reference for unified 1-step velocity-field BC anchor.
        self.bc_anchor_coeff = float(cfg.fpo.get("bc_anchor_coeff", 0.02))
        self.actor_ref_model = copy.deepcopy(self.actor.policy.model).to(self.device).eval()
        self.actor_ref_model.requires_grad_(False)
        if resume is not None and "initial_checkpoint" in resume:
            # On resume, anchor must remain against the original pretrained BC checkpoint.
            bc_payload = load_payload(resume["initial_checkpoint"]["path"])
            bc_policy, _, _ = load_policy(
                bc_payload, resume["initial_checkpoint"]["state_key"], cfg.device
            )
            self.actor_ref_model = copy.deepcopy(bc_policy.model).to(self.device).eval()
            self.actor_ref_model.requires_grad_(False)
            del bc_policy

        if critic is None:
            from maniflow.model.rl.pointcloud_critic import PointcloudCritic

            pcfg = self.policy_cfg
            critic = PointcloudCritic(
                shape_meta=pcfg.shape_meta,
                n_obs_steps=policy.n_obs_steps,
                encoder_output_dim=pcfg.encoder_output_dim,
                use_pc_color=pcfg.use_pc_color,
                pointnet_type=pcfg.pointnet_type,
                downsample_points=pcfg.downsample_points,
                pointcloud_encoder_cfg=copy.deepcopy(pcfg.pointcloud_encoder_cfg),
            )
            critic.set_normalizer(policy.normalizer)
        self.critic = critic.to(self.device).eval()

        # Orthogonal Stage-Normalized RAFE explorer (strictly separate from actor & critic).
        rafe_cfg = cfg.rafe
        self.rafe_enabled = bool(rafe_cfg.get("enabled", True))
        if self.rafe_enabled:
            self.rafe_explorer = RAFEExplorer(
                cond_dim=int(policy.obs_feature_dim),
                action_horizon=int(policy.horizon),
                action_dim=int(policy.action_dim),
                inference_steps=int(self.actor.inference_steps),
                base_sigma_schedule=str(rafe_cfg.base_sigma_schedule),
                base_sigma_max=float(rafe_cfg.base_sigma_max),
                base_sigma_min=float(rafe_cfg.base_sigma_min),
                base_sigma_const=float(rafe_cfg.get("base_sigma_const", 0.02)),
                sigma_min=float(rafe_cfg.sigma_min),
                sigma_max=float(rafe_cfg.sigma_max),
                min_sampling_denoising_std=float(rafe_cfg.get("min_sampling_denoising_std", 0.003)),
                learn_explore_noise_from=int(rafe_cfg.get("learn_explore_noise_from", 0)),
                noise_backbone=str(rafe_cfg.noise_backbone),
                noise_output_mode=str(rafe_cfg.noise_output_mode),
                noise_time_dim=int(rafe_cfg.noise_time_dim),
                noise_time_scale=float(rafe_cfg.noise_time_scale),
                noise_model_dim=int(rafe_cfg.noise_model_dim),
                noise_action_embed_dim=int(rafe_cfg.noise_action_embed_dim),
                noise_hidden_dims=tuple(int(x) for x in rafe_cfg.get("noise_hidden_dims", [128, 128])),
                noise_activation=str(rafe_cfg.noise_activation),
                action_conditioned_noise=bool(rafe_cfg.get("action_conditioned_noise", True)),
                tcn_kernel_size=int(rafe_cfg.tcn_kernel_size),
                tcn_num_layers=int(rafe_cfg.tcn_num_layers),
                residual_scale=float(rafe_cfg.get("residual_scale", 1.0)),
                zero_init_output=bool(rafe_cfg.get("zero_init_output", True)),
                use_horizon_pos_emb=bool(rafe_cfg.get("use_horizon_pos_emb", True)),
                alpha=float(rafe_cfg.alpha),
                ema_decay=float(rafe_cfg.ema_decay),
                ratio_sq_max=float(rafe_cfg.ratio_sq_max),
                renorm_clamped_ratio=bool(rafe_cfg.renorm_clamped_ratio),
                seed=int(cfg.seed),
                device=str(self.device),
            )
            self.noise_optimizer = torch.optim.AdamW(
                self.rafe_explorer.trainable_parameters(),
                lr=float(rafe_cfg.noise_lr),
                betas=(0.9, 0.999),
                weight_decay=float(rafe_cfg.weight_decay),
            )
            if expert_data is not None:
                self.expert_data = expert_data
            else:
                aug_cfg = rafe_cfg.get("pointcloud_color_aug_cfg", None)
                self.expert_data = ExpertZarrIterator(
                    zarr_path=str(rafe_cfg.expert_dataset_path),
                    horizon=int(policy.horizon),
                    n_obs_steps=int(policy.n_obs_steps),
                    n_action_steps=int(policy.n_action_steps),
                    action_dim=int(policy.action_dim),
                    batch_size=int(rafe_cfg.batch_size),
                    seed=int(cfg.seed),
                    val_ratio=float(rafe_cfg.get("val_ratio", 0.01)),
                    use_pc_color=bool(getattr(policy, "use_pc_color", True)),
                    pointcloud_color_aug_cfg=OmegaConf.to_container(aug_cfg, resolve=True)
                    if aug_cfg is not None
                    else None,
                    task_name=str(cfg.task_name),
                )
        else:
            self.rafe_explorer = None
            self.noise_optimizer = None
            self.expert_data = None

        self.actor_optimizer = torch.optim.AdamW(
            self.actor.trainable_parameters(),
            lr=float(cfg.ppo.actor_lr),
            betas=(0.9, 0.95),
            weight_decay=0.0,
            eps=float(cfg.ppo.get("actor_eps", 1e-5)),
        )
        self.critic_optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=float(cfg.ppo.critic_lr),
            betas=(0.9, 0.95),
            weight_decay=1e-5,
        )

        # Hard parameter isolation assertions at startup.
        self._assert_parameter_isolation()

        self.amp = bool(cfg.ppo.use_amp and self.device.type == "cuda")
        self.amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[str(cfg.ppo.amp_dtype)]
        if self.amp and self.amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU lacks BF16 support; set ppo.use_amp=false or ppo.amp_dtype=float16")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp and self.amp_dtype == torch.float16)

        from maniflow.common.ppo_buffer_pointcloud import RunningRewardScaler

        self.reward_scaler = (
            RunningRewardScaler(int(cfg.rollout.n_envs), float(cfg.ppo.gamma))
            if cfg.ppo.reward_scale_running
            else None
        )
        cfg.env.update(
            {
                "task_name": cfg.task_name,
                "task_config": cfg.task_config,
                "n_obs_steps": cfg.n_obs_steps,
                "n_action_steps": cfg.n_action_steps,
                "ckpt_setting": cfg.task_config,
            }
        )
        cfg.rl = {"env": OmegaConf.to_container(cfg.env, resolve=True)}
        self.output_dir = Path(cfg.output_dir).expanduser().resolve()
        if resume is not None:
            self._restore(resume)

    def _assert_parameter_isolation(self):
        actor_ids = {id(p) for p in self.actor.trainable_parameters()}
        critic_ids = {id(p) for p in self.critic.parameters()}
        ref_ids = {id(p) for p in self.actor_ref_model.parameters()}
        assert len(actor_ids & critic_ids) == 0, "Actor and Critic share parameters!"
        assert len(actor_ids & ref_ids) == 0, "Actor and frozen actor_ref_model share parameters!"
        if self.rafe_explorer is not None:
            noise_ids = {id(p) for p in self.rafe_explorer.trainable_parameters()}
            assert len(noise_ids) > 0, "RAFE noise_head has no trainable parameters!"
            assert len(actor_ids & noise_ids) == 0, "Actor and RAFE noise_head share parameters!"
            assert len(critic_ids & noise_ids) == 0, "Critic and RAFE noise_head share parameters!"
            assert len(ref_ids & noise_ids) == 0, "actor_ref_model and RAFE noise_head share parameters!"

    def _autocast(self):
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype) if self.amp else nullcontext()

    def _make_envs(self):
        from maniflow.common.robotwin_env_pool import SerialEnvPool, SubprocessEnvPool

        count = int(self.cfg.rollout.n_envs)
        start = self.cfg.rollout.start_seed
        start = int(start) if start is not None else 100000 * (int(self.cfg.seed) + 1)
        pool = self.training_scene_pool
        if pool is not None:
            ordered = np.random.default_rng(int(self.cfg.seed)).permutation(pool["seeds"]).tolist()
        configs = []
        for index in range(count):
            config = OmegaConf.to_container(self.cfg.env, resolve=True)
            config.update(
                seed=int(self.cfg.seed) + index,
                start_seed=(
                    self.next_seeds[index]
                    if self.next_seeds
                    else start + index * int(self.cfg.rollout.env_seed_stride)
                ),
            )
            if pool is not None:
                config.update(
                    start_seed=self.next_seeds[index] if self.next_seeds is not None else 0,
                    training_scene_seeds=ordered[index::count],
                    training_scene_fingerprint=pool["scene_fingerprint"],
                    expert_seed_cache_mode="off",
                )
                config["scene_validation"] = OmegaConf.create(config["scene_validation"])
            configs.append(config)
        if self.cfg.rollout.backend == "serial":
            return SerialEnvPool(configs)
        shapes = None
        if self.cfg.rollout.shared_memory:
            shapes = {key: (self.cfg.n_obs_steps, *meta.shape) for key, meta in self.cfg.shape_meta.obs.items()}
        return SubprocessEnvPool(
            configs,
            observation_shapes=shapes,
            worker_threads=int(self.cfg.rollout.worker_threads),
            timeout_sec=float(self.cfg.rollout.worker_timeout_sec),
        )

    def _remember_resets(self, infos):
        for info in infos:
            seed = info.get("validation", {}).get("accepted_seed")
            if seed is not None:
                self.training_seeds.add(int(seed))

    def noise_nll_update(self, gradient_steps: int = None, tag: str = "Alternating"):
        """Update ONLY RAFE noise_head via Stage-Normalized expert interpolation NLL.

        Strictly freezes base_actor and critic, asserting zero gradient leakage.
        """
        if not self.rafe_enabled or self.rafe_explorer is None or self.expert_data is None:
            return {}
        steps = int(self.cfg.rafe.gradient_steps if gradient_steps is None else gradient_steps)
        if steps <= 0:
            return {}

        t0 = time.perf_counter()
        # Save and freeze actor & critic requires_grad flags.
        actor_flags = [(p, p.requires_grad) for p in self.actor.policy.parameters()]
        critic_flags = [(p, p.requires_grad) for p in self.critic.parameters()]
        for p, _ in actor_flags:
            p.requires_grad_(False)
            p.grad = None
        for p, _ in critic_flags:
            p.requires_grad_(False)
            p.grad = None
        self.rafe_explorer.train()
        for p in self.rafe_explorer.parameters():
            p.requires_grad_(True)

        accum = {}
        max_grad_norm = float(self.cfg.rafe.get("max_grad_norm", 1.0))
        try:
            for _ in range(steps):
                batch = self.expert_data.next_batch()
                self.noise_optimizer.zero_grad(set_to_none=True)
                loss, step_metrics = self.rafe_explorer.compute_expert_interpolation_noise_loss(
                    actor=self.actor,
                    batch=batch,
                    sample_all_steps=bool(self.cfg.rafe.get("sample_all_steps", True)),
                    update_ema=True,
                    autocast_ctx=self._autocast,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite RAFE NLL loss during noise_nll_update")
                loss.backward()
                # Strict isolation verification: zero grad on base_actor and critic.
                if any(p.grad is not None for p, _ in actor_flags):
                    raise AssertionError("RAFE NLL update leaked gradient into base_actor!")
                if any(p.grad is not None for p, _ in critic_flags):
                    raise AssertionError("RAFE NLL update leaked gradient into critic!")
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.rafe_explorer.trainable_parameters(), max_grad_norm, error_if_nonfinite=True
                )
                self.noise_optimizer.step()
                self.noise_update_steps += 1
                for k, v in step_metrics.items():
                    accum[k] = accum.get(k, 0.0) + float(v)
                accum["noise_grad_norm"] = accum.get("noise_grad_norm", 0.0) + float(grad_norm)
        finally:
            self.rafe_explorer.eval()
            for p, flag in actor_flags:
                p.requires_grad_(flag)
            for p, flag in critic_flags:
                p.requires_grad_(flag)

        out = {k: v / float(steps) for k, v in accum.items()}
        out["noise_update_time"] = float(time.perf_counter() - t0)
        out["noise_update_steps_total"] = int(self.noise_update_steps)
        self._last_noise_metrics = dict(out)

        s0 = out.get("noise_sigma_mean_by_step/0", float("nan"))
        s4 = out.get("noise_sigma_mean_by_step/4", float("nan"))
        s9 = out.get("noise_sigma_mean_by_step/9", float("nan"))
        b0 = out.get("noise_budget_ratio_by_step/0", float("nan"))
        b4 = out.get("noise_budget_ratio_by_step/4", float("nan"))
        b9 = out.get("noise_budget_ratio_by_step/9", float("nan"))
        spr = out.get("noise_rel_spread_p90_p10_mean", float("nan"))
        slo = out.get("noise_sigma_at_lower_bound_ratio", 0.0) * 100.0
        shi = out.get("noise_sigma_at_upper_bound_ratio", 0.0) * 100.0
        print(
            f"[RAFE-v3 {tag}] itr={self.iteration} steps={steps} (tot={self.noise_update_steps}, {out['noise_update_time']:.1f}s) | "
            f"sigma(s0/s4/s9)={s0:.4f}/{s4:.4f}/{s9:.4f} | "
            f"budget(s0/s4/s9)={b0:.2f}/{b4:.2f}/{b9:.2f} | "
            f"spread={spr:.2f}x | sat(lo/hi)={slo:.2f}%/{shi:.2f}%",
            flush=True,
        )
        return out

    def collect(self, envs):
        buffer = FPOBuffer()
        observations = envs.reset()
        self._remember_resets(envs.last_reset_infos)
        self.actor.eval()
        self.critic.eval()
        if self.rafe_explorer is not None:
            self.rafe_explorer.eval()
        rollout_zero_latent = bool(self.cfg.fpo.get("rollout_zero_latent", False))
        raw_reward, successes, episodes, clips = 0.0, 0, 0, []
        for _ in range(int(self.cfg.rollout.n_steps)):
            obs = stack_observations(observations, self.device)
            stored_obs = cpu_copy(obs)
            with torch.no_grad():
                features, plan = self.actor.encode(obs)
                actions, targets, clipping = self.actor.sample(
                    features,
                    plan,
                    zero_latent=rollout_zero_latent,
                    rafe_explorer=self.rafe_explorer if self.rafe_enabled else None,
                )
                time_sample, noise = self.actor.draw_cfm(targets, int(self.cfg.fpo.mc_samples))
                old_losses = []
                for start in range(0, noise.shape[1], int(self.cfg.fpo.mc_batch_size)):
                    end = start + int(self.cfg.fpo.mc_batch_size)
                    with self._autocast():
                        old_losses.append(
                            self.actor.cfm_losses(
                                features, plan, targets, time_sample[:, start:end], noise[:, start:end]
                            )
                        )
                old_loss = torch.cat(old_losses, dim=1)
                values = self.critic(obs)
            if not torch.isfinite(actions).all() or not torch.isfinite(old_loss).all():
                raise FloatingPointError("Nonfinite sampled action or old CFM loss")
            results = envs.step(actions.detach().cpu().numpy())
            infos = [result[4] for result in results]
            executed = [int(info["executed_action_steps"]) for info in infos]
            if any(n == 0 and not (result[2] or result[3]) for n, result in zip(executed, results)):
                raise RuntimeError("Environment executed zero actions without terminating")
            buffer.add(
                obs=stored_obs,
                features=features,
                plan=plan,
                actions=targets,
                time=time_sample,
                noise=noise,
                old_loss=old_loss,
                mask=execution_mask(self.actor, executed),
                value=values,
                reward=torch.tensor([r[1] for r in results], dtype=torch.float32),
                terminated=torch.tensor([r[2] for r in results]),
                truncated=torch.tensor([r[3] for r in results]),
            )
            self.action_steps += sum(executed)
            self.decision_steps += len(results)
            self._remember_resets(infos)
            raw_reward += sum(float(r[1]) for r in results)
            episodes += sum(bool(r[2] or r[3]) for r in results)
            successes += sum(bool(r[4].get("success", False)) and bool(r[2] or r[3]) for r in results)
            clips.append(clipping)
            observations = [r[0] for r in results]
            if len(buffer.records) == 1 or len(buffer.records) % 8 == 0:
                print(
                    f"[RAFE-FPO++] rollout {len(buffer.records)}/{self.cfg.rollout.n_steps}, "
                    f"actual actions={self.action_steps}, completed episodes={episodes}",
                    flush=True,
                )
            if self.action_steps >= int(self.cfg.total_action_steps):
                break
        with torch.no_grad():
            last_values = self.critic(stack_observations(observations, self.device))
        self.next_seeds = envs.get_next_seeds()
        data = buffer.finish(
            last_values,
            gamma=float(self.cfg.ppo.gamma),
            gae_lambda=float(self.cfg.ppo.gae_lambda),
            reward_scaler=self.reward_scaler,
            reward_scale=float(self.cfg.ppo.reward_scale_const),
        )
        mean_clip = float(np.mean(clips))
        return data, {
            "rollout/reward_sum": raw_reward,
            "rollout/episodes": episodes,
            "rollout/success_rate": successes / max(episodes, 1),
            "rollout/action_clip_fraction": mean_clip,
            "rollout/action_clip_frac": mean_clip,
        }

    def update(self, data):
        count = len(data["advantage"])
        batch = int(self.cfg.ppo.batch_size)
        accumulation = int(self.cfg.ppo.grad_accum_steps)
        samples = int(self.cfg.fpo.mc_samples)
        actor_enabled = self.iteration >= int(self.cfg.ppo.critic_warmup_iterations)
        metrics, metric_weight, optimizer_steps, overflow_steps = {}, 0.0, 0, 0
        self.actor.eval()
        self.critic.eval()

        # Freeze RAFE noise_head completely during FPO++ Actor/Critic update.
        noise_flags = []
        if self.rafe_explorer is not None:
            self.rafe_explorer.eval()
            noise_flags = [(p, p.requires_grad) for p in self.rafe_explorer.parameters()]
            for p, _ in noise_flags:
                p.requires_grad_(False)
                p.grad = None

        try:
            for _ in range(int(self.cfg.ppo.update_epochs)):
                order = torch.randperm(count)
                batches = list(order.split(batch))
                for group_start in range(0, len(batches), accumulation):
                    group = batches[group_start : group_start + accumulation]
                    group_count = sum(len(indices) for indices in group)
                    self.actor_optimizer.zero_grad(set_to_none=True)
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    for indices in group:
                        mb = {
                            key: (
                                {field: value[indices].to(self.device) for field, value in item.items()}
                                if isinstance(item, dict)
                                else item[indices].to(self.device)
                            )
                            for key, item in data.items()
                        }
                        batch_weight = len(indices) / group_count
                        with self._autocast():
                            prediction = self.critic(mb["obs"])
                            critic_loss = 0.5 * (prediction.float() - mb["returns"]).square().mean()
                        self.scaler.scale(critic_loss * float(self.cfg.ppo.vf_coef) * batch_weight).backward()
                        if not torch.isfinite(critic_loss):
                            raise FloatingPointError("Nonfinite critic loss")
                        metrics["critic_loss"] = metrics.get("critic_loss", 0.0) + float(critic_loss.detach()) * len(
                            indices
                        )
                        metric_weight += len(indices)

                        if actor_enabled:
                            for start in range(0, samples, int(self.cfg.fpo.mc_batch_size)):
                                end = min(start + int(self.cfg.fpo.mc_batch_size), samples)
                                with self._autocast():
                                    current = self.actor.cfm_losses(
                                        mb["features"],
                                        mb.get("plan"),
                                        mb["actions"],
                                        mb["time"][:, start:end],
                                        mb["noise"][:, start:end],
                                    )
                                    loss, stats = surrogate_loss(
                                        mb["old_loss"][:, start:end],
                                        current,
                                        mb["mask"],
                                        mb["advantage"],
                                        clip_coef=float(self.cfg.fpo.clip_coef),
                                        old_loss_cap=self.cfg.fpo.old_loss_cap,
                                        logratio_cap=self.cfg.fpo.logratio_cap,
                                        average_chunk=bool(self.cfg.fpo.average_chunk),
                                    )
                                if not torch.isfinite(loss):
                                    raise FloatingPointError("Nonfinite FPO++ surrogate")
                                weight = (end - start) / samples
                                self.scaler.scale(loss * weight * batch_weight).backward()
                                for key, value in stats.items():
                                    metrics[key] = metrics.get(key, 0.0) + float(value) * weight * len(indices)

                            # Unified 1-step velocity-field BC anchor against frozen actor_ref_model.
                            if self.bc_anchor_coeff > 0.0:
                                with self._autocast():
                                    anc_loss = self.actor.bc_anchor_loss(
                                        mb["features"], mb.get("plan"), mb["actions"], self.actor_ref_model
                                    )
                                if not torch.isfinite(anc_loss):
                                    raise FloatingPointError("Nonfinite BC anchor loss")
                                self.scaler.scale(
                                    anc_loss * float(self.bc_anchor_coeff) * batch_weight
                                ).backward()
                            else:
                                with torch.no_grad(), self._autocast():
                                    anc_loss = self.actor.bc_anchor_loss(
                                        mb["features"], mb.get("plan"), mb["actions"], self.actor_ref_model
                                    )
                            metrics["bc_anchor"] = metrics.get("bc_anchor", 0.0) + float(anc_loss.detach()) * len(
                                indices
                            )

                    if self.rafe_explorer is not None:
                        if any(p.grad is not None for p in self.rafe_explorer.parameters()):
                            raise AssertionError("FPO++ Actor/Critic update leaked gradient into RAFE noise_head!")

                    self.scaler.unscale_(self.critic_optimizer)
                    strict_finite = not self.scaler.is_enabled()
                    critic_norm = torch.nn.utils.clip_grad_norm_(
                        self.critic.parameters(),
                        float(self.cfg.ppo.max_grad_norm),
                        error_if_nonfinite=strict_finite,
                    )
                    actor_norm = torch.tensor(0.0)
                    if actor_enabled:
                        self.scaler.unscale_(self.actor_optimizer)
                        actor_norm = torch.nn.utils.clip_grad_norm_(
                            list(self.actor.trainable_parameters()),
                            float(self.cfg.ppo.max_grad_norm),
                            error_if_nonfinite=strict_finite,
                        )
                        self.scaler.step(self.actor_optimizer)
                    self.scaler.step(self.critic_optimizer)
                    self.scaler.update()
                    overflow = not (torch.isfinite(actor_norm) and torch.isfinite(critic_norm))
                    overflow_steps += int(overflow)
                    optimizer_steps += int(not overflow)
        finally:
            for p, flag in noise_flags:
                p.requires_grad_(flag)

        out = {f"loss/{key}": value / max(metric_weight, 1.0) for key, value in metrics.items()}
        out.setdefault("loss/bc_anchor", 0.0)
        out.setdefault("loss/clipfrac", 0.0)
        out.setdefault("loss/clip_fraction", 0.0)
        out.setdefault("loss/approx_kl", 0.0)
        out.update(
            {
                "update/actor_enabled": actor_enabled,
                "update/optimizer_steps": optimizer_steps,
                "update/overflow_groups": overflow_steps,
                "update/grad_scale": self.scaler.get_scale(),
            }
        )
        return out

    def save(self, name="latest", full=True):
        trainer = None
        if full:
            trainer = {
                "critic": cpu_copy(self.critic.state_dict()),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "amp": self.scaler.state_dict(),
                "rng": rng_state(self.actor, self.rafe_explorer),
                "next_seeds": self.next_seeds,
                "training_seeds": sorted(self.training_seeds),
                "reward_scaler": copy.deepcopy(self.reward_scaler.__dict__) if self.reward_scaler else None,
                "best_score": self.best_score,
                "noise_update_steps": int(self.noise_update_steps),
                "rafe_warmup_complete": bool(self.rafe_warmup_complete),
                "last_noise_metrics": dict(self._last_noise_metrics),
            }
            if self.rafe_explorer is not None:
                trainer["rafe_explorer"] = self.rafe_explorer.export_state()
                trainer["noise_optimizer"] = self.noise_optimizer.state_dict()
            if self.expert_data is not None:
                trainer["expert_data"] = self.expert_data.state_dict()
            if self.training_scene_pool is not None:
                trainer["training_scene_pool"] = self.training_scene_pool

        payload = {
            "format": FORMAT,
            "cfg": OmegaConf.to_container(self.cfg, resolve=True),
            "policy_cfg": OmegaConf.to_container(self.policy_cfg, resolve=True)
            if self.policy_cfg is not None
            else None,
            "state_dicts": {"model": cpu_copy(self.actor.policy.state_dict())},
            "trainer": trainer,
            "iteration": self.iteration,
            "action_steps": self.action_steps,
            "decision_steps": self.decision_steps,
            "initial_checkpoint": self.initial_checkpoint,
            "training_seeds": sorted(self.training_seeds),
            "sources": source_fingerprint(self.cfg.task_name),
        }
        if not full:
            verify_pure_actor_checkpoint(payload)
        path = self.output_dir / "checkpoints" / f"{name}.ckpt"
        atomic_save(payload, path)
        return path

    def _restore(self, payload):
        state = payload.get("trainer")
        if state is None:
            raise ValueError("Actor export cannot resume training; use latest.ckpt")
        for key in ("actor", "fpo", "ppo", "rafe", "rollout", "env", "validation", "task_name", "task_config", "seed"):
            current = OmegaConf.to_container(self.cfg, resolve=True)[key]
            if current != payload["cfg"][key]:
                raise ValueError(f"Cannot change {key} on resume; start a new fine-tuning run instead")
        if state.get("training_scene_pool") != self.training_scene_pool:
            raise ValueError("Training scene pool changed on resume")
        self.critic.load_state_dict(state["critic"], strict=True)
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.scaler.load_state_dict(state["amp"])
        if self.rafe_explorer is not None and "rafe_explorer" in state:
            self.rafe_explorer.load_state(state["rafe_explorer"])
            self.noise_optimizer.load_state_dict(state["noise_optimizer"])
        if self.expert_data is not None and "expert_data" in state:
            self.expert_data.load_state_dict(state["expert_data"])
        if (state["reward_scaler"] is None) != (self.reward_scaler is None):
            raise ValueError("Cannot change running reward scaling on resume")
        if self.reward_scaler:
            self.reward_scaler.__dict__.update(state["reward_scaler"])
        self.iteration = int(payload["iteration"])
        self.action_steps = int(payload["action_steps"])
        self.decision_steps = int(payload["decision_steps"])
        self.next_seeds = state["next_seeds"]
        self.training_seeds = set(state["training_seeds"])
        self.best_score = state["best_score"]
        self.noise_update_steps = int(state.get("noise_update_steps", 0))
        self.rafe_warmup_complete = bool(state.get("rafe_warmup_complete", False))
        self._last_noise_metrics = dict(state.get("last_noise_metrics", {}))
        restore_rng(state["rng"], self.actor, self.rafe_explorer)

    def validate(self):
        """Run the common RoboTwin 2.0 evaluator in a subprocess on pure-Actor weights."""
        validation = self.cfg.validation
        if not validation.seed_file:
            raise ValueError("Periodic best selection requires validation.seed_file (a separate validation bank)")
        actor_path = self.save("validation_candidate", full=False)
        evaluation_root = self.output_dir
        destination = result_directory(evaluation_root, self.iteration, str(validation.scene_selection))
        if (evaluation_root / f"validation_{self.iteration}.log").exists() or (
            destination.is_dir() and any(item.is_file() for item in destination.iterdir())
        ):
            evaluation_root = self.output_dir / "evaluation_retries" / f"epoch_{self.iteration}_{uuid.uuid4().hex[:12]}"

        modules = [self.actor, self.critic, self.actor_ref_model]
        if self.rafe_explorer is not None:
            modules.append(self.rafe_explorer)
        optimizers = [self.actor_optimizer, self.critic_optimizer]
        if self.noise_optimizer is not None:
            optimizers.append(self.noise_optimizer)

        def move_optimizers(device):
            for optimizer in optimizers:
                for st in optimizer.state.values():
                    for key, value in st.items():
                        if torch.is_tensor(value) and key != "step":
                            st[key] = value.to(device)

        for module in modules:
            module.to("cpu")
        move_optimizers("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            command = [
                "bash",
                str(POLICY_ROOT / "eval.sh"),
                str(actor_path),
                self.cfg.task_name,
                self.cfg.task_config,
                str(validation.seed),
                "visible",
                "--eval_scene_seed_file",
                str(Path(validation.seed_file).expanduser().resolve()),
                "--eval_num_episodes",
                str(validation.episodes),
                "--eval_max_seed_tries",
                str(validation.max_seed_tries),
                "--eval_scene_selection",
                str(validation.scene_selection),
                "--device",
                str(self.device),
                "--eval_output_dir",
                str(evaluation_root),
            ]
            environment = dict(os.environ, PYTHON_BIN=sys.executable)
            evaluation_root.mkdir(parents=True, exist_ok=True)
            with (evaluation_root / f"validation_{self.iteration}.log").open("x") as handle:
                subprocess.run(command, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=True)
            report_path = (
                result_directory(evaluation_root, self.iteration, str(validation.scene_selection))
                / "_scene_selection.json"
            )
            report = json.loads(report_path.read_text())
            if report["status"] != "complete" or report["completed_episodes"] != int(validation.episodes):
                raise RuntimeError("Validation did not complete all requested scenes")
            overlap = self.training_seeds.intersection(int(r["seed"]) for r in report["episodes"])
            if overlap:
                raise ValueError(f"Validation overlaps training seeds: {sorted(overlap)[:10]}")
            score = report["successes"] / report["completed_episodes"]
            if score > self.best_score:
                self.best_score = score
                shutil.copyfile(actor_path, self.output_dir / "checkpoints/best.ckpt")
            return score
        finally:
            for module in modules:
                module.to(self.device)
            move_optimizers(self.device)
            actor_path.unlink(missing_ok=True)

    def run(self, env_factory=None):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / ".hydra").mkdir(exist_ok=True)
        OmegaConf.save(self.cfg, self.output_dir / ".hydra/config.yaml")

        # Cold-start RAFE warmup before itr=0 rollout.
        if self.rafe_enabled and not self.rafe_warmup_complete:
            warmup_steps = int(self.cfg.rafe.get("initial_warmup_steps", 64))
            if warmup_steps > 0:
                warmup_metrics = self.noise_nll_update(gradient_steps=warmup_steps, tag="Warmup")
                (self.output_dir / "rafe_warmup.json").write_text(
                    json.dumps(warmup_metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            self.rafe_warmup_complete = True

        envs = None
        last_saved_iteration = None
        try:
            while (
                self.iteration < int(self.cfg.max_iterations)
                and self.action_steps < int(self.cfg.total_action_steps)
            ):
                started = time.perf_counter()
                if envs is None:
                    envs = env_factory() if env_factory else self._make_envs()
                data, metrics = self.collect(envs)
                update_metrics = self.update(data)
                metrics.update(update_metrics)

                # Alternating RAFE NLL refresh after critic warmup ends.
                actor_enabled = bool(update_metrics["update/actor_enabled"])
                if self.rafe_enabled and actor_enabled:
                    since_active = self.iteration - int(self.cfg.ppo.critic_warmup_iterations)
                    if since_active % int(self.cfg.rafe.get("update_interval", 1)) == 0:
                        self.noise_nll_update(
                            gradient_steps=int(self.cfg.rafe.gradient_steps),
                            tag="Alternating",
                        )

                # Always attach latest RAFE telemetry to metrics.jsonl.
                if self._last_noise_metrics:
                    metrics.update(self._last_noise_metrics)

                self.iteration += 1
                interval = int(self.cfg.validation.interval)
                finished = self.iteration >= int(self.cfg.max_iterations) or self.action_steps >= int(
                    self.cfg.total_action_steps
                )
                should_evaluate = bool(
                    interval and (self.iteration % interval == 0 or (finished and self.cfg.validation.run_final))
                )
                if self.iteration % int(self.cfg.checkpoint_every) == 0 or finished or should_evaluate:
                    self.save()
                    last_saved_iteration = self.iteration
                if should_evaluate:
                    envs.close()
                    envs = None
                    metrics["validation/success_rate"] = self.validate()
                    self.save()
                    last_saved_iteration = self.iteration
                metrics.update(
                    iteration=self.iteration,
                    executed_action_steps=self.action_steps,
                    decision_steps=self.decision_steps,
                    iteration_seconds=time.perf_counter() - started,
                )
                line = json.dumps(metrics, allow_nan=False)
                print(line, flush=True)
                with (self.output_dir / "metrics.jsonl").open("a") as handle:
                    handle.write(line + "\n")
                (self.output_dir / "training_scene_seeds.json").write_text(json.dumps(sorted(self.training_seeds)))
            if last_saved_iteration != self.iteration:
                self.save()
        finally:
            if envs is not None:
                envs.close()

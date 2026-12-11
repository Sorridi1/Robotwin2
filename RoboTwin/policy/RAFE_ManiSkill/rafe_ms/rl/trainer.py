"""Unified GPU-parallel Online RL Trainer for Fixed, ReinFlow, FPO++, Fixed-FPO++, RAFE-PPO, and RAFE-FPO++.

Fairness & Isolation Guarantees:
- Zero task-specific hacks (no low-success downweighting, no task-conditional branching).
- Identical pretrained ManiFlowPolicy checkpoint, ManiSkillChunkEnv, reward, interaction
  budget, GAE truncation bootstrapping, periodic full geometry reconfiguration reset,
  optional BC anchor, and unbiased 128-episode pure-Actor ParallelEvaluator across all methods.
- Strict RAFE gradient isolation: Actor/Critic never receive gradients during Expert NLL;
  RAFE noise head never receives gradients during PPO or FPO++ actor updates.
"""

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import ManiSkillChunkDataset
from ..data.demo_pipeline import load_split_manifest
from ..envs.evaluator import ParallelEvaluator
from ..envs.maniskill_env import ManiSkillChunkEnv
from ..utils.checkpoint import load_policy_checkpoint, save_policy_checkpoint
from ..utils.config import resolve_paths, save_config
from ..utils.logger import MetricsLogger
from ..utils.seed import ensure_ms_asset_dir, seed_everything
from .buffer import RolloutBuffer, RunningRewardScaler
from .critic import ValueCritic
from .fpopp import FPOppActor, execution_mask, fpopp_surrogate_loss
from .ppo_actor import PPOFlowActor


class OnlineRLTrainer:
    """Unified GPU online RL engine supporting fixed, reinflow, fpopp, fixed_fpopp, rafe, and rafe_fpopp."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        ensure_ms_asset_dir(cfg.paths.data_root)
        resolve_paths(cfg)
        seed_everything(int(cfg.seed))

        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.method = str(cfg.rl.method).lower()
        valid_methods = ("fixed", "reinflow", "fpopp", "fixed_fpopp", "rafe", "rafe_fpopp")
        if self.method not in valid_methods:
            raise ValueError(f"Unsupported rl.method={self.method!r}; expected one of {valid_methods}")

        # Orthogonal axes: policy update rule (FPO++ vs Flow-PPO) x exploration head (RAFE / ReinFlow / Fixed / ODE)
        self.is_fpopp_update = self.method in ("fpopp", "fixed_fpopp", "rafe_fpopp")
        self.is_rafe_explore = self.method in ("rafe", "rafe_fpopp")
        self.use_flow_noise_rollout = self.method in ("fixed", "reinflow", "rafe", "fixed_fpopp", "rafe_fpopp")

        # 1. Load pretrained ManiFlowPolicy BC checkpoint
        ckpt_path = str(cfg.rl.pretrained_checkpoint)
        if not ckpt_path or not Path(ckpt_path).exists():
            raise FileNotFoundError(f"Pretrained BC checkpoint not found: {ckpt_path!r}")
        base_policy, ckpt_cfg, ckpt_payload = load_policy_checkpoint(ckpt_path, device=str(self.device))
        self.base_policy = base_policy
        self.ckpt_cfg = ckpt_cfg
        self.manifest_path = str(cfg.data.manifest_path or ckpt_payload["manifest_path"])

        # Output run directory
        run_name = cfg.rl.run_name or (
            f"rl_{cfg.env.task_id}_{self.method}"
            f"{('_' + str(cfg.rl.rafe.loss_mode)) if self.is_rafe_explore else ''}"
            f"_seed{int(cfg.seed)}"
        )
        self.run_dir = Path(cfg.paths.outputs_dir) / "rl" / run_name
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, self.run_dir / "config.yaml")

        self.logger = MetricsLogger(
            run_dir=self.run_dir,
            wandb_cfg=OmegaConf.to_container(cfg.wandb, resolve=True),
            config_dict=OmegaConf.to_container(cfg, resolve=True),
        )

        # 2. Build RL Actor wrappers (zero duplication: hybrid *_fpopp methods share the same base_policy & actor_ref)
        clip_denoised = float(cfg.rl.denoised_clip_value)
        clip_final = float(cfg.rl.final_action_clip_value)
        freeze_obs = bool(cfg.rl.freeze_obs_encoder)
        inf_steps = int(cfg.rl.inference_steps or base_policy.num_inference_steps)

        # Ensure exported RL checkpoints carry the exact same clipping & deterministic dropout settings
        self.ckpt_cfg.model.denoised_clip_value = clip_denoised
        self.ckpt_cfg.model.final_action_clip_value = clip_final
        self.ckpt_cfg.model.num_inference_steps = inf_steps
        self.ckpt_cfg.model.backbone.p_drop_attn = 0.0

        self.fpopp_actor: Optional[FPOppActor] = None
        self.ppo_actor: Optional[PPOFlowActor] = None

        if self.is_fpopp_update:
            self.fpopp_actor = FPOppActor(
                base_actor=base_policy,
                inference_steps=inf_steps,
                freeze_obs_encoder=freeze_obs,
                denoised_clip_value=clip_denoised,
                final_action_clip_value=clip_final,
                huber_delta=float(cfg.rl.fpopp.huber_delta),
            ).to(self.device)

        if self.use_flow_noise_rollout:
            ppo_mode = "rafe" if self.is_rafe_explore else ("reinflow" if self.method == "reinflow" else "fixed")
            self.ppo_actor = PPOFlowActor(
                base_actor=base_policy,
                method_mode=ppo_mode,
                inference_steps=inf_steps,
                freeze_obs_encoder=freeze_obs,
                denoised_clip_value=clip_denoised,
                final_action_clip_value=clip_final,
                randn_clip_value=cfg.rl.randn_clip_value,
                normalize_denoising_horizon=bool(cfg.rl.ppo.normalize_denoising_horizon),
                normalize_act_space_dimension=bool(cfg.rl.ppo.normalize_act_space_dimension),
                account_for_initial_stochasticity=bool(cfg.rl.ppo.account_for_initial_stochasticity),
                mask_unexecuted_tail=bool(cfg.rl.ppo.get("mask_unexecuted_tail", True)),
                base_sigma_schedule=str(cfg.rl.noise.base_sigma_schedule),
                base_sigma_max=float(cfg.rl.noise.base_sigma_max),
                base_sigma_min=float(cfg.rl.noise.base_sigma_min),
                base_sigma_const=float(cfg.rl.noise.base_sigma_const),
                sigma_min=float(cfg.rl.noise.sigma_min),
                sigma_max=float(cfg.rl.noise.sigma_max),
                min_sampling_denoising_std=float(cfg.rl.noise.min_sampling_denoising_std),
                learn_explore_noise_from=int(cfg.rl.noise.learn_explore_noise_from),
                clean_final_step=bool(cfg.rl.noise.get("clean_final_step", False)),
                noise_backbone=str(cfg.rl.noise.backbone),
                noise_output_mode=str(cfg.rl.noise.output_mode),
                noise_time_dim=int(cfg.rl.noise.time_dim),
                noise_time_scale=float(cfg.rl.noise.time_scale),  # Fixed 1000.0
                noise_model_dim=int(cfg.rl.noise.model_dim),
                noise_action_embed_dim=int(cfg.rl.noise.action_embed_dim),
                noise_hidden_dims=tuple(cfg.rl.noise.hidden_dims),
                noise_activation=str(cfg.rl.noise.activation),
                tcn_kernel_size=int(cfg.rl.noise.tcn_kernel_size),
                tcn_num_layers=int(cfg.rl.noise.tcn_num_layers),
                residual_scale=float(cfg.rl.noise.residual_scale),
                zero_init_output=bool(cfg.rl.noise.zero_init_output),
                use_horizon_pos_emb=bool(cfg.rl.noise.use_horizon_pos_emb),
                action_conditioned_noise=bool(cfg.rl.noise.action_conditioned_noise),
                rafe_loss_mode=str(cfg.rl.rafe.loss_mode),
                rafe_alpha=float(cfg.rl.rafe.alpha),
                rafe_ema_decay=float(cfg.rl.rafe.ema_decay),
                rafe_ratio_sq_max=float(cfg.rl.rafe.ratio_sq_max),
                rafe_renorm_clamped_ratio=bool(cfg.rl.rafe.renorm_clamped_ratio),
                rafe_sigma_floor=float(cfg.rl.rafe.sigma_floor),
            ).to(self.device)

        if self.fpopp_actor is not None and self.ppo_actor is not None:
            # Share the frozen reference policy to avoid retaining a redundant deepcopy in GPU VRAM
            self.ppo_actor.actor_ref = self.fpopp_actor.actor_ref

        # 3. Shared ValueCritic
        self.critic = ValueCritic(
            cond_dim=base_policy.cond_emb_dim,
            hidden_dims=tuple(cfg.rl.critic.hidden_dims),
            activation=str(cfg.rl.critic.activation),
            use_layernorm=bool(cfg.rl.critic.use_layernorm),
        ).to(self.device)

        # 4. Optimizers (strict parameter separation!)
        actor_params = (
            self.fpopp_actor.actor_trainable_parameters()
            if self.is_fpopp_update
            else self.ppo_actor.actor_trainable_parameters(include_noise_head=(self.method == "reinflow"))
        )
        self.actor_optimizer = torch.optim.AdamW(
            actor_params,
            lr=float(cfg.rl.actor_lr),
            weight_decay=float(cfg.rl.actor_weight_decay),
            eps=float(cfg.rl.actor_eps),
        )
        self.critic_optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=float(cfg.rl.critic_lr),
            weight_decay=float(cfg.rl.critic_weight_decay),
            eps=1e-5,
        )
        if self.is_rafe_explore:
            assert self.ppo_actor is not None
            noise_params = self.ppo_actor.noise_head_parameters()
            # Assert strict disjointness between Actor optimizer params and RAFE noise head params
            actor_ids = {id(p) for p in actor_params}
            noise_ids = {id(p) for p in noise_params}
            assert len(actor_ids & noise_ids) == 0, "RAFE noise head params leaked into Actor optimizer!"
            self.noise_optimizer: Optional[torch.optim.Optimizer] = torch.optim.AdamW(
                noise_params,
                lr=float(cfg.rl.rafe.noise_lr),
                weight_decay=float(cfg.rl.rafe.weight_decay),
            )
            if float(cfg.rl.ppo.ent_coef) != 0.0:
                raise ValueError("RAFE requires rl.ppo.ent_coef=0.0")
        else:
            self.noise_optimizer = None

        # 5. Load expert demo dataset D_E (same manifest as BC pretraining!) when needed
        need_expert = self.is_rafe_explore or (float(cfg.rl.actor_fm_coeff) > 0.0)
        self.expert_ds: Optional[ManiSkillChunkDataset] = None
        if need_expert:
            manifest = load_split_manifest(self.manifest_path)
            preload_dev = self.device if (bool(cfg.data.preload_to_gpu) and cfg.env.obs_mode == "state") else None
            self.expert_ds = ManiSkillChunkDataset(
                h5_path=manifest["h5_path"],
                traj_keys=manifest["train_traj_keys"],
                obs_mode=cfg.env.obs_mode,
                horizon=base_policy.horizon,
                n_obs_steps=base_policy.n_obs_steps,
                preload_device=preload_dev,
            )

        # 6. Training GPU VectorEnv + Independent 128-ep Evaluator
        # Audit Fix 3: train_reconfiguration_freq defaults to 1 (or explicit reconfigure=True on full reset),
        # while chunk-boundary partial resets pass reconfigure=False cleanly.
        self.num_envs = int(cfg.env.num_envs)
        self.rollout_steps = int(cfg.rl.rollout_steps)
        self.train_env = ManiSkillChunkEnv(
            task_id=cfg.env.task_id,
            num_envs=self.num_envs,
            obs_mode=cfg.env.obs_mode,
            control_mode=cfg.env.control_mode,
            reward_mode=cfg.env.reward_mode,
            sim_backend=cfg.env.sim_backend,
            max_episode_steps=int(cfg.env.max_episode_steps),
            reconfiguration_freq=int(cfg.env.train_reconfiguration_freq)
            if cfg.env.train_reconfiguration_freq is not None
            else 1,
            n_obs_steps=base_policy.n_obs_steps,
            n_action_steps=base_policy.n_action_steps,
            auto_reset_on_chunk_end=True,
            ignore_terminations=bool(cfg.env.ignore_terminations),
            clip_actions=bool(cfg.env.clip_actions),
        )
        self.eval_save_results = bool(cfg.env.get("eval_save_results", True))
        self.eval_save_videos = bool(cfg.env.get("eval_save_videos", True))
        self.eval_num_videos = int(cfg.env.get("eval_num_videos", 64)) if self.eval_save_videos else 0
        self.evaluator = ParallelEvaluator(
            task_id=cfg.env.task_id,
            num_envs=int(cfg.env.eval_num_envs),
            num_episodes=int(cfg.env.eval_num_episodes),
            obs_mode=cfg.env.obs_mode,
            control_mode=cfg.env.control_mode,
            reward_mode=cfg.env.reward_mode,
            sim_backend=cfg.env.sim_backend,
            max_episode_steps=int(cfg.env.max_episode_steps),
            reconfiguration_freq=int(cfg.env.eval_reconfiguration_freq),
            n_obs_steps=base_policy.n_obs_steps,
            n_action_steps=base_policy.n_action_steps,
            eval_seed_base=int(cfg.env.eval_seed_base),
            clip_actions=bool(cfg.env.clip_actions),
            record_video=self.eval_save_videos,
            video_width=int(cfg.env.get("eval_video_width", 256)),
            video_height=int(cfg.env.get("eval_video_height", 256)),
            video_fps=int(cfg.env.get("eval_video_fps", 20)),
        )

        self.buffer = RolloutBuffer(num_steps=self.rollout_steps, num_envs=self.num_envs, device=self.device)
        self.reward_scaler = (
            RunningRewardScaler(self.num_envs, gamma=float(cfg.rl.ppo.gamma), device=self.device)
            if bool(cfg.rl.ppo.reward_scale_running)
            else None
        )

        # Strictly disjoint training seed range (>= 200000) vs eval_seed_base (100000)
        self.train_seed_base = 200000 + int(cfg.seed) * 100000
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(cfg.seed) + 1337)

        self.total_env_steps = 0
        self.total_chunks = 0
        self.noise_update_steps = 0
        self.best_eval_sr = -1.0
        self._obs_hist: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def _value(self, obs_hist: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.is_fpopp_update:
            assert self.fpopp_actor is not None
            _, cond_emb = self.fpopp_actor.encode_obs(obs_hist, detach=True)
        else:
            assert self.ppo_actor is not None
            _, cond_emb = self.ppo_actor.encode_obs(obs_hist, detach=True)
        return self.critic(cond_emb)

    def _critic_forward(self, obs_hist: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.is_fpopp_update:
            assert self.fpopp_actor is not None
            _, cond_emb = self.fpopp_actor.encode_obs(obs_hist, detach=True)
        else:
            assert self.ppo_actor is not None
            _, cond_emb = self.ppo_actor.encode_obs(obs_hist, detach=True)
        return self.critic(cond_emb.detach())

    def rafe_noise_update(self, gradient_steps: int) -> Dict[str, float]:
        """Optimize RAFE noise head on D_E with Actor/Critic strictly frozen."""
        assert self.is_rafe_explore and self.ppo_actor is not None
        assert self.noise_optimizer is not None and self.expert_ds is not None
        if gradient_steps <= 0:
            return {}

        t0 = time.perf_counter()
        self.ppo_actor.base_actor.eval()
        self.critic.eval()
        assert self.ppo_actor.noise_head is not None
        self.ppo_actor.noise_head.train()

        bs = int(self.cfg.rl.rafe.batch_size)
        sample_all = bool(self.cfg.rl.rafe.sample_all_steps)
        grad_clip = float(self.cfg.rl.rafe.max_grad_norm)
        last_metrics: Dict[str, float] = {}

        for _ in range(int(gradient_steps)):
            batch = self.expert_ds.sample_batch(batch_size=bs, device=self.device, generator=self.rng)
            loss, metrics = self.ppo_actor.compute_expert_interpolation_noise_loss(
                batch,
                sample_all_steps=sample_all,
                generator=self.rng,
            )
            self.noise_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.ppo_actor.noise_head_parameters(), grad_clip)
            self.noise_optimizer.step()
            self.noise_update_steps += 1
            last_metrics = metrics

        last_metrics["noise_update_time_sec"] = time.perf_counter() - t0
        last_metrics["noise_update_steps_total"] = float(self.noise_update_steps)
        return last_metrics

    @torch.no_grad()
    def collect_rollout(self, itr: int) -> Dict[str, float]:
        """Collect `rollout_steps` chunks across `num_envs` GPU environments."""
        t0 = time.perf_counter()
        self.buffer.reset()

        reconfig_interval = int(self.cfg.rl.reconfig_reset_interval)
        if self._obs_hist is None:
            self._obs_hist = self.train_env.reset(seed=self.train_seed_base, reconfigure=True)
            if self.reward_scaler is not None:
                self.reward_scaler.returns.zero_()
        elif reconfig_interval > 0 and itr > 0 and (itr % reconfig_interval == 0):
            # Audit Fix 3 + P2-1: Full reconfiguration reset to refresh geometries & sync reward scaler
            self._obs_hist = self.train_env.reset(seed=self.train_seed_base + itr * 1000, reconfigure=True)
            if self.reward_scaler is not None:
                self.reward_scaler.returns.zero_()

        if self.ppo_actor is not None:
            self.ppo_actor.eval()
        if self.fpopp_actor is not None:
            self.fpopp_actor.eval()
        self.critic.eval()

        completed_episodes: List[Dict[str, Any]] = []
        raw_reward_sum = 0.0
        rollout_env_steps = 0
        sigma_means: List[float] = []
        fpopp_clips: List[float] = []
        reward_scale_const = float(self.cfg.rl.ppo.reward_scale_const)

        for _ in range(self.rollout_steps):
            obs_cur = self._obs_hist
            values = self._value(obs_cur)

            if self.method == "fpopp":
                assert self.fpopp_actor is not None
                zero_latent = bool(self.cfg.rl.fpopp.get("rollout_zero_latent", False))
                action_exec, norm_actions, vis_cond, _, clip_frac = self.fpopp_actor.sample(
                    obs_cur, generator=self.rng, zero_latent=zero_latent
                )
                fpopp_clips.append(clip_frac)
                cfm_t, cfm_noise = self.fpopp_actor.draw_cfm(
                    norm_actions,
                    mc_samples=int(self.cfg.rl.fpopp.mc_samples),
                    generator=self.rng,
                )
                old_cfm_loss = self.fpopp_actor.cfm_losses(
                    vis_cond=vis_cond,
                    norm_actions=norm_actions,
                    time=cfm_t,
                    noise=cfm_noise,
                    mc_batch_size=int(self.cfg.rl.fpopp.mc_batch_size),
                )
                extra = {
                    "norm_actions": norm_actions,
                    "vis_cond": vis_cond,
                    "cfm_time": cfm_t,
                    "cfm_noise": cfm_noise,
                    "old_cfm_loss": old_cfm_loss,
                }
            elif self.method in ("fixed_fpopp", "rafe_fpopp"):
                assert self.ppo_actor is not None and self.fpopp_actor is not None
                zero_latent = bool(self.cfg.rl.fpopp.get("rollout_zero_latent", False))
                x0 = (
                    torch.zeros(
                        (self.num_envs, self.base_policy.horizon, self.base_policy.action_dim),
                        device=self.device,
                        dtype=self.base_policy.dtype,
                    )
                    if zero_latent
                    else None
                )
                action_exec, chains, _, noise_summary = self.ppo_actor.get_actions(
                    obs_cur, eval_mode=False, generator=self.rng, initial_noise=x0
                )
                raw_final = chains[:, -1]
                clip_final = float(self.cfg.rl.final_action_clip_value)
                norm_actions = raw_final.clamp(-clip_final, clip_final)
                clip_frac = float((norm_actions != raw_final).float().mean().item())
                vis_cond, _ = self.fpopp_actor.encode_obs(obs_cur, detach=True)
                cfm_t, cfm_noise = self.fpopp_actor.draw_cfm(
                    norm_actions,
                    mc_samples=int(self.cfg.rl.fpopp.mc_samples),
                    generator=self.rng,
                )
                old_cfm_loss = self.fpopp_actor.cfm_losses(
                    vis_cond=vis_cond,
                    norm_actions=norm_actions,
                    time=cfm_t,
                    noise=cfm_noise,
                    mc_batch_size=int(self.cfg.rl.fpopp.mc_batch_size),
                )
                sigma_means.append(noise_summary["rollout/sigma_mean"])
                fpopp_clips.append(clip_frac)
                extra = {
                    "norm_actions": norm_actions.detach(),
                    "vis_cond": vis_cond,
                    "cfm_time": cfm_t,
                    "cfm_noise": cfm_noise,
                    "old_cfm_loss": old_cfm_loss,
                }
            else:
                assert self.ppo_actor is not None
                action_exec, chains, logprob, noise_summary = self.ppo_actor.get_actions(
                    obs_cur, eval_mode=False, generator=self.rng
                )
                sigma_means.append(noise_summary["rollout/sigma_mean"])
                extra = {
                    "chains": chains,
                    "logprobs": logprob,
                }

            next_obs_hist, chunk_rew, chunk_term, chunk_trunc, info = self.train_env.step_chunk(action_exec)
            raw_reward_sum += float(chunk_rew.sum().item())
            rollout_env_steps += int(info["env_steps_active"])
            self.total_env_steps += int(info["env_steps_active"])
            self.total_chunks += self.num_envs
            completed_episodes.extend(info["completed_episodes"])

            if self.is_fpopp_update:
                extra["exec_mask"] = execution_mask(info["executed_steps"], self.base_policy.horizon)

            # Exact GAE truncation bootstrapping: compute V(final_obs_hist) BEFORE partial reset
            bootstrap_val = torch.zeros_like(values)
            trunc_only = chunk_trunc & (~chunk_term)
            if trunc_only.any():
                bootstrap_val = self._value(info["final_obs_hist"])

            scaled_rew = chunk_rew * reward_scale_const
            if self.reward_scaler is not None:
                scaled_rew = self.reward_scaler.update_and_scale(scaled_rew, chunk_term | chunk_trunc)

            self.buffer.add(
                obs_hist=obs_cur,
                reward=scaled_rew,
                value=values,
                terminated=chunk_term,
                truncated=chunk_trunc,
                bootstrap_value=bootstrap_val,
                **extra,
            )
            self._obs_hist = next_obs_hist

        last_values = self._value(self._obs_hist)
        self.buffer.compute_gae(
            last_values=last_values,
            gamma=float(self.cfg.rl.ppo.gamma),
            gae_lambda=float(self.cfg.rl.ppo.gae_lambda),
        )

        elapsed = time.perf_counter() - t0
        n_comp = len(completed_episodes)
        n_term = sum(1 for e in completed_episodes if e["terminated"])
        n_trunc = sum(1 for e in completed_episodes if e["truncated"])
        n_succ = sum(1 for e in completed_episodes if e["success_once"])

        metrics = {
            "rollout/time_sec": elapsed,
            "rollout/env_steps": float(rollout_env_steps),
            "rollout/total_env_steps": float(self.total_env_steps),
            "rollout/fps": float(rollout_env_steps / max(elapsed, 1e-6)),
            "rollout/completed_episodes": float(n_comp),
            "rollout/terminated_episodes": float(n_term),
            "rollout/truncated_episodes": float(n_trunc),
            "rollout/success_rate": float(n_succ / max(n_comp, 1)) if n_comp > 0 else float("nan"),
            "rollout/return_mean": float(np.mean([e["return"] for e in completed_episodes])) if n_comp > 0 else float("nan"),
            "rollout/episode_len_mean": float(np.mean([e["length"] for e in completed_episodes])) if n_comp > 0 else float("nan"),
            "rollout/chunk_reward_mean": float(raw_reward_sum / max(self.rollout_steps * self.num_envs, 1)),
        }
        if sigma_means:
            metrics["rollout/sigma_mean"] = float(np.mean(sigma_means))
        if fpopp_clips:
            metrics["rollout/action_clip_frac"] = float(np.mean(fpopp_clips))
        return metrics

    def _update_ppo_methods(self, flat_data: Dict[str, Any], update_actor: bool) -> Dict[str, float]:
        assert self.ppo_actor is not None
        self.ppo_actor.train()
        self.critic.train()

        ppo_cfg = self.cfg.rl.ppo
        epochs = (
            int(ppo_cfg.update_epochs)
            if update_actor
            else int(ppo_cfg.get("critic_warmup_epochs", ppo_cfg.update_epochs))
        )
        mb_size = int(ppo_cfg.minibatch_size)
        clip_coef = float(ppo_cfg.clip_coef)
        clip_vloss = ppo_cfg.clip_vloss_coef
        vf_coef = float(ppo_cfg.vf_coef)
        ent_coef = float(ppo_cfg.ent_coef)
        max_grad_norm = float(ppo_cfg.max_grad_norm)
        target_kl = ppo_cfg.target_kl
        bc_anchor_coeff = float(self.cfg.rl.bc_anchor_coeff)
        actor_fm_coeff = float(self.cfg.rl.actor_fm_coeff)
        learn_noise_in_ppo = self.method == "reinflow"

        adv_all = flat_data["advantages"]
        if bool(ppo_cfg.norm_adv):
            flat_data["advantages"] = (adv_all - adv_all.mean()) / (adv_all.std(unbiased=False) + 1e-8)

        pg_losses, v_losses, ent_losses, kls, clipfracs, bc_losses, fm_losses = [], [], [], [], [], [], []
        early_stop = False

        for _ in range(epochs):
            for mb in RolloutBuffer.iter_minibatches(flat_data, mb_size, generator=self.rng):
                # 1. Critic loss
                new_values = self._critic_forward(mb["obs"])
                if clip_vloss is not None:
                    v_clipped = mb["values"] + (new_values - mb["values"]).clamp(-float(clip_vloss), float(clip_vloss))
                    v_loss_unclipped = (new_values - mb["returns"]).square()
                    v_loss_clipped = (v_clipped - mb["returns"]).square()
                    v_loss = 0.5 * torch.maximum(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * F.mse_loss(new_values, mb["returns"])

                self.critic_optimizer.zero_grad(set_to_none=True)
                (vf_coef * v_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_grad_norm)
                self.critic_optimizer.step()
                v_losses.append(float(v_loss.item()))

                if not update_actor:
                    continue

                # 2. Actor PPO loss
                new_logprob, entropy, _ = self.ppo_actor.get_logprobs(
                    mb["obs"],
                    mb["chains"],
                    get_entropy=(ent_coef > 0.0),
                    learn_exploration_noise=learn_noise_in_ppo,
                )
                logratio = (new_logprob - mb["logprobs"]).clamp(-20.0, 20.0)
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    clipfrac = float(((ratio - 1.0).abs() > clip_coef).float().mean().item())

                adv = mb["advantages"]
                pg_loss1 = -adv * ratio
                pg_loss2 = -adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.maximum(pg_loss1, pg_loss2).mean()

                total_actor_loss = pg_loss
                if ent_coef > 0.0 and entropy is not None:
                    ent_mean = entropy.mean()
                    total_actor_loss = total_actor_loss - ent_coef * ent_mean
                    ent_losses.append(float(ent_mean.item()))

                if bc_anchor_coeff > 0.0:
                    ref_act = mb["chains"][:, -1].clamp(-1.0, 1.0)
                    bc_l = self.ppo_actor.compute_bc_anchor_loss(mb["obs"], ref_actions=ref_act, generator=self.rng)
                    total_actor_loss = total_actor_loss + bc_anchor_coeff * bc_l
                    bc_losses.append(float(bc_l.item()))

                if actor_fm_coeff > 0.0 and self.expert_ds is not None:
                    ex_b = self.expert_ds.sample_batch(batch_size=min(mb_size, 64), device=self.device, generator=self.rng)
                    fm_l = self.ppo_actor.compute_actor_fm_loss(ex_b)
                    total_actor_loss = total_actor_loss + actor_fm_coeff * fm_l
                    fm_losses.append(float(fm_l.item()))

                self.actor_optimizer.zero_grad(set_to_none=True)
                total_actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.ppo_actor.actor_trainable_parameters(include_noise_head=learn_noise_in_ppo),
                    max_grad_norm,
                )
                self.actor_optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                kls.append(approx_kl)
                clipfracs.append(clipfrac)

                if target_kl is not None and approx_kl > float(target_kl):
                    early_stop = True
                    break
            if early_stop:
                break

        # Explained variance of critic
        y_pred = flat_data["values"]
        y_true = flat_data["returns"]
        var_y = float(y_true.var(unbiased=False).item())
        expl_var = float(1.0 - (y_true - y_pred).var(unbiased=False).item() / max(var_y, 1e-8)) if var_y > 1e-8 else 0.0

        out = {
            "loss/value": float(np.mean(v_losses)) if v_losses else 0.0,
            "loss/explained_var": expl_var,
            "loss/actor": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "loss/approx_kl": float(np.mean(kls)) if kls else 0.0,
            "loss/clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
            "loss/early_stop": float(early_stop),
        }
        if ent_losses:
            out["loss/entropy"] = float(np.mean(ent_losses))
        if bc_losses:
            out["loss/bc_anchor"] = float(np.mean(bc_losses))
        if fm_losses:
            out["loss/actor_fm"] = float(np.mean(fm_losses))
        return out

    def _update_fpopp(self, flat_data: Dict[str, Any], update_actor: bool) -> Dict[str, float]:
        assert self.fpopp_actor is not None
        self.fpopp_actor.train()
        self.critic.train()

        ppo_cfg = self.cfg.rl.ppo
        fpo_cfg = self.cfg.rl.fpopp
        epochs = (
            int(ppo_cfg.update_epochs)
            if update_actor
            else int(ppo_cfg.get("critic_warmup_epochs", ppo_cfg.update_epochs))
        )
        mb_size = int(ppo_cfg.minibatch_size)
        vf_coef = float(ppo_cfg.vf_coef)
        clip_vloss = ppo_cfg.clip_vloss_coef
        max_grad_norm = float(ppo_cfg.max_grad_norm)
        bc_anchor_coeff = float(self.cfg.rl.bc_anchor_coeff)
        actor_fm_coeff = float(self.cfg.rl.actor_fm_coeff)

        adv_all = flat_data["advantages"]
        if bool(ppo_cfg.norm_adv):
            flat_data["advantages"] = (adv_all - adv_all.mean()) / (adv_all.std(unbiased=False) + 1e-8)

        actor_losses, v_losses, kls, clipfracs, ratio_means = [], [], [], [], []
        bc_losses, fm_losses = [], []

        for _ in range(epochs):
            for mb in RolloutBuffer.iter_minibatches(flat_data, mb_size, generator=self.rng):
                # 1. Critic update
                new_values = self._critic_forward(mb["obs"])
                if clip_vloss is not None:
                    v_clipped = mb["values"] + (new_values - mb["values"]).clamp(-float(clip_vloss), float(clip_vloss))
                    v_loss = 0.5 * torch.maximum(
                        (new_values - mb["returns"]).square(),
                        (v_clipped - mb["returns"]).square(),
                    ).mean()
                else:
                    v_loss = 0.5 * F.mse_loss(new_values, mb["returns"])

                self.critic_optimizer.zero_grad(set_to_none=True)
                (vf_coef * v_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_grad_norm)
                self.critic_optimizer.step()
                v_losses.append(float(v_loss.item()))

                if not update_actor:
                    continue

                # 2. FPO++ Actor update (per-sample CFM ratio + asymmetric trust region)
                # P1-2: reuse cached vis_cond when obs_encoder is frozen; recompute live with grad when unfrozen
                if self.fpopp_actor.freeze_obs_encoder:
                    vis_cond_cur = mb["vis_cond"]
                    detach_vis = True
                else:
                    vis_cond_cur, _ = self.fpopp_actor.encode_obs(mb["obs"], detach=False)
                    detach_vis = False
                cur_cfm_loss = self.fpopp_actor.cfm_losses(
                    vis_cond=vis_cond_cur,
                    norm_actions=mb["norm_actions"],
                    time=mb["cfm_time"],
                    noise=mb["cfm_noise"],
                    mc_batch_size=int(fpo_cfg.mc_batch_size),
                    detach_vis_cond=detach_vis,
                )
                act_loss, m = fpopp_surrogate_loss(
                    old_loss=mb["old_cfm_loss"],
                    current_loss=cur_cfm_loss,
                    mask=mb["exec_mask"],
                    advantages=mb["advantages"],
                    clip_coef=float(fpo_cfg.clip_coef),
                    old_loss_cap=fpo_cfg.old_loss_cap,
                    logratio_cap=fpo_cfg.logratio_cap,
                    average_chunk=bool(fpo_cfg.average_chunk),
                )

                total_actor_loss = act_loss
                if bc_anchor_coeff > 0.0:
                    bc_l = self.fpopp_actor.compute_bc_anchor_loss(
                        mb["obs"], ref_actions=mb["norm_actions"], generator=self.rng
                    )
                    total_actor_loss = total_actor_loss + bc_anchor_coeff * bc_l
                    bc_losses.append(float(bc_l.item()))
                if actor_fm_coeff > 0.0 and self.expert_ds is not None:
                    ex_b = self.expert_ds.sample_batch(batch_size=min(mb_size, 64), device=self.device, generator=self.rng)
                    fm_l = self.fpopp_actor.compute_actor_fm_loss(ex_b)
                    total_actor_loss = total_actor_loss + actor_fm_coeff * fm_l
                    fm_losses.append(float(fm_l.item()))

                self.actor_optimizer.zero_grad(set_to_none=True)
                total_actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.fpopp_actor.actor_trainable_parameters(), max_grad_norm)
                self.actor_optimizer.step()

                actor_losses.append(float(m["actor_loss"].item()))
                kls.append(float(m["approx_kl"].item()))
                clipfracs.append(float(m["clip_fraction"].item()))
                ratio_means.append(float(m["ratio_mean"].item()))

        y_pred = flat_data["values"]
        y_true = flat_data["returns"]
        var_y = float(y_true.var(unbiased=False).item())
        expl_var = float(1.0 - (y_true - y_pred).var(unbiased=False).item() / max(var_y, 1e-8)) if var_y > 1e-8 else 0.0

        out = {
            "loss/value": float(np.mean(v_losses)) if v_losses else 0.0,
            "loss/explained_var": expl_var,
            "loss/actor": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "loss/approx_kl": float(np.mean(kls)) if kls else 0.0,
            "loss/clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
            "loss/ratio_mean": float(np.mean(ratio_means)) if ratio_means else 1.0,
        }
        if bc_losses:
            out["loss/bc_anchor"] = float(np.mean(bc_losses))
        if fm_losses:
            out["loss/actor_fm"] = float(np.mean(fm_losses))
        return out

    def evaluate(self, tag: str = "eval") -> Dict[str, float]:
        """Pure-Actor deterministic ODE evaluation (noise head removed, zero extra overhead)."""
        self.base_policy.eval()
        save_dir = (self.run_dir / "evals" / tag) if self.eval_save_results else None
        return self.evaluator.evaluate(
            self.base_policy,
            save_dir=save_dir,
            num_videos=self.eval_num_videos,
        )

    def save_rl_checkpoint(self, path: Path, itr: int, eval_metrics: Optional[Dict[str, float]] = None) -> None:
        # Pure deployable policy checkpoint (noise head removed)
        save_policy_checkpoint(
            path=path,
            policy=self.base_policy,
            cfg=self.ckpt_cfg,
            step=itr,
            manifest_path=self.manifest_path,
            eval_metrics=eval_metrics,
        )

    def train(self) -> Dict[str, Any]:
        num_iters = int(self.cfg.rl.num_iterations)
        eval_interval = int(self.cfg.rl.eval_interval)
        critic_warmup = int(self.cfg.rl.ppo.critic_warmup_iterations)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        t_train_start = time.perf_counter()
        history: List[Dict[str, Any]] = []

        try:
            # 0. Optional initial evaluation at itr=0 before any RL updates
            if bool(self.cfg.rl.eval_at_start):
                ev0 = self.evaluate(tag="itr_000_pretrained")
                self.best_eval_sr = ev0["eval/success_rate"]
                # P0-2: always save initial best.ckpt so best.ckpt exists even if RL never exceeds BC
                self.save_rl_checkpoint(self.ckpt_dir / "best.ckpt", itr=0, eval_metrics=ev0)
                self.logger.log(ev0, step=0)
                print(
                    f"[RL {self.cfg.env.task_id} | {self.method}] itr=  0 (pretrained) | "
                    f"eval_sr={ev0['eval/success_rate']*100:5.1f}% | ret={ev0['eval/return_mean']:.2f} | "
                    f"eval_t={ev0['eval/time_sec']:.2f}s",
                    flush=True,
                )

            # 1. RAFE cold-start noise head warmup BEFORE iteration 0 rollout
            if self.is_rafe_explore:
                warmup_steps = int(self.cfg.rl.rafe.initial_warmup_steps)
                if warmup_steps > 0:
                    w_metrics = self.rafe_noise_update(gradient_steps=warmup_steps)
                    self.logger.log(w_metrics, step=0)
                    if self.ppo_actor is not None and self.ppo_actor.clean_final_step:
                        print(
                            f"[RAFE Warmup] steps={warmup_steps} ({w_metrics.get('noise_update_time_sec', 0.0):.2f}s) | "
                            f"sigma(s0/s4/s8/s9)={w_metrics.get('noise_sigma_mean_by_step/0', float('nan')):.4f}/"
                            f"{w_metrics.get('noise_sigma_mean_by_step/4', float('nan')):.4f}/"
                            f"{w_metrics.get('noise_sigma_mean_by_step/8', float('nan')):.4f}/"
                            f"{w_metrics.get('noise_sigma_mean_by_step/9', 0.0):.4f} | "
                            f"g_budget={w_metrics.get('noise_global_budget_ratio', float('nan')):.3f} | "
                            f"spread={w_metrics.get('noise_rel_spread_p90_p10_mean', float('nan')):.2f}x | "
                            f"sat(lo/hi)={w_metrics.get('noise_sigma_at_lower_bound_ratio', 0.0)*100:.1f}%/"
                            f"{w_metrics.get('noise_sigma_at_upper_bound_ratio', 0.0)*100:.1f}%",
                            flush=True,
                        )
                    else:
                        print(
                            f"[RAFE Warmup] steps={warmup_steps} ({w_metrics.get('noise_update_time_sec', 0.0):.2f}s) | "
                            f"sigma(s0/s4/s9)={w_metrics.get('noise_sigma_mean_by_step/0', float('nan')):.4f}/"
                            f"{w_metrics.get('noise_sigma_mean_by_step/4', float('nan')):.4f}/"
                            f"{w_metrics.get('noise_sigma_mean_by_step/9', float('nan')):.4f} | "
                            f"budget(s0/s4/s9)={w_metrics.get('noise_budget_ratio_by_step/0', float('nan')):.2f}/"
                            f"{w_metrics.get('noise_budget_ratio_by_step/4', float('nan')):.2f}/"
                            f"{w_metrics.get('noise_budget_ratio_by_step/9', float('nan')):.2f} | "
                            f"spread={w_metrics.get('noise_rel_spread_p90_p10_mean', float('nan')):.2f}x | "
                            f"sat(lo/hi)={w_metrics.get('noise_sigma_at_lower_bound_ratio', 0.0)*100:.1f}%/"
                            f"{w_metrics.get('noise_sigma_at_upper_bound_ratio', 0.0)*100:.1f}%",
                            flush=True,
                        )

            # 2. Main Online RL Loop
            actor_lr_base = float(self.cfg.rl.actor_lr)
            actor_lr_schedule = str(self.cfg.rl.get("actor_lr_schedule", "cosine")).lower()
            actor_min_lr = float(self.cfg.rl.get("actor_min_lr", actor_lr_base))
            active_actor_iters = max(1, num_iters - critic_warmup)

            for itr in range(1, num_iters + 1):
                t_itr = time.perf_counter()
                rollout_metrics = self.collect_rollout(itr=itr - 1)
                flat_data = self.buffer.build_flat_dataset()

                update_actor = (itr - 1) >= critic_warmup
                if update_actor:
                    if actor_lr_schedule == "cosine":
                        active_idx = (itr - 1) - critic_warmup
                        progress = float(active_idx) / float(max(active_actor_iters - 1, 1))
                        cur_actor_lr = actor_min_lr + 0.5 * (actor_lr_base - actor_min_lr) * (
                            1.0 + math.cos(math.pi * progress)
                        )
                    else:
                        cur_actor_lr = actor_lr_base
                    for pg in self.actor_optimizer.param_groups:
                        pg["lr"] = cur_actor_lr
                else:
                    cur_actor_lr = actor_lr_base

                t_upd = time.perf_counter()
                if self.is_fpopp_update:
                    upd_metrics = self._update_fpopp(flat_data, update_actor=update_actor)
                else:
                    upd_metrics = self._update_ppo_methods(flat_data, update_actor=update_actor)
                upd_metrics["update/time_sec"] = time.perf_counter() - t_upd
                upd_metrics["train/actor_lr"] = float(cur_actor_lr)

                # Alternating RAFE expert NLL update (frozen Actor/Critic; skip during critic warmup)
                noise_metrics: Dict[str, float] = {}
                if self.is_rafe_explore:
                    refresh_mode = str(self.cfg.rl.rafe.refresh_mode).lower()
                    upd_interval = int(self.cfg.rl.rafe.update_interval)
                    if update_actor and refresh_mode == "alternating" and upd_interval > 0 and (itr % upd_interval == 0):
                        noise_metrics = self.rafe_noise_update(gradient_steps=int(self.cfg.rl.rafe.gradient_steps))

                eval_metrics: Dict[str, float] = {}
                should_eval = (eval_interval > 0 and (itr % eval_interval == 0)) or (itr == num_iters)
                if should_eval:
                    eval_metrics = self.evaluate(tag=f"itr_{itr:03d}")
                    sr = eval_metrics["eval/success_rate"]
                    if sr >= self.best_eval_sr:
                        self.best_eval_sr = sr
                        self.save_rl_checkpoint(self.ckpt_dir / "best.ckpt", itr=itr, eval_metrics=eval_metrics)

                itr_sec = time.perf_counter() - t_itr
                record: Dict[str, Any] = {
                    "itr": itr,
                    "itr/time_sec": itr_sec,
                    "itr/actor_updated": float(update_actor),
                }
                record.update(rollout_metrics)
                record.update(upd_metrics)
                record.update(noise_metrics)
                record.update(eval_metrics)
                self.logger.log(record, step=itr)
                history.append(record)

                # Compact one-line console monitoring summary
                r_sr = rollout_metrics["rollout/success_rate"]
                r_sr_s = f"{r_sr*100:5.1f}%" if math.isfinite(r_sr) else "  n/a "
                parts = [
                    f"[RL {self.cfg.env.task_id} | {self.method:11s}] itr={itr:3d}/{num_iters} ({itr_sec:4.1f}s)",
                    f"r_sr={r_sr_s} (ep={int(rollout_metrics['rollout/completed_episodes']):3d}, tr={int(rollout_metrics['rollout/truncated_episodes']):2d})",
                    f"kl={upd_metrics['loss/approx_kl']:.4f} cf={upd_metrics['loss/clipfrac']:.3f} vf={upd_metrics['loss/value']:.3f} ev={upd_metrics['loss/explained_var']:.3f}"
                    + (f" bc={upd_metrics['loss/bc_anchor']:.4f}" if "loss/bc_anchor" in upd_metrics else ""),
                ]
                if noise_metrics:
                    if self.ppo_actor is not None and self.ppo_actor.clean_final_step:
                        parts.append(
                            f"sig0/8/9={noise_metrics.get('noise_sigma_mean_by_step/0', float('nan')):.4f}/"
                            f"{noise_metrics.get('noise_sigma_mean_by_step/8', float('nan')):.4f}/"
                            f"{noise_metrics.get('noise_sigma_mean_by_step/9', 0.0):.4f} "
                            f"spr={noise_metrics.get('noise_rel_spread_p90_p10_mean', float('nan')):.2f}x"
                        )
                    else:
                        parts.append(
                            f"sig0/9={noise_metrics.get('noise_sigma_mean_by_step/0', float('nan')):.4f}/"
                            f"{noise_metrics.get('noise_sigma_mean_by_step/9', float('nan')):.4f} "
                            f"spr={noise_metrics.get('noise_rel_spread_p90_p10_mean', float('nan')):.2f}x"
                        )
                if eval_metrics:
                    parts.append(
                        f"EVAL={eval_metrics['eval/success_rate']*100:5.1f}% (best={self.best_eval_sr*100:5.1f}%, {eval_metrics['eval/time_sec']:.1f}s)"
                    )
                print(" | ".join(parts), flush=True)

            self.save_rl_checkpoint(self.ckpt_dir / "last.ckpt", itr=num_iters, eval_metrics=eval_metrics)
            peak_vram = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
            summary = {
                "run_dir": str(self.run_dir),
                "method": self.method,
                "task_id": str(self.cfg.env.task_id),
                "best_eval_sr": float(self.best_eval_sr),
                "total_time_sec": float(time.perf_counter() - t_train_start),
                "mean_itr_sec": float(np.mean([h["itr/time_sec"] for h in history])) if history else 0.0,
                "peak_vram_mib": float(peak_vram),
                "total_env_steps": int(self.total_env_steps),
            }
            print(
                f"\n[RL DONE] {self.method} on {self.cfg.env.task_id} | best_eval_sr={self.best_eval_sr*100:.1f}% | "
                f"mean_itr={summary['mean_itr_sec']:.2f}s | total={summary['total_time_sec']:.1f}s | "
                f"peak_vram={peak_vram:.1f} MiB",
                flush=True,
            )
            return summary
        finally:
            self.train_env.close()
            self.evaluator.close()
            self.logger.close()

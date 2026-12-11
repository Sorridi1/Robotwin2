"""Stochastic Flow PPO adapter supporting Fixed, ReinFlow, and RAFE (v3 / ablations).

Implements all Milestone 2 audit requirements:
- Audit Fix 2: Deterministically disables ALL Dropout (including MultiheadAttention.dropout)
  inside base_actor so rollout, PPO get_logprobs, and RAFE NLL match bit-for-bit in both
  .eval() and .train() modes; RAFE noise head explicitly fixes time_scale=1000.0.
- Audit Fix 4: Unifies denoised_clip_value (default 3.0) and final_action_clip_value
  (default 1.0) across rollout sampling, PPO logprob recomputation, RAFE expert NLL,
  and deterministic pure-Actor ParallelEvaluator rollouts.
- Strict gradient isolation: RAFE expert NLL never leaks gradients to Actor/ObsEncoder/Critic,
  and PPO loss never updates RAFE noise head parameters.
"""

import copy
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from ..models.maniflow_policy import ManiFlowPolicy
from .noise_head import ActionConditionedResidualNoiseHead


def disable_all_dropout(module: nn.Module) -> None:
    """Deterministically disable every Dropout and MultiheadAttention dropout in `module`."""
    for m in module.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            m.p = 0.0
            m.eval()
        elif isinstance(m, nn.MultiheadAttention):
            m.dropout = 0.0


def _expand_flow_time(time: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
    if sample.ndim != 3:
        raise ValueError(f"Expected sample [B,H,Da], got {tuple(sample.shape)}")
    if not torch.is_tensor(time):
        time = torch.as_tensor(time, device=sample.device, dtype=sample.dtype)
    time = time.to(device=sample.device, dtype=sample.dtype)
    if time.ndim == 0:
        time = time.expand(sample.shape[0])
    if time.ndim != 1 or time.shape[0] != sample.shape[0]:
        raise ValueError(f"Expected time scalar or [B], got {tuple(time.shape)}")
    return time.view(sample.shape[0], 1, 1)


def compute_expert_interpolation_state(
    x0: torch.Tensor,
    action: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    """Linear Flow Matching interpolation path X_t = (1 - t) X_0 + t a*."""
    if x0.shape != action.shape or x0.ndim != 3:
        raise ValueError(f"Expected matching [B,H,Da], got {tuple(x0.shape)} and {tuple(action.shape)}")
    t = _expand_flow_time(time, x0)
    return (1.0 - t) * x0 + t * action.to(device=x0.device, dtype=x0.dtype)


class PPOFlowActor(nn.Module):
    """Unified stochastic-flow PPO actor for Fixed, ReinFlow, and RAFE (v3 / ablations)."""

    def __init__(
        self,
        base_actor: ManiFlowPolicy,
        method_mode: str = "rafe",
        inference_steps: Optional[int] = None,
        freeze_obs_encoder: bool = True,
        denoised_clip_value: float = 3.0,
        final_action_clip_value: float = 1.0,
        randn_clip_value: Optional[float] = 3.0,
        normalize_denoising_horizon: bool = True,
        normalize_act_space_dimension: bool = True,
        account_for_initial_stochasticity: bool = False,
        mask_unexecuted_tail: bool = True,
        # Base macroscopic noise schedule (gentle decreasing linear envelope)
        base_sigma_schedule: str = "linear",
        base_sigma_max: float = 0.025,
        base_sigma_min: float = 0.012,
        base_sigma_const: float = 0.02,
        sigma_min: float = 0.006,
        sigma_max: float = 0.06,
        min_sampling_denoising_std: float = 0.006,
        learn_explore_noise_from: int = 0,
        clean_final_step: bool = False,
        # Noise head architecture (used by reinflow & rafe)
        noise_backbone: str = "tcn",
        noise_output_mode: str = "full",
        noise_time_dim: int = 16,
        noise_time_scale: float = 1000.0,
        noise_model_dim: int = 128,
        noise_action_embed_dim: int = 64,
        noise_hidden_dims: Sequence[int] = (128, 128),
        noise_activation: str = "mish",
        tcn_kernel_size: int = 3,
        tcn_num_layers: int = 2,
        residual_scale: float = 1.0,
        zero_init_output: bool = True,
        use_horizon_pos_emb: bool = True,
        action_conditioned_noise: bool = True,
        # RAFE v3 objective settings
        rafe_loss_mode: str = "stage_norm",
        rafe_alpha: float = 0.25,
        rafe_ema_decay: float = 0.90,
        rafe_ratio_sq_max: float = 9.0,
        rafe_renorm_clamped_ratio: bool = True,
        rafe_sigma_floor: float = 0.008,
    ):
        super().__init__()
        method_mode = str(method_mode).lower()
        if method_mode not in ("fixed", "reinflow", "rafe"):
            raise ValueError(f"Unsupported method_mode={method_mode!r}; expected 'fixed', 'reinflow', or 'rafe'")
        if base_sigma_schedule not in ("linear", "cosine", "constant"):
            raise ValueError(f"Unsupported base_sigma_schedule={base_sigma_schedule!r}")
        if rafe_loss_mode not in ("stage_norm", "global_norm", "raw_nll"):
            raise ValueError(
                f"Unsupported rafe_loss_mode={rafe_loss_mode!r}; expected 'stage_norm', 'global_norm', or 'raw_nll'"
            )
        if not (0.0 <= float(rafe_alpha) <= 1.0):
            raise ValueError(f"rafe_alpha must be in [0, 1], got {rafe_alpha}")
        if not (0.0 <= float(rafe_ema_decay) < 1.0):
            raise ValueError(f"rafe_ema_decay must be in [0, 1), got {rafe_ema_decay}")
        if float(rafe_ratio_sq_max) <= 1.0:
            raise ValueError(f"rafe_ratio_sq_max must be > 1, got {rafe_ratio_sq_max}")

        self.method_mode = method_mode
        self.base_actor = base_actor
        self.inference_steps = int(inference_steps or base_actor.num_inference_steps)
        self.horizon = int(base_actor.horizon)
        self.action_dim = int(base_actor.action_dim)
        self.n_obs_steps = int(base_actor.n_obs_steps)
        self.n_action_steps = int(base_actor.n_action_steps)
        self.act_dim_total = self.horizon * self.action_dim
        self.freeze_obs_encoder = bool(freeze_obs_encoder)

        # Audit Fix 4: Enforce unified clipping bounds directly onto base_actor
        self.denoised_clip_value = float(denoised_clip_value) if denoised_clip_value is not None else None
        self.final_action_clip_value = float(final_action_clip_value) if final_action_clip_value is not None else None
        self.randn_clip_value = float(randn_clip_value) if randn_clip_value is not None else None
        self.base_actor.denoised_clip_value = self.denoised_clip_value
        self.base_actor.final_action_clip_value = self.final_action_clip_value

        self.normalize_denoising_horizon = bool(normalize_denoising_horizon)
        self.normalize_act_space_dimension = bool(normalize_act_space_dimension)
        self.account_for_initial_stochasticity = bool(account_for_initial_stochasticity)
        self.mask_unexecuted_tail = bool(mask_unexecuted_tail)
        self._logprob_horizon = self.n_action_steps if self.mask_unexecuted_tail else self.horizon
        self._logprob_act_dim = self._logprob_horizon * self.action_dim

        self.base_sigma_schedule = str(base_sigma_schedule)
        self.base_sigma_max = float(base_sigma_max)
        self.base_sigma_min = float(base_sigma_min)
        self.base_sigma_const = float(base_sigma_const)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.min_sampling_denoising_std = float(min_sampling_denoising_std)
        self.learn_explore_noise_from = int(learn_explore_noise_from)
        self.clean_final_step = bool(clean_final_step)
        if self.clean_final_step:
            if self.inference_steps < 2:
                raise ValueError(f"clean_final_step=True requires inference_steps >= 2, got {self.inference_steps}")
            if self.learn_explore_noise_from >= self.inference_steps - 1:
                raise ValueError(
                    f"clean_final_step=True requires learn_explore_noise_from < inference_steps - 1 "
                    f"({self.inference_steps - 1}), got {self.learn_explore_noise_from}"
                )

        self.rafe_loss_mode = str(rafe_loss_mode)
        self.rafe_alpha = float(rafe_alpha)
        self.rafe_ema_decay = float(rafe_ema_decay)
        self.rafe_ratio_sq_max = float(rafe_ratio_sq_max)
        self.rafe_renorm_clamped_ratio = bool(rafe_renorm_clamped_ratio)
        self.rafe_sigma_floor = float(rafe_sigma_floor)
        self._rafe_stage_mse_ema: List[Optional[float]] = [None] * self.inference_steps
        self._rafe_stage_rsq_ema: List[Optional[float]] = [None] * self.inference_steps
        self._rafe_global_mse_ema: Optional[float] = None
        self._rafe_global_rsq_ema: Optional[float] = None

        # Audit Fix 2: Disable all dropout deterministically in base_actor & frozen reference
        disable_all_dropout(self.base_actor)
        self.base_actor.normalizer.requires_grad_(False)
        if self.freeze_obs_encoder:
            self.base_actor.obs_encoder.requires_grad_(False)
            self.base_actor.obs_encoder.eval()

        # Frozen pretrained reference copy for optional bc_anchor_loss
        self.actor_ref = copy.deepcopy(self.base_actor)
        disable_all_dropout(self.actor_ref)
        self.actor_ref.requires_grad_(False)
        self.actor_ref.eval()

        # Exploration noise head (absent for Fixed schedule)
        if self.method_mode in ("reinflow", "rafe"):
            self.noise_head: Optional[ActionConditionedResidualNoiseHead] = ActionConditionedResidualNoiseHead(
                cond_dim=self.base_actor.cond_emb_dim,
                action_horizon=self.horizon,
                action_dim=self.action_dim,
                time_dim=noise_time_dim,
                time_scale=noise_time_scale,  # Explicit 1000.0
                model_dim=noise_model_dim,
                action_embed_dim=noise_action_embed_dim,
                hidden_dims=noise_hidden_dims,
                activation=noise_activation,
                action_conditioned_noise=action_conditioned_noise,
                noise_output_mode=noise_output_mode,
                noise_backbone=noise_backbone,
                tcn_kernel_size=tcn_kernel_size,
                tcn_num_layers=tcn_num_layers,
                residual_scale=residual_scale,
                zero_init_output=zero_init_output,
                use_horizon_pos_emb=use_horizon_pos_emb,
            )
            self.noise_head.to(device=self.device, dtype=self.dtype)
        else:
            self.noise_head = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.actor_ref.eval()
        # Keep obs_encoder frozen & eval when configured
        if self.freeze_obs_encoder:
            self.base_actor.obs_encoder.eval()
        # Audit Fix 2: Always keep dropout modules deterministic even during PPO .train()
        disable_all_dropout(self.base_actor)
        return self

    @property
    def device(self) -> torch.device:
        return self.base_actor.device

    @property
    def dtype(self) -> torch.dtype:
        return self.base_actor.dtype

    def actor_trainable_parameters(self, include_noise_head: Optional[bool] = None) -> List[nn.Parameter]:
        """Return parameters optimized by PPO.

        For RAFE, noise_head is NEVER included in PPO's optimizer.
        For ReinFlow, noise_head IS included in PPO's optimizer.
        """
        if include_noise_head is None:
            include_noise_head = self.method_mode == "reinflow"
        if self.method_mode == "rafe" and include_noise_head:
            raise ValueError("RAFE prohibits jointly optimizing noise_head inside PPO!")
        params = [p for p in self.base_actor.parameters() if p.requires_grad]
        if include_noise_head and self.noise_head is not None:
            params.extend(p for p in self.noise_head.parameters() if p.requires_grad)
        return params

    def noise_head_parameters(self) -> List[nn.Parameter]:
        if self.noise_head is None:
            return []
        return [p for p in self.noise_head.parameters() if p.requires_grad]

    def reset_rafe_ema(self) -> None:
        self._rafe_stage_mse_ema = [None] * self.inference_steps
        self._rafe_stage_rsq_ema = [None] * self.inference_steps
        self._rafe_global_mse_ema = None
        self._rafe_global_rsq_ema = None

    def encode_obs(
        self,
        obs_dict: Dict[str, torch.Tensor],
        actor: Optional[ManiFlowPolicy] = None,
        detach: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        actor = actor or self.base_actor
        if detach or self.freeze_obs_encoder:
            with torch.no_grad():
                vis_cond, cond_emb = actor.encode_obs(obs_dict)
            return vis_cond.detach(), cond_emb.detach()
        return actor.encode_obs(obs_dict)

    def compute_base_sigma(
        self,
        step: int,
        shape: Tuple[int, int, int],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Macroscopic flow-stage envelope sigma_bar_k (decreasing from step 0 -> K-1)."""
        if self.base_sigma_schedule == "constant":
            val = self.base_sigma_const
        else:
            if self.inference_steps <= 1:
                progress = 1.0
            else:
                progress = max(0.0, min(1.0, float(step) / float(self.inference_steps - 1)))
            if self.base_sigma_schedule == "linear":
                val = self.base_sigma_max * (1.0 - progress) + self.base_sigma_min * progress
            else:
                val = self.base_sigma_min + 0.5 * (self.base_sigma_max - self.base_sigma_min) * (
                    1.0 + math.cos(math.pi * progress)
                )
        return torch.full(shape, float(val), device=device, dtype=dtype)

    def compute_sigma(
        self,
        cond_emb: torch.Tensor,
        time: torch.Tensor,
        x: torch.Tensor,
        step: int,
        learn_exploration_noise: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute per-element exploration std sigma_k in float32 with log-space clamping."""
        lower = max(self.sigma_min, self.min_sampling_denoising_std)
        upper = max(self.sigma_max, self.min_sampling_denoising_std)
        base_sigma = self.compute_base_sigma(step, tuple(x.shape), device=x.device, dtype=torch.float32)

        if self.noise_head is None or step < self.learn_explore_noise_from:
            sigma = base_sigma.clamp(min=lower, max=upper)
            delta = torch.zeros_like(sigma)
            clamp_min = torch.zeros((), device=x.device, dtype=torch.float32)
            clamp_max = torch.zeros((), device=x.device, dtype=torch.float32)
        else:
            if learn_exploration_noise:
                delta = self.noise_head.predict_delta(cond_emb.detach(), time, x.detach()).float()
            else:
                with torch.no_grad():
                    delta = self.noise_head.predict_delta(cond_emb.detach(), time, x.detach()).float()
            if not torch.isfinite(delta).all():
                raise FloatingPointError("Noise head predicted non-finite log-sigma residual")
            log_sigma = base_sigma.log() + delta
            log_lower, log_upper = math.log(lower), math.log(upper)
            clamp_min = (log_sigma <= log_lower).float().mean()
            clamp_max = (log_sigma >= log_upper).float().mean()
            sigma = log_sigma.clamp(min=log_lower, max=log_upper).exp()

        if not learn_exploration_noise:
            sigma = sigma.detach()
            delta = delta.detach()
            clamp_min = clamp_min.detach()
            clamp_max = clamp_max.detach()

        stats = {
            "sigma_mean": sigma.detach().mean(),
            "base_sigma_mean": base_sigma.detach().mean(),
            "delta_abs_mean": delta.detach().abs().mean(),
            "clamp_ratio_min": clamp_min.detach(),
            "clamp_ratio_max": clamp_max.detach(),
        }
        return sigma, stats

    def _predict_velocity(
        self,
        actor: ManiFlowPolicy,
        x: torch.Tensor,
        t: torch.Tensor,
        vis_cond: torch.Tensor,
    ) -> torch.Tensor:
        dt = 1.0 / self.inference_steps
        dt_tensor = torch.full_like(t, dt)
        target_t = actor._compute_target_t(t, dt_tensor)
        return actor.predict_velocity(x, t, target_t, vis_cond)

    def gaussian_transition(
        self,
        x: torch.Tensor,
        step: int,
        vis_cond: torch.Tensor,
        cond_emb: torch.Tensor,
        learn_exploration_noise: bool = False,
        detach_mean: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Single unified Gaussian transition used by rollout, PPO, and RAFE NLL."""
        if not (0 <= int(step) < self.inference_steps):
            raise ValueError(f"Flow step {step} outside [0, {self.inference_steps})")
        dt = 1.0 / self.inference_steps
        t = torch.full((x.shape[0],), step * dt, device=x.device, dtype=x.dtype)

        def _mean_fn() -> torch.Tensor:
            vel = self._predict_velocity(self.base_actor, x, t, vis_cond)
            m = x + vel * dt
            if self.denoised_clip_value is not None:
                m = m.clamp(-self.denoised_clip_value, self.denoised_clip_value)
            return m

        if detach_mean:
            with torch.no_grad():
                mean = _mean_fn().detach()
        else:
            mean = _mean_fn()

        sigma, stats = self.compute_sigma(
            cond_emb=cond_emb,
            time=t,
            x=x,
            step=step,
            learn_exploration_noise=learn_exploration_noise,
        )
        return mean, sigma.to(dtype=mean.dtype), stats

    @torch.no_grad()
    def get_actions(
        self,
        obs_dict: Dict[str, torch.Tensor],
        eval_mode: bool = False,
        generator: Optional[torch.Generator] = None,
        initial_noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Sample stochastic (or deterministic eval) flow chain and compute exact logprob.

        Returns:
            action_exec: [B, n_action_steps, Da] unnormalized actions ready for env.step_chunk
            chains: [B, K+1, H, Da] latent chain states Y_0..Y_K
            logprob: [B] normalized chain log-probability matching get_logprobs()
            noise_summary: dict of scalar step-aggregated sigma diagnostics
        """
        vis_cond, cond_emb = self.encode_obs(obs_dict, detach=True)
        B = vis_cond.shape[0]
        shape = (B, self.horizon, self.action_dim)

        if initial_noise is None:
            xt = torch.randn(shape, device=self.device, dtype=self.dtype, generator=generator)
        else:
            xt = initial_noise.to(device=self.device, dtype=self.dtype).clone()
        if self.randn_clip_value is not None and not eval_mode:
            xt = xt.clamp(-self.randn_clip_value, self.randn_clip_value)

        chains = torch.empty((B, self.inference_steps + 1, self.horizon, self.action_dim), device=self.device, dtype=self.dtype)
        chains[:, 0] = xt

        Ta = self._logprob_horizon
        logprob = torch.zeros(B, device=self.device, dtype=torch.float32)
        logprob_steps = 0
        if self.account_for_initial_stochasticity:
            x0_exec = xt[:, :Ta, :].float()
            init_dist = Normal(torch.zeros_like(x0_exec), torch.ones_like(x0_exec))
            logprob = logprob + init_dist.log_prob(x0_exec).sum(dim=(-2, -1))
            logprob_steps += 1

        step_sigmas_all: List[float] = []
        active_sigmas: List[float] = []
        for step in range(self.inference_steps):
            is_clean_final = self.clean_final_step and (step == self.inference_steps - 1)
            if is_clean_final:
                dt = 1.0 / self.inference_steps
                t = torch.full((B,), step * dt, device=self.device, dtype=self.dtype)
                vel = self._predict_velocity(self.base_actor, xt, t, vis_cond)
                mean = xt + vel * dt
                if self.denoised_clip_value is not None:
                    mean = mean.clamp(-self.denoised_clip_value, self.denoised_clip_value)
                xt = mean
                step_sigmas_all.append(0.0)
                chains[:, step + 1] = xt
                continue

            mean, std, stats = self.gaussian_transition(
                xt, step, vis_cond, cond_emb, learn_exploration_noise=False, detach_mean=True
            )
            mean_exec = mean[:, :Ta, :].float()
            std_exec = std[:, :Ta, :].float()
            step_sig = float(std_exec.mean().item())
            step_sigmas_all.append(step_sig)
            active_sigmas.append(step_sig)
            dist_exec = Normal(mean_exec, std_exec)
            if eval_mode:
                xt = mean
            else:
                if generator is not None:
                    eps = torch.randn(mean_exec.shape, device=mean.device, dtype=torch.float32, generator=generator)
                    x_exec = (mean_exec + std_exec * eps).to(dtype=self.dtype)
                else:
                    x_exec = dist_exec.sample().to(dtype=self.dtype)
                if Ta < self.horizon:
                    xt = torch.cat([x_exec, mean[:, Ta:, :]], dim=1)
                else:
                    xt = x_exec
            logprob = logprob + dist_exec.log_prob(xt[:, :Ta, :].float()).sum(dim=(-2, -1))
            logprob_steps += 1
            chains[:, step + 1] = xt

        if self.normalize_denoising_horizon and logprob_steps > 0:
            logprob = logprob / float(logprob_steps)
        if self.normalize_act_space_dimension:
            logprob = logprob / float(self._logprob_act_dim)

        action_xt = xt
        if self.final_action_clip_value is not None:
            action_xt = action_xt.clamp(-self.final_action_clip_value, self.final_action_clip_value)
        action_pred = self.base_actor.normalizer["action"].unnormalize(action_xt)
        action_exec = action_pred[:, : self.n_action_steps]

        summary = {
            "rollout/sigma_mean": float(sum(active_sigmas) / max(len(active_sigmas), 1)),
            "rollout/sigma_s0": step_sigmas_all[0],
            "rollout/sigma_s_last_active": active_sigmas[-1] if active_sigmas else 0.0,
            "rollout/sigma_s_last": step_sigmas_all[-1],
        }
        return action_exec, chains, logprob, summary

    def get_logprobs(
        self,
        obs_dict: Dict[str, torch.Tensor],
        chains: torch.Tensor,
        get_entropy: bool = False,
        learn_exploration_noise: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        """Re-evaluate exact chain log-probability under current policy for PPO update."""
        if learn_exploration_noise is None:
            learn_exploration_noise = self.method_mode == "reinflow"
        if self.method_mode == "rafe" and learn_exploration_noise:
            raise ValueError("RAFE forbids gradient flow from PPO get_logprobs into noise_head!")

        chains = chains.to(device=self.device, dtype=self.dtype)
        vis_cond, cond_emb = self.encode_obs(obs_dict, detach=self.freeze_obs_encoder)
        B = chains.shape[0]

        Ta = self._logprob_horizon
        logprob = torch.zeros(B, device=self.device, dtype=torch.float32)
        entropy = torch.zeros(B, device=self.device, dtype=torch.float32) if get_entropy else None
        logprob_steps = 0

        if self.account_for_initial_stochasticity:
            x0 = chains[:, 0, :Ta, :].float()
            init_dist = Normal(torch.zeros_like(x0), torch.ones_like(x0))
            logprob = logprob + init_dist.log_prob(x0).sum(dim=(-2, -1))
            if get_entropy and entropy is not None:
                entropy = entropy + init_dist.entropy().sum(dim=(-2, -1))
            logprob_steps += 1

        step_stats = []
        for step in range(self.inference_steps):
            if self.clean_final_step and (step == self.inference_steps - 1):
                continue
            xt = chains[:, step]
            xnext = chains[:, step + 1]
            mean, std, stats = self.gaussian_transition(
                xt,
                step,
                vis_cond,
                cond_emb,
                learn_exploration_noise=learn_exploration_noise,
                detach_mean=False,
            )
            step_stats.append(stats)
            dist_exec = Normal(mean[:, :Ta, :].float(), std[:, :Ta, :].float())
            logprob = logprob + dist_exec.log_prob(xnext[:, :Ta, :].float()).sum(dim=(-2, -1))
            if get_entropy and entropy is not None:
                entropy = entropy + dist_exec.entropy().sum(dim=(-2, -1))
            logprob_steps += 1

        if self.normalize_denoising_horizon and logprob_steps > 0:
            logprob = logprob / float(logprob_steps)
            if entropy is not None:
                entropy = entropy / float(logprob_steps)
        if self.normalize_act_space_dimension:
            logprob = logprob / float(self._logprob_act_dim)
            if entropy is not None:
                entropy = entropy / float(self._logprob_act_dim)

        agg = {
            "sigma_mean": torch.stack([s["sigma_mean"] for s in step_stats]).mean(),
            "clamp_ratio_min": torch.stack([s["clamp_ratio_min"] for s in step_stats]).mean(),
            "clamp_ratio_max": torch.stack([s["clamp_ratio_max"] for s in step_stats]).mean(),
        }
        return logprob, entropy, agg

    def compute_expert_interpolation_noise_loss(
        self,
        batch: Dict[str, object],
        sample_all_steps: bool = True,
        generator: Optional[torch.Generator] = None,
        initial_noise: Optional[torch.Tensor] = None,
        update_ema: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """RAFE Expert Interpolation NLL loss (supports stage_norm [v3], global_norm [v4], and raw_nll [ablation]).

        Guarantees zero gradient flow into base_actor (DiTX / ObsEncoder) and Critic.
        """
        if self.noise_head is None:
            raise RuntimeError("compute_expert_interpolation_noise_loss requires a noise_head")
        end_step = (self.inference_steps - 1) if self.clean_final_step else self.inference_steps
        steps = list(range(self.learn_explore_noise_from, end_step))
        if not steps:
            raise ValueError("No learnable flow steps configured")
        if not sample_all_steps:
            idx = int(torch.randint(len(steps), (1,), generator=generator, device=self.device).item())
            steps = [steps[idx]]

        raw_action = batch["action"].to(device=self.device, dtype=self.dtype)
        expected = (raw_action.shape[0], self.horizon, self.action_dim)
        if tuple(raw_action.shape) != expected:
            raise ValueError(f"Expected expert action {expected}, got {tuple(raw_action.shape)}")

        with torch.no_grad():
            action = self.base_actor.normalizer["action"].normalize(raw_action).detach()
            vis_cond, cond_emb = self.encode_obs(batch["obs"], detach=True)
            if initial_noise is None:
                x0 = torch.randn(action.shape, device=self.device, dtype=self.dtype, generator=generator)
            else:
                x0 = initial_noise.to(device=self.device, dtype=self.dtype).detach()

        losses = []
        sigmas_all = []
        residuals_all = []
        rel_spreads = []
        metrics: Dict[str, float] = {}

        dt = 1.0 / self.inference_steps
        const_half_log_2pi = 0.5 * math.log(2.0 * math.pi)
        lower = max(self.sigma_min, self.min_sampling_denoising_std)
        upper = max(self.sigma_max, self.min_sampling_denoising_std)

        if self.rafe_loss_mode == "global_norm":
            # Two-pass joint cross-stage variance-conserving normalization:
            # Pass 1 gathers frozen-actor residuals across all K steps before updating the
            # single global EMA R^2 (and optional clamped-ratio EMA mu), preserving the natural
            # cross-stage residual profile while maintaining strict global budget conservation
            # and scale invariance under arbitrary residual drift c * e.
            cached_steps = []
            with torch.no_grad():
                for step in steps:
                    t = torch.full((action.shape[0],), step * dt, device=self.device, dtype=self.dtype)
                    xt = compute_expert_interpolation_state(x0, action, t)
                    target = compute_expert_interpolation_state(x0, action, t + dt)
                    # Audit Fix 4: apply identical intermediate/final clipping bounds to interpolation target as mean
                    if self.denoised_clip_value is not None:
                        target = target.clamp(-self.denoised_clip_value, self.denoised_clip_value)
                    if step == self.inference_steps - 1 and self.final_action_clip_value is not None:
                        target = target.clamp(-self.final_action_clip_value, self.final_action_clip_value)

                    vel = self._predict_velocity(self.base_actor, xt, t, vis_cond)
                    mean_pred = xt + vel * dt
                    if self.denoised_clip_value is not None:
                        mean_pred = mean_pred.clamp(-self.denoised_clip_value, self.denoised_clip_value)

                    residual = target.detach().float() - mean_pred.detach().float()
                    e_sq = residual.square()
                    batch_mse_step = float(e_sq.mean().item())
                    cached_steps.append((step, t, xt, residual, e_sq, batch_mse_step))

                global_batch_mse = sum(item[5] for item in cached_steps) / max(len(cached_steps), 1)
                prev_ema = self._rafe_global_mse_ema
                if prev_ema is None or not math.isfinite(prev_ema) or prev_ema <= 0.0:
                    running_global_mse = max(global_batch_mse, 1e-12)
                else:
                    running_global_mse = max(
                        self.rafe_ema_decay * prev_ema + (1.0 - self.rafe_ema_decay) * global_batch_mse,
                        1e-12,
                    )
                if update_ema:
                    self._rafe_global_mse_ema = running_global_mse

                r_sq_list = [
                    (item[4] / (running_global_mse + 1e-12)).clamp(min=0.0, max=self.rafe_ratio_sq_max)
                    for item in cached_steps
                ]
                if self.rafe_renorm_clamped_ratio:
                    global_batch_rsq_mean = sum(float(r.mean().item()) for r in r_sq_list) / max(len(r_sq_list), 1)
                    prev_rsq = self._rafe_global_rsq_ema
                    if prev_rsq is None or not math.isfinite(prev_rsq) or prev_rsq <= 0.0:
                        running_global_rsq = max(global_batch_rsq_mean, 1e-3)
                    else:
                        running_global_rsq = max(
                            self.rafe_ema_decay * prev_rsq + (1.0 - self.rafe_ema_decay) * global_batch_rsq_mean,
                            1e-3,
                        )
                    if update_ema:
                        self._rafe_global_rsq_ema = running_global_rsq
                    r_sq_list = [
                        (r / running_global_rsq).clamp(min=0.0, max=self.rafe_ratio_sq_max)
                        for r in r_sq_list
                    ]

            base_sigmas_all = []
            for (step, t, xt, residual, _e_sq, batch_mse_step), r_sq in zip(cached_steps, r_sq_list):
                sigma, _ = self.compute_sigma(
                    cond_emb=cond_emb,
                    time=t,
                    x=xt,
                    step=step,
                    learn_exploration_noise=True,
                )
                sigma_f = sigma.float()

                with torch.no_grad():
                    base_sigma = self.compute_base_sigma(
                        step, tuple(xt.shape), device=self.device, dtype=torch.float32
                    ).clamp(lower, upper)
                    target_var = base_sigma.square() * ((1.0 - self.rafe_alpha) * r_sq + self.rafe_alpha)

                nll = (
                    0.5 * target_var / (sigma_f.square() + 1e-12)
                    + torch.log(sigma_f.clamp_min(1e-12))
                    + const_half_log_2pi
                )
                losses.append(nll.mean())

                sig_d = sigma_f.detach()
                sigmas_all.append(sig_d)
                base_sigmas_all.append(base_sigma.detach())
                residuals_all.append(residual.detach())

                step_sig = float(sig_d.mean().item())
                step_base = float(base_sigma.mean().item())
                rel_sig = (sig_d / base_sigma.clamp_min(1e-12)).reshape(-1)
                q90 = float(torch.quantile(rel_sig, 0.90).item())
                q10 = float(torch.quantile(rel_sig, 0.10).clamp_min(1e-6).item())
                spread = q90 / q10
                rel_spreads.append(spread)

                metrics[f"noise_sigma_mean_by_step/{step}"] = step_sig
                metrics[f"noise_base_sigma_by_step/{step}"] = step_base
                metrics[f"noise_budget_ratio_by_step/{step}"] = step_sig / max(step_base, 1e-12)
                metrics[f"noise_rel_spread_p90_p10_by_step/{step}"] = spread
                metrics[f"noise_residual_mse_by_step/{step}"] = batch_mse_step
                metrics[f"noise_running_rms_by_step/{step}"] = math.sqrt(running_global_mse)

            loss = torch.stack(losses).mean()
            sig_cat = torch.stack(sigmas_all)
            base_cat = torch.stack(base_sigmas_all)
            res_cat = torch.stack(residuals_all)
            metrics.update(
                {
                    "noise_nll_loss": float(loss.detach().item()),
                    "noise_sigma_mean": float(sig_cat.mean().item()),
                    "noise_sigma_min": float(sig_cat.amin().item()),
                    "noise_sigma_max": float(sig_cat.amax().item()),
                    "noise_rel_spread_p90_p10_mean": float(sum(rel_spreads) / max(len(rel_spreads), 1)),
                    "noise_sigma_at_lower_bound_ratio": float((sig_cat <= lower * (1.0 + 1e-5)).float().mean().item()),
                    "noise_sigma_at_upper_bound_ratio": float((sig_cat >= upper * (1.0 - 1e-5)).float().mean().item()),
                    "noise_residual_mse": float(res_cat.square().mean().item()),
                    "noise_residual_abs_mean": float(res_cat.abs().mean().item()),
                    "noise_global_running_rms": math.sqrt(running_global_mse),
                    "noise_global_budget_ratio": float(sig_cat.mean().item()) / max(float(base_cat.mean().item()), 1e-12),
                }
            )
            if self.clean_final_step:
                last_k = self.inference_steps - 1
                metrics[f"noise_sigma_mean_by_step/{last_k}"] = 0.0
                metrics[f"noise_budget_ratio_by_step/{last_k}"] = 0.0
            return loss, metrics

        for step in steps:
            t = torch.full((action.shape[0],), step * dt, device=self.device, dtype=self.dtype)
            xt = compute_expert_interpolation_state(x0, action, t)
            target = compute_expert_interpolation_state(x0, action, t + dt)
            # Audit Fix 4: apply identical intermediate/final clipping bounds to interpolation target as mean
            if self.denoised_clip_value is not None:
                target = target.clamp(-self.denoised_clip_value, self.denoised_clip_value)
            if step == self.inference_steps - 1 and self.final_action_clip_value is not None:
                target = target.clamp(-self.final_action_clip_value, self.final_action_clip_value)

            mean, sigma, stats = self.gaussian_transition(
                xt,
                step,
                vis_cond=vis_cond,
                cond_emb=cond_emb,
                learn_exploration_noise=True,
                detach_mean=True,
            )
            residual = target.detach().float() - mean.detach().float()
            sigma_f = sigma.float()

            with torch.no_grad():
                base_sigma = self.compute_base_sigma(step, tuple(xt.shape), device=self.device, dtype=torch.float32).clamp(lower, upper)
                e_sq = residual.square()
                batch_mse = float(e_sq.mean().item())

                if self.rafe_loss_mode == "stage_norm":
                    prev_ema = self._rafe_stage_mse_ema[step]
                    if prev_ema is None or not math.isfinite(prev_ema) or prev_ema <= 0.0:
                        running_mse = max(batch_mse, 1e-12)
                    else:
                        running_mse = max(
                            self.rafe_ema_decay * prev_ema + (1.0 - self.rafe_ema_decay) * batch_mse,
                            1e-12,
                        )
                    if update_ema:
                        self._rafe_stage_mse_ema[step] = running_mse
                    r_sq = (e_sq / (running_mse + 1e-12)).clamp(min=0.0, max=self.rafe_ratio_sq_max)
                    if self.rafe_renorm_clamped_ratio:
                        # Preserve E[r_sq] ~ 1 under heavy-tailed residuals (e.g. binary gripper jumps)
                        # while remaining strictly scale-invariant to arbitrary residual drift c * e.
                        batch_rsq_mean = float(r_sq.mean().item())
                        prev_rsq = self._rafe_stage_rsq_ema[step]
                        if prev_rsq is None or not math.isfinite(prev_rsq) or prev_rsq <= 0.0:
                            running_rsq = max(batch_rsq_mean, 1e-3)
                        else:
                            running_rsq = max(
                                self.rafe_ema_decay * prev_rsq + (1.0 - self.rafe_ema_decay) * batch_rsq_mean,
                                1e-3,
                            )
                        if update_ema:
                            self._rafe_stage_rsq_ema[step] = running_rsq
                        r_sq = (r_sq / running_rsq).clamp(min=0.0, max=self.rafe_ratio_sq_max)
                    target_var = base_sigma.square() * ((1.0 - self.rafe_alpha) * r_sq + self.rafe_alpha)
                else:
                    # raw_nll ablation: unnormalized squared residual + sigma_floor^2
                    running_mse = max(batch_mse, 1e-12)
                    target_var = e_sq + (self.rafe_sigma_floor ** 2)

            nll = (
                0.5 * target_var / (sigma_f.square() + 1e-12)
                + torch.log(sigma_f.clamp_min(1e-12))
                + const_half_log_2pi
            )
            losses.append(nll.mean())

            sig_d = sigma_f.detach()
            sigmas_all.append(sig_d)
            residuals_all.append(residual.detach())

            step_sig = float(sig_d.mean().item())
            step_base = float(base_sigma.mean().item())
            rel_sig = (sig_d / base_sigma.clamp_min(1e-12)).reshape(-1)
            q90 = float(torch.quantile(rel_sig, 0.90).item())
            q10 = float(torch.quantile(rel_sig, 0.10).clamp_min(1e-6).item())
            spread = q90 / q10
            rel_spreads.append(spread)

            metrics[f"noise_sigma_mean_by_step/{step}"] = step_sig
            metrics[f"noise_base_sigma_by_step/{step}"] = step_base
            metrics[f"noise_budget_ratio_by_step/{step}"] = step_sig / max(step_base, 1e-12)
            metrics[f"noise_rel_spread_p90_p10_by_step/{step}"] = spread
            metrics[f"noise_residual_mse_by_step/{step}"] = batch_mse
            metrics[f"noise_running_rms_by_step/{step}"] = math.sqrt(running_mse)

        loss = torch.stack(losses).mean()
        sig_cat = torch.stack(sigmas_all)
        res_cat = torch.stack(residuals_all)
        metrics.update(
            {
                "noise_nll_loss": float(loss.detach().item()),
                "noise_sigma_mean": float(sig_cat.mean().item()),
                "noise_sigma_min": float(sig_cat.amin().item()),
                "noise_sigma_max": float(sig_cat.amax().item()),
                "noise_rel_spread_p90_p10_mean": float(sum(rel_spreads) / max(len(rel_spreads), 1)),
                "noise_sigma_at_lower_bound_ratio": float((sig_cat <= lower * (1.0 + 1e-5)).float().mean().item()),
                "noise_sigma_at_upper_bound_ratio": float((sig_cat >= upper * (1.0 - 1e-5)).float().mean().item()),
                "noise_residual_mse": float(res_cat.square().mean().item()),
                "noise_residual_abs_mean": float(res_cat.abs().mean().item()),
            }
        )
        if self.clean_final_step:
            last_k = self.inference_steps - 1
            metrics[f"noise_sigma_mean_by_step/{last_k}"] = 0.0
            metrics[f"noise_budget_ratio_by_step/{last_k}"] = 0.0
        return loss, metrics

    def compute_bc_anchor_loss(
        self,
        obs_dict: Dict[str, torch.Tensor],
        ref_actions: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """1-step velocity-field L2 anchor against frozen pretrained actor_ref.

        Anchors both instantaneous (dt=0, first half) and ODE-step (dt=1/K, second half)
        velocity fields in a single batched forward pass (identical across all 4 RL methods).
        """
        vis_cur, _ = self.encode_obs(obs_dict, actor=self.base_actor, detach=self.freeze_obs_encoder)
        with torch.no_grad():
            vis_ref, _ = self.encode_obs(obs_dict, actor=self.actor_ref, detach=True)
        B = vis_cur.shape[0]
        shape = (B, self.horizon, self.action_dim)

        t = torch.rand((B,), device=self.device, dtype=self.dtype, generator=generator)
        if ref_actions is not None:
            a_ref = ref_actions.detach().to(device=self.device, dtype=self.dtype)
            x0 = torch.randn(shape, device=self.device, dtype=self.dtype, generator=generator)
            t3 = t.view(B, 1, 1)
            xt = (1.0 - t3) * x0 + t3 * a_ref
        else:
            xt = torch.randn(shape, device=self.device, dtype=self.dtype, generator=generator)

        dt_vec = torch.zeros((B,), device=self.device, dtype=self.dtype)
        half = B // 2
        if half < B:
            dt_vec[half:] = 1.0 / float(self.inference_steps)

        target_t_cur = self.base_actor._compute_target_t(t, dt_vec)
        v_cur = self.base_actor.predict_velocity(xt, t, target_t_cur, vis_cur)
        with torch.no_grad():
            target_t_ref = self.actor_ref._compute_target_t(t, dt_vec)
            v_ref = self.actor_ref.predict_velocity(xt, t, target_t_ref, vis_ref)
        return F.mse_loss(v_cur.float(), v_ref.detach().float())

    def compute_actor_fm_loss(self, expert_batch: Dict[str, object]) -> torch.Tensor:
        """Optional Flow Matching auxiliary loss on D_E (for ReinFlow + FM Loss ablation)."""
        raw_actions = expert_batch["action"].to(device=self.device, dtype=self.dtype)
        nactions = self.base_actor.normalizer["action"].normalize(raw_actions)
        vis_cond, _ = self.encode_obs(expert_batch["obs"], detach=self.freeze_obs_encoder)
        B = nactions.shape[0]
        t = self.base_actor.sample_t(B, mode=self.base_actor.sample_t_mode_flow).to(dtype=self.dtype)
        target_t = self.base_actor._compute_target_t(t, torch.zeros_like(t))
        x0 = torch.randn_like(nactions)
        t3 = t.view(B, 1, 1)
        xt = (1.0 - t3) * x0 + t3 * nactions
        v_pred = self.base_actor.predict_velocity(xt, t, target_t, vis_cond)
        return F.mse_loss(v_pred, nactions - x0)

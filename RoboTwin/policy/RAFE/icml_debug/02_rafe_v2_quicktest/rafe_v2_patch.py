"""Non-invasive runtime patches for RAFE v2 experiments.

Original RAFE source files remain completely untouched. This module applies
three targeted algorithmic fixes at runtime inside the isolated entrypoint:
1. Flow-time scaling (t * time_scale, default 1000.0) before SinusoidalPosEmb
   inside ActionConditionedResidualNoiseHead._build_tokens so the TCN can
   cleanly resolve all K flow stages.
2. Variance-floored Gaussian NLL:
       0.5 * (residual^2 + sigma_floor^2) / sigma^2 + log(sigma) + 0.5*log(2*pi)
   providing a smooth interior stationary point sqrt(E[e^2] + sigma_floor^2)
   without hard-clamp gradient saturation when sigma_min < sigma_floor.
3. Allowing constant/cosine/linear base_sigma_schedule in _validate_noise_guidance,
   plus per-step calibration ratio logging (sigma_k / sqrt(MSE_k + sigma_floor^2)).
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def install_rafe_v2_patches(time_scale: float = 1000.0, sigma_floor: float = 0.008):
    from maniflow.model.rl import ppo_maniflow_pointcloud as ppo_mod
    from maniflow.workspace import train_reinflow_rl_robotwin2_workspace as ws_mod

    ActionConditionedResidualNoiseHead = ppo_mod.ActionConditionedResidualNoiseHead
    PPOManiFlowPointcloud = ppo_mod.PPOManiFlowPointcloud
    compute_expert_interpolation_state = ppo_mod.compute_expert_interpolation_state
    TrainWorkspace = ws_mod.TrainReinFlowRLRoboTwinWorkspace

    time_scale = float(time_scale)
    sigma_floor = float(sigma_floor)
    if time_scale <= 0.0:
        raise ValueError(f"noise_time_scale must be positive, got {time_scale}")
    if sigma_floor < 0.0:
        raise ValueError(f"sigma_floor must be nonnegative, got {sigma_floor}")

    # 1. Patch ActionConditionedResidualNoiseHead._build_tokens to scale flow time
    def _build_tokens_v2(
        self,
        cond_emb: torch.Tensor,
        time: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, horizon, action_dim = x.shape
        if horizon != self.action_horizon or action_dim != self.action_dim:
            raise ValueError(
                f"Expected x shape [B,{self.action_horizon},{self.action_dim}], got {tuple(x.shape)}"
            )
        cond_emb = cond_emb.to(device=x.device, dtype=x.dtype)
        time = time.reshape(batch_size).to(device=x.device, dtype=x.dtype)
        # Scale continuous flow time t in [0, 1] to DDPM-scale [0, time_scale]
        time_emb = self.time_embedding(time * time_scale).to(dtype=x.dtype)

        cond_token = self.cond_proj(cond_emb)[:, None, :].expand(batch_size, horizon, self.model_dim)
        time_token = self.time_proj(time_emb)[:, None, :].expand(batch_size, horizon, self.model_dim)
        z = cond_token + time_token
        if self.action_conditioned_noise:
            z = z + self.action_proj(x)
        if self.horizon_pos_emb is not None:
            z = z + self.horizon_pos_emb.to(device=x.device, dtype=x.dtype)
        return self.token_norm(z)

    ActionConditionedResidualNoiseHead._build_tokens = _build_tokens_v2

    # 2. Patch PPOManiFlowPointcloud.compute_expert_interpolation_noise_loss with sigma_floor
    def compute_expert_interpolation_noise_loss_v2(
        self,
        batch: Dict[str, torch.Tensor],
        sample_all_steps: bool = True,
        generator: Optional[torch.Generator] = None,
        initial_noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if (
            self.noise_head_type != "residual_schedule"
            or self.noise_backbone not in ("mlp", "tcn")
            or self.noise_output_mode != "full"
            or not self.action_conditioned_noise
        ):
            raise ValueError(
                "RAFE v2 expert interpolation requires action-conditioned MLP/TCN residual_schedule with full output"
            )
        steps = list(range(self.learn_explore_noise_from, self.inference_steps))
        if not steps:
            raise ValueError("Expert interpolation has no learnable Flow steps")
        if not sample_all_steps:
            choice = int(torch.randint(len(steps), (1,), generator=generator, device=self.device).item())
            steps = [steps[choice]]

        raw_action = batch["action"].to(device=self.device, dtype=self.dtype)
        expected_shape = (raw_action.shape[0], self.horizon, self.action_dim)
        if tuple(raw_action.shape) != expected_shape:
            raise ValueError(f"Expert action must be full raw chunk {expected_shape}, got {tuple(raw_action.shape)}")
        if any(
            value.shape[0] != raw_action.shape[0] or value.shape[1] < self.n_obs_steps
            for value in batch["obs"].values()
        ):
            raise ValueError("Expert observations must match action batch size and contain n_obs_steps")

        module_modes = [(module, module.training) for module in self.base_actor.modules()]
        self.base_actor.eval()
        try:
            with torch.no_grad():
                action = self.base_actor.normalizer["action"].normalize(raw_action).to(
                    device=self.device, dtype=self.dtype
                ).detach()
                vis_cond, cond_emb = self._encode_obs(batch["obs"])
                vis_cond, cond_emb = vis_cond.detach(), cond_emb.detach()
                x0 = (
                    torch.randn(action.shape, device=action.device, dtype=action.dtype, generator=generator)
                    if initial_noise is None
                    else initial_noise.to(device=action.device, dtype=action.dtype).detach()
                )
                if x0.shape != action.shape:
                    raise ValueError("Expert initial noise must match the complete action chunk")
                if not torch.isfinite(action).all() or not torch.isfinite(x0).all():
                    raise FloatingPointError("Expert normalized action or initial noise is NaN or Inf")

            losses, sigmas, residuals, saturation, below, above = [], [], [], [], [], []
            metrics: Dict[str, torch.Tensor] = {}
            dt = 1.0 / self.inference_steps
            floor_sq = sigma_floor ** 2
            const_half_log_2pi = 0.5 * math.log(2.0 * math.pi)
            lower = max(self.sigma_min, self.min_sampling_denoising_std)
            upper = max(self.sigma_max, self.min_sampling_denoising_std)

            for step in steps:
                t = torch.full((action.shape[0],), step * dt, device=action.device, dtype=action.dtype)
                xt = compute_expert_interpolation_state(x0, action, t)
                target = compute_expert_interpolation_state(x0, action, t + dt)
                mean, sigma, stats = self.gaussian_transition(
                    xt, step, vis_cond, cond_emb, learn_exploration_noise=True, detach_mean=True
                )
                residual = target.float() - mean.detach().float()
                sigma_f = sigma.float()
                # Variance-floored diagonal Gaussian NLL
                nll = 0.5 * (residual.square() + floor_sq) / (sigma_f.square() + 1e-12) + torch.log(sigma_f.clamp_min(1e-12)) + const_half_log_2pi
                losses.append(nll.mean())

                sigmas.append(sigma_f.detach())
                residuals.append(residual.detach())
                if self.residual_scale == 0:
                    fixed = self.compute_base_sigma(t, xt.float(), step=step).clamp(lower, upper)
                    possible_min = possible_max = fixed
                else:
                    possible_min = torch.full_like(sigma_f, lower)
                    possible_max = torch.full_like(sigma_f, upper)

                below.append((residual.abs() < possible_min).float().mean())
                above.append((residual.abs() > possible_max).float().mean())
                saturation.append((stats["clamp_ratio_min"] + stats["clamp_ratio_max"]).clamp(max=1).detach())

                step_sig = sigma_f.detach().mean()
                step_mse = residual.detach().square().mean()
                step_opt = torch.sqrt(step_mse + floor_sq).clamp(min=lower, max=upper)
                metrics[f"noise_sigma_mean_by_step/{step}"] = step_sig
                metrics[f"noise_residual_mse_by_step/{step}"] = step_mse
                metrics[f"noise_opt_sigma_by_step/{step}"] = step_opt
                metrics[f"noise_calib_ratio_by_step/{step}"] = step_sig / step_opt.clamp_min(1e-12)
                metrics[f"noise_sigma_representable_min_by_step/{step}"] = possible_min.detach().mean()
                metrics[f"noise_sigma_representable_max_by_step/{step}"] = possible_max.detach().mean()

            loss = torch.stack(losses).mean()
            sigma_values, residual_values = torch.stack(sigmas), torch.stack(residuals)
            metrics.update({
                "noise_nll_loss": loss.detach(),
                "noise_sigma_mean": sigma_values.mean(),
                "noise_sigma_min": sigma_values.amin(),
                "noise_sigma_max": sigma_values.amax(),
                "noise_sigma_floor": torch.tensor(sigma_floor, device=self.device),
                "noise_time_scale": torch.tensor(time_scale, device=self.device),
                "noise_sigma_at_lower_bound_ratio": (sigma_values <= lower * (1.0 + 1e-5)).float().mean(),
                "noise_sigma_at_upper_bound_ratio": (sigma_values >= upper * (1.0 - 1e-5)).float().mean(),
                "noise_residual_mse": residual_values.square().mean(),
                "noise_residual_abs_mean": residual_values.abs().mean(),
                "noise_residual_below_representable_ratio": torch.stack(below).mean(),
                "noise_residual_above_representable_ratio": torch.stack(above).mean(),
                "noise_sigma_clamp_saturation_ratio": torch.stack(saturation).mean(),
                "noise_supervised_flow_steps": torch.tensor(float(len(steps)), device=self.device),
            })
            return loss, metrics
        finally:
            for module, training in module_modes:
                module.training = training

    PPOManiFlowPointcloud.compute_expert_interpolation_noise_loss = compute_expert_interpolation_noise_loss_v2

    # 3. Allow constant/linear/cosine base_sigma_schedule in _validate_noise_guidance
    def _validate_noise_guidance_v2(self):
        guidance = self.noise_guidance
        if guidance.get("mode") != "expert_interpolation":
            raise ValueError("Unsupported enabled noise_guidance.mode; expected expert_interpolation")
        actor = self.cfg.rl.actor
        required = {
            "noise_conditioning_mode": "default",
            "noise_output_mode": "full",
            "noise_head_type": "residual_schedule",
            "freeze_obs_encoder": True,
            "noise_parameterization": "log_residual",
        }
        for key, value in required.items():
            if actor.get(key) != value:
                raise ValueError(f"RAFE v2 requires rl.actor.{key}={value!r}")
        if actor.get("base_sigma_schedule") not in ("constant", "linear", "cosine"):
            raise ValueError("RAFE v2 requires base_sigma_schedule in ('constant', 'linear', 'cosine')")
        if actor.get("noise_backbone") not in ("mlp", "tcn"):
            raise ValueError("RAFE v2 requires rl.actor.noise_backbone='mlp' or 'tcn'")
        for key in ("batch_size", "update_interval", "gradient_steps"):
            if int(guidance[key]) < 1:
                raise ValueError(f"noise_guidance.{key} must be positive")
        if int(guidance.get("initial_warmup_steps", 0)) < 0:
            raise ValueError("noise_guidance.initial_warmup_steps must be nonnegative")
        rate = float(guidance.learning_rate)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("noise_guidance.learning_rate must be finite and positive")
        if float(self.cfg.rl.ppo.ent_coef) != 0:
            raise ValueError("RAFE v2 requires rl.ppo.ent_coef=0")

    TrainWorkspace._validate_noise_guidance = _validate_noise_guidance_v2

    # 4. Wrap noise_nll_update to print live calibration summary in terminal
    orig_noise_nll_update = TrainWorkspace.noise_nll_update

    def noise_nll_update_v2(self, gradient_steps=None):
        out = orig_noise_nll_update(self, gradient_steps=gradient_steps)
        if out:
            s0 = out.get("noise_sigma_mean_by_step/0", float("nan"))
            s4 = out.get("noise_sigma_mean_by_step/4", float("nan"))
            s9 = out.get("noise_sigma_mean_by_step/9", float("nan"))
            c0 = out.get("noise_calib_ratio_by_step/0", float("nan"))
            c4 = out.get("noise_calib_ratio_by_step/4", float("nan"))
            c9 = out.get("noise_calib_ratio_by_step/9", float("nan"))
            nll = out.get("noise_nll_loss", float("nan"))
            sat = out.get("noise_sigma_at_lower_bound_ratio", 0.0) * 100.0
            dt_sec = out.get("noise_update_time", 0.0)
            print(
                f"[RAFE-v2 Noise] itr={self.itr} steps={self.noise_update_steps} ({dt_sec:.1f}s) | "
                f"nll={nll:.4f} sat_lo={sat:.1f}% | "
                f"sigma(s0/s4/s9)={s0:.4f}/{s4:.4f}/{s9:.4f} | "
                f"calib(s0/s4/s9)={c0:.2f}/{c4:.2f}/{c9:.2f}",
                flush=True,
            )
        return out

    TrainWorkspace.noise_nll_update = noise_nll_update_v2
    print(
        f"[RAFE-v2 Patch Installed] noise_time_scale={time_scale}, sigma_floor={sigma_floor}",
        flush=True,
    )

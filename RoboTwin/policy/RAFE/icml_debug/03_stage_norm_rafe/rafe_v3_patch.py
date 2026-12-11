"""Non-invasive runtime patches for Stage-Normalized RAFE (v3).

Original RAFE source files remain completely untouched.
"""

import math
from typing import Dict, Optional, Tuple
import numpy as np
import torch


def install_rafe_v3_patches(
    time_scale: float = 1000.0,
    alpha: float = 0.25,
    ema_decay: float = 0.90,
    ratio_sq_max: float = 9.0,
):
    from maniflow.model.rl import ppo_maniflow_pointcloud as ppo_mod
    from maniflow.workspace import train_reinflow_rl_robotwin2_workspace as ws_mod

    ActionConditionedResidualNoiseHead = ppo_mod.ActionConditionedResidualNoiseHead
    PPOManiFlowPointcloud = ppo_mod.PPOManiFlowPointcloud
    compute_expert_interpolation_state = ppo_mod.compute_expert_interpolation_state
    TrainWorkspace = ws_mod.TrainReinFlowRLRoboTwinWorkspace

    time_scale = float(time_scale)
    alpha = float(alpha)
    ema_decay = float(ema_decay)
    ratio_sq_max = float(ratio_sq_max)
    if time_scale <= 0.0:
        raise ValueError(f"noise_time_scale must be positive, got {time_scale}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if not (0.0 <= ema_decay < 1.0):
        raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
    if ratio_sq_max <= 1.0:
        raise ValueError(f"ratio_sq_max must be > 1, got {ratio_sq_max}")

    def _build_tokens_v3(self, cond_emb: torch.Tensor, time: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        batch_size, horizon, action_dim = x.shape
        if horizon != self.action_horizon or action_dim != self.action_dim:
            raise ValueError(f"Expected x shape [B,{self.action_horizon},{self.action_dim}], got {tuple(x.shape)}")
        cond_emb = cond_emb.to(device=x.device, dtype=x.dtype)
        time = time.reshape(batch_size).to(device=x.device, dtype=x.dtype)
        time_emb = self.time_embedding(time * time_scale).to(dtype=x.dtype)
        cond_token = self.cond_proj(cond_emb)[:, None, :].expand(batch_size, horizon, self.model_dim)
        time_token = self.time_proj(time_emb)[:, None, :].expand(batch_size, horizon, self.model_dim)
        z = cond_token + time_token
        if self.action_conditioned_noise:
            z = z + self.action_proj(x)
        if self.horizon_pos_emb is not None:
            z = z + self.horizon_pos_emb.to(device=x.device, dtype=x.dtype)
        return self.token_norm(z)

    ActionConditionedResidualNoiseHead._build_tokens = _build_tokens_v3

    def compute_expert_interpolation_noise_loss_v3(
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
            raise ValueError("RAFE v3 requires action-conditioned MLP/TCN residual_schedule with full output")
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
        if any(value.shape[0] != raw_action.shape[0] or value.shape[1] < self.n_obs_steps for value in batch["obs"].values()):
            raise ValueError("Expert observations must match action batch size and contain n_obs_steps")

        if not hasattr(self, "_rafe_v3_stage_mse_ema"):
            self._rafe_v3_stage_mse_ema = [None] * self.inference_steps

        module_modes = [(module, module.training) for module in self.base_actor.modules()]
        self.base_actor.eval()
        try:
            with torch.no_grad():
                action = self.base_actor.normalizer["action"].normalize(raw_action).to(device=self.device, dtype=self.dtype).detach()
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

            losses, sigmas, residuals, saturation, below, above, rel_spreads = [], [], [], [], [], [], []
            metrics: Dict[str, torch.Tensor] = {}
            dt = 1.0 / self.inference_steps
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

                with torch.no_grad():
                    base_sigma = self.compute_base_sigma(t, xt.float(), step=step).clamp(lower, upper)
                    e_sq = residual.square()
                    batch_mse = float(e_sq.mean().item())
                    prev_ema = self._rafe_v3_stage_mse_ema[step]
                    if prev_ema is None or not math.isfinite(prev_ema) or prev_ema <= 0.0:
                        running_mse = max(batch_mse, 1e-12)
                    else:
                        running_mse = max(ema_decay * prev_ema + (1.0 - ema_decay) * batch_mse, 1e-12)
                    self._rafe_v3_stage_mse_ema[step] = running_mse
                    r_sq = (e_sq / running_mse).clamp(min=0.0, max=ratio_sq_max)
                    target_var = base_sigma.square() * ((1.0 - alpha) * r_sq + alpha)

                nll = 0.5 * target_var / (sigma_f.square() + 1e-12) + torch.log(sigma_f.clamp_min(1e-12)) + const_half_log_2pi
                losses.append(nll.mean())

                sigmas.append(sigma_f.detach())
                residuals.append(residual.detach())
                possible_min = torch.full_like(sigma_f, lower)
                possible_max = torch.full_like(sigma_f, upper)
                below.append((residual.abs() < possible_min).float().mean())
                above.append((residual.abs() > possible_max).float().mean())
                saturation.append((stats["clamp_ratio_min"] + stats["clamp_ratio_max"]).clamp(max=1).detach())

                step_sig = sigma_f.detach().mean()
                step_base = base_sigma.mean()
                step_opt = torch.sqrt(target_var.mean()).clamp(min=lower, max=upper)
                rel_sig = (sigma_f.detach() / base_sigma.clamp_min(1e-12)).reshape(-1)
                spread = torch.quantile(rel_sig, 0.90) / torch.quantile(rel_sig, 0.10).clamp_min(1e-6)
                rel_spreads.append(spread)

                metrics[f"noise_sigma_mean_by_step/{step}"] = step_sig
                metrics[f"noise_base_sigma_by_step/{step}"] = step_base
                metrics[f"noise_budget_ratio_by_step/{step}"] = step_sig / step_base.clamp_min(1e-12)
                metrics[f"noise_calib_ratio_by_step/{step}"] = step_sig / step_opt.clamp_min(1e-12)
                metrics[f"noise_rel_spread_p90_p10_by_step/{step}"] = spread
                metrics[f"noise_residual_mse_by_step/{step}"] = e_sq.mean()
                metrics[f"noise_running_rms_by_step/{step}"] = torch.tensor(math.sqrt(running_mse), device=self.device)
                metrics[f"noise_sigma_representable_min_by_step/{step}"] = possible_min.mean()
                metrics[f"noise_sigma_representable_max_by_step/{step}"] = possible_max.mean()

            loss = torch.stack(losses).mean()
            sigma_values, residual_values = torch.stack(sigmas), torch.stack(residuals)
            metrics.update({
                "noise_nll_loss": loss.detach(),
                "noise_sigma_mean": sigma_values.mean(),
                "noise_sigma_min": sigma_values.amin(),
                "noise_sigma_max": sigma_values.amax(),
                "noise_rel_spread_p90_p10_mean": torch.stack(rel_spreads).mean(),
                "noise_v3_alpha": torch.tensor(alpha, device=self.device),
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

    PPOManiFlowPointcloud.compute_expert_interpolation_noise_loss = compute_expert_interpolation_noise_loss_v3

    def _validate_noise_guidance_v3(self):
        guidance = self.noise_guidance
        if guidance.get("mode") != "expert_interpolation":
            raise ValueError("Unsupported enabled noise_guidance.mode; expected expert_interpolation")
        actor = self.cfg.rl.actor
        for key, value in {
            "noise_conditioning_mode": "default", "noise_output_mode": "full",
            "noise_head_type": "residual_schedule", "freeze_obs_encoder": True,
            "noise_parameterization": "log_residual",
        }.items():
            if actor.get(key) != value:
                raise ValueError(f"RAFE v3 requires rl.actor.{key}={value!r}")
        if actor.get("base_sigma_schedule") not in ("linear", "cosine", "constant"):
            raise ValueError("RAFE v3 requires base_sigma_schedule in ('linear', 'cosine', 'constant')")
        if actor.get("noise_backbone") not in ("mlp", "tcn"):
            raise ValueError("RAFE v3 requires rl.actor.noise_backbone='mlp' or 'tcn'")
        for key in ("batch_size", "update_interval", "gradient_steps"):
            if int(guidance[key]) < 1:
                raise ValueError(f"noise_guidance.{key} must be positive")
        if int(guidance.get("initial_warmup_steps", 0)) < 0:
            raise ValueError("noise_guidance.initial_warmup_steps must be nonnegative")
        rate = float(guidance.learning_rate)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("noise_guidance.learning_rate must be finite and positive")
        if float(self.cfg.rl.ppo.ent_coef) != 0:
            raise ValueError("RAFE v3 requires rl.ppo.ent_coef=0")

    TrainWorkspace._validate_noise_guidance = _validate_noise_guidance_v3

    orig_noise_nll_update = TrainWorkspace.noise_nll_update

    def noise_nll_update_v3(self, gradient_steps=None):
        out = orig_noise_nll_update(self, gradient_steps=gradient_steps)
        if out:
            s0 = out.get("noise_sigma_mean_by_step/0", float("nan"))
            s4 = out.get("noise_sigma_mean_by_step/4", float("nan"))
            s9 = out.get("noise_sigma_mean_by_step/9", float("nan"))
            b0 = out.get("noise_budget_ratio_by_step/0", float("nan"))
            b4 = out.get("noise_budget_ratio_by_step/4", float("nan"))
            b9 = out.get("noise_budget_ratio_by_step/9", float("nan"))
            spr = out.get("noise_rel_spread_p90_p10_mean", float("nan"))
            slo = out.get("noise_sigma_at_lower_bound_ratio", 0.0) * 100.0
            shi = out.get("noise_sigma_at_upper_bound_ratio", 0.0) * 100.0
            dt_sec = out.get("noise_update_time", 0.0)
            print(
                f"[RAFE-v3 StageNorm] itr={self.itr} steps={self.noise_update_steps} ({dt_sec:.1f}s) | "
                f"sigma(s0/s4/s9)={s0:.4f}/{s4:.4f}/{s9:.4f} | "
                f"budget(s0/s4/s9)={b0:.2f}/{b4:.2f}/{b9:.2f} | "
                f"spread(p90/p10)={spr:.2f}x | sat(lo/hi)={slo:.1f}%/{shi:.1f}%",
                flush=True,
            )
        return out

    TrainWorkspace.noise_nll_update = noise_nll_update_v3
    print(f"[RAFE-v3 Patch Installed] time_scale={time_scale}, alpha={alpha}, ema_decay={ema_decay}, ratio_sq_max={ratio_sq_max}", flush=True)

"""FPO++ online RL baseline on ManiFlowPolicy.

Faithfully adapted from /home/ljj/code/Robotwin2/RoboTwin/policy/FPOpp/fpopp/{loss,actor}.py:
- Per-sample Conditional Flow Matching (CFM) ratio retaining MC axis N
- Modified Huber velocity error
- Straight-through log-ratio cap + asymmetric trust-region clipped surrogate
- Unified Audit Fix 2 (dropout disabled) and Audit Fix 4 (identical clip bounds)
"""

import copy
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.maniflow_policy import ManiFlowPolicy
from .ppo_actor import disable_all_dropout


def modified_huber(error: torch.Tensor, delta: float = 0.5) -> torch.Tensor:
    if delta <= 0:
        raise ValueError("Huber delta must be positive")
    absolute = error.abs()
    return torch.where(absolute <= delta, error.square(), 2.0 * delta * absolute - delta ** 2)


def ste_clamp(value: torch.Tensor, minimum: Optional[float] = None, maximum: Optional[float] = None) -> torch.Tensor:
    return value + (value.clamp(min=minimum, max=maximum) - value).detach()


def fpopp_surrogate_loss(
    old_loss: torch.Tensor,
    current_loss: torch.Tensor,
    mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_coef: float = 0.01,
    old_loss_cap: Optional[float] = 4.0,
    logratio_cap: Optional[float] = 5.0,
    average_chunk: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Inputs [B,N,H], [B,N,H], [B,H], [B]; ratios retain MC axis N."""
    if old_loss.shape != current_loss.shape or current_loss.ndim != 3:
        raise ValueError(f"CFM losses must match [B,N,H], got {tuple(old_loss.shape)} and {tuple(current_loss.shape)}")
    if mask.shape != (current_loss.shape[0], current_loss.shape[2]):
        raise ValueError(f"Execution mask must have shape [B,H], got {tuple(mask.shape)}")
    if advantages.shape != (current_loss.shape[0],):
        raise ValueError(f"Advantages must have shape [B], got {tuple(advantages.shape)}")
    if not (0.0 < clip_coef < 1.0):
        raise ValueError(f"clip_coef must be in (0, 1), got {clip_coef}")

    old = old_loss.detach().float()
    current = current_loss.float()
    if old_loss_cap is not None:
        old = old.clamp(max=float(old_loss_cap))

    weights = mask.detach().float().unsqueeze(1)  # [B, 1, H]
    old_s = (old * weights).sum(dim=-1)          # [B, N]
    cur_s = (current * weights).sum(dim=-1)      # [B, N]
    if average_chunk:
        denom = weights.sum(dim=-1).clamp_min(1.0)
        old_s, cur_s = old_s / denom, cur_s / denom

    raw_logratio = old_s - cur_s
    logratio = ste_clamp(raw_logratio, -float(logratio_cap), float(logratio_cap)) if logratio_cap is not None else raw_logratio
    ratio = logratio.exp()
    adv = advantages.detach().float().unsqueeze(1)  # [B, 1]

    # Asymmetric trust region (PPO clipped surrogate retaining MC axis N)
    losses = torch.maximum(-adv * ratio, -adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef))
    valid = mask.sum(dim=-1) > 0
    loss = losses[valid].mean() if valid.any() else current.sum() * 0.0

    with torch.no_grad():
        if valid.any():
            r_v = ratio[valid]
            ratio_mean = r_v.mean()
            clip_frac = ((r_v - 1.0).abs() > clip_coef).float().mean()
            approx_kl = ((r_v - 1.0) - logratio[valid]).mean()
        else:
            ratio_mean = ratio.new_tensor(1.0)
            clip_frac = ratio.new_tensor(0.0)
            approx_kl = ratio.new_tensor(0.0)

    metrics = {
        "actor_loss": loss.detach(),
        "ratio_mean": ratio_mean,
        "clip_fraction": clip_frac,
        "approx_kl": approx_kl,
        "raw_logratio_abs": raw_logratio.abs().mean().detach(),
        "old_cfm_mean": old_loss.detach().float().mean(),
        "current_cfm_mean": current_loss.detach().float().mean(),
    }
    return loss, metrics


def execution_mask(executed_steps: torch.Tensor, horizon: int) -> torch.Tensor:
    """Build [B, H] float mask marking executed actions [0 .. executed_steps-1]."""
    executed_steps = executed_steps.long()
    positions = torch.arange(int(horizon), device=executed_steps.device)[None, :]
    return (positions < executed_steps[:, None]).float()


class FPOppActor(nn.Module):
    """FPO++ actor adapter around the shared ManiFlowPolicy."""

    def __init__(
        self,
        base_actor: ManiFlowPolicy,
        inference_steps: Optional[int] = None,
        freeze_obs_encoder: bool = True,
        denoised_clip_value: float = 3.0,
        final_action_clip_value: float = 1.0,
        huber_delta: float = 0.5,
    ):
        super().__init__()
        self.base_actor = base_actor
        self.inference_steps = int(inference_steps or base_actor.num_inference_steps)
        self.horizon = int(base_actor.horizon)
        self.action_dim = int(base_actor.action_dim)
        self.n_action_steps = int(base_actor.n_action_steps)
        self.freeze_obs_encoder = bool(freeze_obs_encoder)
        self.huber_delta = float(huber_delta)

        # Audit Fix 4: unify clipping bounds onto base_actor
        self.denoised_clip_value = float(denoised_clip_value) if denoised_clip_value is not None else None
        self.final_action_clip_value = float(final_action_clip_value) if final_action_clip_value is not None else None
        self.base_actor.denoised_clip_value = self.denoised_clip_value
        self.base_actor.final_action_clip_value = self.final_action_clip_value

        # Audit Fix 2: deterministically disable dropout
        disable_all_dropout(self.base_actor)
        self.base_actor.normalizer.requires_grad_(False)
        if self.freeze_obs_encoder:
            self.base_actor.obs_encoder.requires_grad_(False)
            self.base_actor.obs_encoder.eval()

        self.actor_ref = copy.deepcopy(self.base_actor)
        disable_all_dropout(self.actor_ref)
        self.actor_ref.requires_grad_(False)
        self.actor_ref.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.actor_ref.eval()
        if self.freeze_obs_encoder:
            self.base_actor.obs_encoder.eval()
        disable_all_dropout(self.base_actor)
        return self

    @property
    def device(self) -> torch.device:
        return self.base_actor.device

    @property
    def dtype(self) -> torch.dtype:
        return self.base_actor.dtype

    def actor_trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.base_actor.parameters() if p.requires_grad]

    def encode_obs(self, obs_dict: Dict[str, torch.Tensor], detach: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        if detach or self.freeze_obs_encoder:
            with torch.no_grad():
                vis_cond, cond_emb = self.base_actor.encode_obs(obs_dict)
            return vis_cond.detach(), cond_emb.detach()
        return self.base_actor.encode_obs(obs_dict)

    def velocity(self, x: torch.Tensor, time: torch.Tensor, vis_cond: torch.Tensor, dt: float = 0.0) -> torch.Tensor:
        dt_tensor = torch.full_like(time, float(dt))
        target_t = self.base_actor._compute_target_t(time, dt_tensor)
        return self.base_actor.predict_velocity(x, time, target_t, vis_cond)

    @torch.no_grad()
    def sample(
        self,
        obs_dict: Dict[str, torch.Tensor],
        generator: Optional[torch.Generator] = None,
        zero_latent: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Sample ODE trajectory from N(0, I) latent for FPO++ exploration."""
        vis_cond, cond_emb = self.encode_obs(obs_dict, detach=True)
        B = vis_cond.shape[0]
        shape = (B, self.horizon, self.action_dim)
        if zero_latent:
            x = torch.zeros(shape, device=self.device, dtype=self.dtype)
        else:
            x = torch.randn(shape, device=self.device, dtype=self.dtype, generator=generator)

        dt = 1.0 / self.inference_steps
        for step in range(self.inference_steps):
            t = torch.full((B,), step * dt, device=self.device, dtype=self.dtype)
            x = x + self.velocity(x, t, vis_cond, dt=dt) * dt
            if self.denoised_clip_value is not None:
                x = x.clamp(-self.denoised_clip_value, self.denoised_clip_value)

        before_clip = x
        if self.final_action_clip_value is not None:
            x = x.clamp(-self.final_action_clip_value, self.final_action_clip_value)
        clip_frac = float((x != before_clip).float().mean().item())

        action_pred = self.base_actor.normalizer["action"].unnormalize(x)
        action_exec = action_pred[:, : self.n_action_steps]
        return action_exec, x.detach(), vis_cond, cond_emb, clip_frac

    def draw_cfm(
        self,
        norm_actions: torch.Tensor,
        mc_samples: int,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, Da = norm_actions.shape
        t = torch.rand((B, int(mc_samples), 1, 1), device=self.device, dtype=self.dtype, generator=generator)
        noise = torch.randn((B, int(mc_samples), H, Da), device=self.device, dtype=self.dtype, generator=generator)
        return t, noise

    def cfm_losses(
        self,
        vis_cond: torch.Tensor,
        norm_actions: torch.Tensor,
        time: torch.Tensor,
        noise: torch.Tensor,
        mc_batch_size: Optional[int] = None,
        detach_vis_cond: Optional[bool] = None,
    ) -> torch.Tensor:
        """Compute per-sample per-horizon modified-Huber CFM losses [B, N, H]."""
        B, N, H, Da = noise.shape
        step_n = int(mc_batch_size) if (mc_batch_size is not None and mc_batch_size < N) else N
        chunks = []
        target = norm_actions.detach()[:, None]  # [B, 1, H, Da]
        if detach_vis_cond is None:
            detach_vis_cond = self.freeze_obs_encoder
        vis_base = vis_cond.detach() if detach_vis_cond else vis_cond

        for start in range(0, N, step_n):
            end = min(start + step_n, N)
            n_sub = end - start
            t_sub = time[:, start:end].detach()       # [B, n_sub, 1, 1]
            eps_sub = noise[:, start:end].detach()    # [B, n_sub, H, Da]
            xt = (1.0 - t_sub) * eps_sub + t_sub * target
            v_target = target - eps_sub
            vis_rep = vis_base.repeat_interleave(n_sub, dim=0)
            v_pred = self.velocity(
                xt.reshape(B * n_sub, H, Da),
                t_sub.reshape(B * n_sub),
                vis_rep,
                dt=0.0,
            )
            err = v_pred.float().reshape(B, n_sub, H, Da) - v_target.float()
            chunks.append(modified_huber(err, self.huber_delta).mean(dim=-1))  # [B, n_sub, H]

        return torch.cat(chunks, dim=1)

    def compute_bc_anchor_loss(
        self,
        obs_dict: Dict[str, torch.Tensor],
        ref_actions: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """1-step velocity-field L2 anchor against frozen pretrained actor_ref.

        Identical formula to PPOFlowActor.compute_bc_anchor_loss (half dt=0, half dt=1/K).
        """
        vis_cur, _ = self.encode_obs(obs_dict, detach=self.freeze_obs_encoder)
        with torch.no_grad():
            vis_ref, _ = self.actor_ref.encode_obs(obs_dict)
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
        raw_actions = expert_batch["action"].to(device=self.device, dtype=self.dtype)
        nactions = self.base_actor.normalizer["action"].normalize(raw_actions)
        vis_cond, _ = self.encode_obs(expert_batch["obs"], detach=self.freeze_obs_encoder)
        B = nactions.shape[0]
        t = self.base_actor.sample_t(B, mode=self.base_actor.sample_t_mode_flow).to(dtype=self.dtype)
        x0 = torch.randn_like(nactions)
        t3 = t.view(B, 1, 1)
        xt = (1.0 - t3) * x0 + t3 * nactions
        v_pred = self.velocity(xt, t, vis_cond, dt=0.0)
        return F.mse_loss(v_pred, nactions - x0)

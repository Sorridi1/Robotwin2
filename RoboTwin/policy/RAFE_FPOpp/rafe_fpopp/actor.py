"""ManiFlow ODE/RAFE sampling, per-MC CFM losses, and 1-step velocity-field BC anchor."""

import torch
from torch import nn
import torch.nn.functional as F

from .loss import modified_huber


class RAFEFPOActor(nn.Module):
    def __init__(
        self,
        policy,
        seed=0,
        inference_steps=None,
        final_action_clip=None,
        intermediate_clip=None,
        huber_delta=0.5,
    ):
        super().__init__()
        self.policy = policy
        if getattr(policy, "language_conditioned", False):
            raise ValueError("This adapter supports point-cloud/proprioception checkpoints without language conditioning")
        if getattr(policy, "plan_output_mode", "flow") != "flow":
            raise ValueError("RAFE-FPO++ requires a flow policy, not a plan-only diagnostic checkpoint")
        self.inference_steps = int(inference_steps or policy.num_inference_steps)
        if self.inference_steps < 1:
            raise ValueError("inference_steps must be positive")
        for value in (final_action_clip, intermediate_clip):
            if value is not None and value <= 0:
                raise ValueError("Action clip bounds must be positive or null")
        self.final_action_clip = final_action_clip
        self.intermediate_clip = intermediate_clip
        self.huber_delta = float(huber_delta)
        policy.normalizer.requires_grad_(False)
        policy.obs_encoder.requires_grad_(False)
        if getattr(policy, "plan_predictor", None) is not None:
            policy.plan_predictor.requires_grad_(False)
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.eval()

    @property
    def device(self):
        return next(self.policy.model.parameters()).device

    @property
    def window(self):
        start = int(self.policy.n_obs_steps) - 1
        end = min(start + int(self.policy.n_action_steps), int(self.policy.horizon))
        if start < 0 or end <= start:
            raise ValueError("Checkpoint has an empty action window")
        return start, end

    def trainable_parameters(self):
        return (p for p in self.policy.model.parameters() if p.requires_grad)

    @torch.no_grad()
    def encode(self, observations):
        obs = {key: value.to(device=self.device, dtype=torch.float32) for key, value in observations.items()}
        normalized = self.policy.normalizer.normalize(obs)
        if not self.policy.use_pc_color:
            normalized["point_cloud"] = normalized["point_cloud"][..., :3]
        batch = normalized["agent_pos"].shape[0]
        count = int(self.policy.n_obs_steps)
        inputs = {key: value[:, :count].reshape(-1, *value.shape[2:]) for key, value in normalized.items()}
        features = self.policy.obs_encoder(inputs).reshape(batch, -1, self.policy.obs_feature_dim)
        plan = None
        if getattr(self.policy, "action_plan_enabled", False):
            plan = self.policy.predict_action_plan(features, detach_visual=True).detach()
        return features.detach(), plan

    def velocity(self, x, time, features, plan=None, dt=0.0):
        if torch.is_tensor(dt):
            dt_t = dt.to(device=time.device, dtype=time.dtype)
            target = time + dt_t if self.policy.sample_target_t_mode == "absolute" else dt_t
        else:
            target = time + dt if self.policy.sample_target_t_mode == "absolute" else torch.full_like(time, dt)
        return self.policy.model(
            sample=x,
            timestep=time,
            target_t=target,
            vis_cond=features,
            plan_cond=plan,
        )

    @torch.no_grad()
    def sample(self, features, plan=None, zero_latent=False, rafe_explorer=None):
        """Sample action chunk via ODE (rafe_explorer=None) or RAFE-guided SDE rollout.

        When rafe_explorer is provided, geometry-aligned Gaussian exploration noise is
        injected ONLY inside the executed action window [start:end], keeping unexecuted
        frames deterministic and x0 ~ N(0, I) consistent with deployment.
        """
        shape = (features.shape[0], self.policy.horizon, self.policy.action_dim)
        x = (
            torch.zeros(shape, device=self.device, dtype=torch.float32)
            if zero_latent
            else torch.randn(shape, device=self.device, dtype=torch.float32, generator=self.rng)
        )
        start, end = self.window
        cond_emb = features.mean(dim=1).detach().float() if rafe_explorer is not None else None
        dt = 1.0 / float(self.inference_steps)

        for step in range(self.inference_steps):
            time = torch.full((shape[0],), step * dt, device=self.device, dtype=torch.float32)
            mean = x + self.velocity(x, time, features, plan, dt=dt).float() * dt
            if self.intermediate_clip is not None:
                mean = mean.clamp(-self.intermediate_clip, self.intermediate_clip)
            if rafe_explorer is not None and step >= rafe_explorer.learn_explore_noise_from:
                sigma, _ = rafe_explorer.compute_sigma(
                    cond_emb=cond_emb,
                    time=time,
                    x=x,
                    step=step,
                    learn_exploration_noise=False,
                )
                eps = torch.randn(
                    (shape[0], end - start, shape[2]),
                    device=self.device,
                    dtype=torch.float32,
                    generator=self.rng,
                )
                x_exec = mean[:, start:end, :] + sigma[:, start:end, :] * eps
                if start == 0 and end == shape[1]:
                    x = x_exec
                else:
                    x = mean.clone()
                    x[:, start:end, :] = x_exec
            else:
                x = mean

        before_clip = x
        if self.final_action_clip is not None:
            x = x.clamp(-self.final_action_clip, self.final_action_clip)
        clip_fraction = (x != before_clip).float().mean().item()
        action_pred = self.policy.normalizer["action"].unnormalize(x)
        return action_pred[:, start:end], x.detach(), clip_fraction

    def draw_cfm(self, actions, samples):
        if samples < 1:
            raise ValueError("MC samples must be positive")
        batch, horizon, dimension = actions.shape
        time = torch.rand((batch, samples, 1, 1), device=self.device, generator=self.rng)
        noise = torch.randn((batch, samples, horizon, dimension), device=self.device, generator=self.rng)
        return time, noise

    def cfm_losses(self, features, plan, actions, time, noise):
        """Return [B,N,H]. Features/plan/target/random variables stay fixed."""
        batch, samples, horizon, dimension = noise.shape
        if actions.shape != (batch, horizon, dimension) or time.shape != (batch, samples, 1, 1):
            raise ValueError("CFM inputs do not have matching B,N,H,D dimensions")
        target = actions.detach()[:, None]
        noise, time = noise.detach(), time.detach()
        xt = (1.0 - time) * noise + time * target
        velocity_target = target - noise
        repeated = features.detach().repeat_interleave(samples, dim=0)
        repeated_plan = plan.detach().repeat_interleave(samples, dim=0) if plan is not None else None
        velocity = self.velocity(
            xt.reshape(-1, horizon, dimension),
            time.reshape(-1),
            repeated,
            repeated_plan,
            dt=0.0,
        )
        error = velocity.float().reshape(batch, samples, horizon, dimension) - velocity_target.float()
        return modified_huber(error, self.huber_delta).mean(-1)

    def bc_anchor_loss(self, features, plan, ref_actions, actor_ref_model, generator=None):
        """Unified 1-step velocity-field L2 anchor against frozen pretrained actor_ref_model.

        First half of micro-batch anchors instantaneous velocity (dt=0.0);
        second half anchors ODE-step velocity (dt=1/K). Evaluated in FP32 MSE.
        """
        batch, horizon, dimension = ref_actions.shape
        gen = self.rng if generator is None else generator
        time = torch.rand((batch,), device=self.device, dtype=torch.float32, generator=gen)
        x0 = torch.randn((batch, horizon, dimension), device=self.device, dtype=torch.float32, generator=gen)
        t3 = time.view(batch, 1, 1)
        xt = (1.0 - t3) * x0 + t3 * ref_actions.detach().float()

        dt_vec = torch.zeros((batch,), device=self.device, dtype=torch.float32)
        half = batch // 2
        if half < batch:
            dt_vec[half:] = 1.0 / float(self.inference_steps)
        target_t = time + dt_vec if self.policy.sample_target_t_mode == "absolute" else dt_vec

        vis = features.detach()
        pln = plan.detach() if plan is not None else None
        v_cur = self.policy.model(sample=xt, timestep=time, target_t=target_t, vis_cond=vis, plan_cond=pln)
        with torch.no_grad():
            v_ref = actor_ref_model(sample=xt, timestep=time, target_t=target_t, vis_cond=vis, plan_cond=pln)
        return F.mse_loss(v_cur.float(), v_ref.detach().float())


def execution_mask(actor, executed):
    start, end = actor.window
    executed = torch.as_tensor(executed, device=actor.device, dtype=torch.long)
    if (executed < 0).any() or (executed > end - start).any():
        raise ValueError("Reported executed actions exceed the sampled window")
    positions = torch.arange(actor.policy.horizon, device=actor.device)[None]
    return ((positions >= start) & (positions < start + executed[:, None])).float()

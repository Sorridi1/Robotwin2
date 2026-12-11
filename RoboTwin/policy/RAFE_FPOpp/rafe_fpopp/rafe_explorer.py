"""Stage-Normalized Winsorized Variance-Conserving RAFE Explorer + Expert Zarr Loader."""

from contextlib import contextmanager, nullcontext
import copy
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .noise_head import ActionConditionedResidualNoiseHead


def compute_expert_interpolation_state(
    x0: torch.Tensor,
    action: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    """Straight-line Flow Matching interpolation X_t = (1 - t) * X_0 + t * A_expert."""
    if x0.shape != action.shape or x0.ndim != 3:
        raise ValueError(
            f"Expected matching x0/action [B,H,Da], got {tuple(x0.shape)} and {tuple(action.shape)}"
        )
    t = time.reshape(x0.shape[0], 1, 1).to(device=x0.device, dtype=x0.dtype)
    return (1.0 - t) * x0 + t * action.to(device=x0.device, dtype=x0.dtype)


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class ExpertZarrIterator:
    """Deterministic, resumable DataLoader over RoboTwin ManiFlow Zarr demonstrations."""

    def __init__(
        self,
        zarr_path: str,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        action_dim: int,
        batch_size: int = 16,
        seed: int = 0,
        val_ratio: float = 0.01,
        use_pc_color: bool = True,
        pointcloud_color_aug_cfg: Optional[dict] = None,
        task_name: Optional[str] = None,
    ):
        from maniflow.dataset.robotwin_dataset import RoboTwinDataset

        path = Path(str(zarr_path)).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"RAFE expert Zarr dataset not found: {path}")
        if int(batch_size) < 1:
            raise ValueError("rafe.batch_size must be positive")

        self.zarr_path = str(path)
        self.batch_size = int(batch_size)
        self.seed = int(seed) + 9109
        self.epoch = 0
        self.batch_offset = 0
        self._iterator = None

        outer = _capture_rng_state()
        try:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            random.seed(self.seed)
            self.dataset = RoboTwinDataset(
                zarr_path=self.zarr_path,
                task_name=task_name,
                horizon=int(horizon),
                pad_before=int(n_obs_steps) - 1,
                pad_after=int(n_action_steps) - 1,
                seed=int(seed),
                val_ratio=float(val_ratio),
                max_train_episodes=None,
                use_pc_color=bool(use_pc_color),
                pointcloud_color_aug_cfg=copy.deepcopy(pointcloud_color_aug_cfg)
                if pointcloud_color_aug_cfg is not None
                else None,
            )
            if len(self.dataset) == 0:
                raise ValueError(f"Expert dataset has 0 windows: {self.zarr_path}")
            example = self.dataset[0]
            expected_action = (int(horizon), int(action_dim))
            if tuple(example["action"].shape) != expected_action:
                raise ValueError(
                    f"Expert action shape {tuple(example['action'].shape)} != expected {expected_action}"
                )
            for key in ("point_cloud", "agent_pos"):
                if key not in example["obs"]:
                    raise ValueError(f"Expert observation missing key {key!r}")
                if example["obs"][key].shape[0] < int(n_obs_steps):
                    raise ValueError(
                        f"Expert obs.{key} horizon {example['obs'][key].shape[0]} < n_obs_steps {n_obs_steps}"
                    )
            self.rng = _capture_rng_state()
        finally:
            _restore_rng_state(outer)

        self.signature = {
            "path": self.zarr_path,
            "size": len(self.dataset),
            "batch_size": self.batch_size,
            "seed": self.seed,
        }

    @contextmanager
    def _isolated_rng(self):
        outer = _capture_rng_state()
        _restore_rng_state(self.rng)
        try:
            yield
        finally:
            self.rng = _capture_rng_state()
            _restore_rng_state(outer)

    def _new_iterator(self):
        perm = torch.randperm(
            len(self.dataset),
            generator=torch.Generator().manual_seed(self.seed + self.epoch),
        ).tolist()
        skip = self.batch_offset * self.batch_size
        if skip >= len(perm):
            self.epoch += 1
            self.batch_offset = 0
            perm = torch.randperm(
                len(self.dataset),
                generator=torch.Generator().manual_seed(self.seed + self.epoch),
            ).tolist()
            skip = 0
        subset = Subset(self.dataset, perm[skip:])
        loader = DataLoader(subset, batch_size=self.batch_size, shuffle=False, num_workers=0, drop_last=False)
        return iter(loader)

    def next_batch(self) -> Dict[str, object]:
        with self._isolated_rng():
            if self._iterator is None:
                self._iterator = self._new_iterator()
            try:
                batch = next(self._iterator)
            except StopIteration:
                self.epoch += 1
                self.batch_offset = 0
                self._iterator = self._new_iterator()
                batch = next(self._iterator)
            self.batch_offset += 1
            return batch

    def state_dict(self) -> dict:
        return {
            "signature": copy.deepcopy(self.signature),
            "epoch": int(self.epoch),
            "batch_offset": int(self.batch_offset),
            "rng": copy.deepcopy(self.rng),
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("signature") != self.signature:
            raise ValueError("Expert dataset signature changed on resume")
        self.epoch = int(state["epoch"])
        self.batch_offset = int(state["batch_offset"])
        self.rng = copy.deepcopy(state["rng"])
        self._iterator = None


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = x.reshape(-1).astype(np.float64)
    y = y.reshape(-1).astype(np.float64)
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / max(denom, 1e-12))


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = x.reshape(-1).astype(np.float64)
    y = y.reshape(-1).astype(np.float64)
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    xc = x - x.mean()
    yc = y - y.mean()
    denom = np.sqrt((xc * xc).sum() * (yc * yc).sum())
    return float((xc * yc).sum() / max(denom, 1e-12))


class RAFEExplorer(nn.Module):
    """Orthogonal Stage-Normalized Winsorized Variance-Conserving RAFE Noise Module.

    Strictly decoupled from Actor and Critic:
    - Always runs in FP32 to avoid half-precision overflow in 1 / sigma^2.
    - Never shares parameters with base_actor or critic.
    - Updated ONLY via expert-interpolation NLL with base_actor & critic frozen.
    """

    def __init__(
        self,
        cond_dim: int,
        action_horizon: int,
        action_dim: int,
        inference_steps: int = 10,
        base_sigma_schedule: str = "linear",
        base_sigma_max: float = 0.035,
        base_sigma_min: float = 0.015,
        base_sigma_const: float = 0.02,
        sigma_min: float = 0.006,
        sigma_max: float = 0.08,
        min_sampling_denoising_std: float = 0.003,
        learn_explore_noise_from: int = 0,
        noise_backbone: str = "tcn",
        noise_output_mode: str = "full",
        noise_time_dim: int = 16,
        noise_time_scale: float = 1000.0,
        noise_model_dim: int = 128,
        noise_action_embed_dim: int = 64,
        noise_hidden_dims: Tuple[int, ...] = (128, 128),
        noise_activation: str = "mish",
        action_conditioned_noise: bool = True,
        tcn_kernel_size: int = 3,
        tcn_num_layers: int = 2,
        residual_scale: float = 1.0,
        zero_init_output: bool = True,
        use_horizon_pos_emb: bool = True,
        alpha: float = 0.25,
        ema_decay: float = 0.90,
        ratio_sq_max: float = 9.0,
        renorm_clamped_ratio: bool = True,
        seed: int = 0,
        device: str = "cuda:0",
    ):
        super().__init__()
        if base_sigma_schedule not in ("linear", "cosine", "constant"):
            raise ValueError(f"Unsupported base_sigma_schedule={base_sigma_schedule!r}")
        if not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if not (0.0 <= float(ema_decay) < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        if float(ratio_sq_max) <= 1.0:
            raise ValueError(f"ratio_sq_max must be > 1, got {ratio_sq_max}")

        self.cond_dim = int(cond_dim)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.inference_steps = int(inference_steps)
        self.base_sigma_schedule = str(base_sigma_schedule)
        self.base_sigma_max = float(base_sigma_max)
        self.base_sigma_min = float(base_sigma_min)
        self.base_sigma_const = float(base_sigma_const)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.min_sampling_denoising_std = float(min_sampling_denoising_std)
        self.learn_explore_noise_from = int(learn_explore_noise_from)

        self.alpha = float(alpha)
        self.ema_decay = float(ema_decay)
        self.ratio_sq_max = float(ratio_sq_max)
        self.renorm_clamped_ratio = bool(renorm_clamped_ratio)
        self.time_scale = float(noise_time_scale)

        self._stage_mse_ema: List[Optional[float]] = [None] * self.inference_steps
        self._stage_rsq_ema: List[Optional[float]] = [None] * self.inference_steps

        self.noise_head = ActionConditionedResidualNoiseHead(
            cond_dim=self.cond_dim,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
            time_dim=int(noise_time_dim),
            time_scale=float(noise_time_scale),
            model_dim=int(noise_model_dim),
            action_embed_dim=int(noise_action_embed_dim),
            hidden_dims=tuple(noise_hidden_dims),
            activation=str(noise_activation),
            action_conditioned_noise=bool(action_conditioned_noise),
            noise_output_mode=str(noise_output_mode),
            noise_backbone=str(noise_backbone),
            tcn_kernel_size=int(tcn_kernel_size),
            tcn_num_layers=int(tcn_num_layers),
            residual_scale=float(residual_scale),
            zero_init_output=bool(zero_init_output),
            use_horizon_pos_emb=bool(use_horizon_pos_emb),
        ).float()

        self.to(device=device, dtype=torch.float32)
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed) + 17321)

    @property
    def device(self) -> torch.device:
        return next(self.noise_head.parameters()).device

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.noise_head.parameters() if p.requires_grad]

    def reset_ema(self) -> None:
        self._stage_mse_ema = [None] * self.inference_steps
        self._stage_rsq_ema = [None] * self.inference_steps

    def export_state(self) -> dict:
        return {
            "noise_head": {k: v.detach().cpu().clone() for k, v in self.noise_head.state_dict().items()},
            "stage_mse_ema": list(self._stage_mse_ema),
            "stage_rsq_ema": list(self._stage_rsq_ema),
        }

    def load_state(self, state: dict) -> None:
        self.noise_head.load_state_dict(state["noise_head"], strict=True)
        self._stage_mse_ema = list(state["stage_mse_ema"])
        self._stage_rsq_ema = list(state["stage_rsq_ema"])

    def compute_base_sigma(
        self,
        step: int,
        shape: Tuple[int, int, int],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if self.base_sigma_schedule == "constant":
            val = self.base_sigma_const
        else:
            progress = 1.0 if self.inference_steps <= 1 else max(
                0.0, min(1.0, float(step) / float(self.inference_steps - 1))
            )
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
        """Predict per-element FP32 exploration std sigma_k in [lower, upper]."""
        lower = max(self.sigma_min, self.min_sampling_denoising_std)
        upper = max(self.sigma_max, self.min_sampling_denoising_std)
        base_sigma = self.compute_base_sigma(step, tuple(x.shape), device=x.device, dtype=torch.float32)

        if step < self.learn_explore_noise_from:
            sigma = base_sigma.clamp(min=lower, max=upper)
            delta = torch.zeros_like(sigma)
            clamp_min = torch.zeros((), device=x.device, dtype=torch.float32)
            clamp_max = torch.zeros((), device=x.device, dtype=torch.float32)
        else:
            if learn_exploration_noise:
                delta = self.noise_head.predict_delta(cond_emb.detach().float(), time.float(), x.detach().float())
            else:
                with torch.no_grad():
                    delta = self.noise_head.predict_delta(
                        cond_emb.detach().float(), time.float(), x.detach().float()
                    )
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

    def compute_expert_interpolation_noise_loss(
        self,
        actor,
        batch: Dict[str, object],
        sample_all_steps: bool = True,
        generator: Optional[torch.Generator] = None,
        initial_noise: Optional[torch.Tensor] = None,
        update_ema: bool = True,
        autocast_ctx=None,
        residual_scale_override: float = 1.0,
        compute_correlations: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute Stage-Normalized Winsorized Variance-Conserving RAFE NLL loss.

        Strictly guarantees zero gradients flow into actor.policy (DiT-X / DP3Encoder).
        """
        steps = list(range(self.learn_explore_noise_from, self.inference_steps))
        if not steps:
            raise ValueError("No learnable flow steps configured")
        if generator is None:
            generator = self.rng
        if not sample_all_steps:
            idx = int(torch.randint(len(steps), (1,), generator=generator, device=self.device).item())
            steps = [steps[idx]]

        raw_action = batch["action"].to(device=self.device, dtype=torch.float32)
        expected_shape = (raw_action.shape[0], self.action_horizon, self.action_dim)
        if tuple(raw_action.shape) != expected_shape:
            raise ValueError(f"Expected expert action {expected_shape}, got {tuple(raw_action.shape)}")

        module_modes = [(m, m.training) for m in actor.policy.modules()]
        actor.policy.eval()
        try:
            with torch.no_grad():
                action = actor.policy.normalizer["action"].normalize(raw_action).detach().float()
                features, plan = actor.encode(batch["obs"])
                features = features.detach()
                if plan is not None:
                    plan = plan.detach()
                cond_emb = features.mean(dim=1).detach().float()
                if initial_noise is None:
                    x0 = torch.randn(action.shape, device=self.device, dtype=torch.float32, generator=generator)
                else:
                    x0 = initial_noise.to(device=self.device, dtype=torch.float32).detach()
                if not torch.isfinite(action).all() or not torch.isfinite(x0).all():
                    raise FloatingPointError("Expert normalized action or initial noise is non-finite")

            losses = []
            sigmas_all = []
            residuals_all = []
            rel_spreads = []
            step_pearsons = []
            step_spearmans = []
            step_top_bot = []
            metrics: Dict[str, float] = {}

            dt = 1.0 / float(self.inference_steps)
            const_half_log_2pi = 0.5 * math.log(2.0 * math.pi)
            lower = max(self.sigma_min, self.min_sampling_denoising_std)
            upper = max(self.sigma_max, self.min_sampling_denoising_std)

            for step in steps:
                t = torch.full((action.shape[0],), step * dt, device=self.device, dtype=torch.float32)
                xt = compute_expert_interpolation_state(x0, action, t)
                target = compute_expert_interpolation_state(x0, action, t + dt)
                # Identical clipping bounds to rollout (intermediate_clip=1.5, final_action_clip=1.0).
                if actor.intermediate_clip is not None:
                    target = target.clamp(-actor.intermediate_clip, actor.intermediate_clip)
                if step == self.inference_steps - 1 and actor.final_action_clip is not None:
                    target = target.clamp(-actor.final_action_clip, actor.final_action_clip)

                with torch.no_grad():
                    ctx = autocast_ctx() if autocast_ctx is not None else nullcontext()
                    with ctx:
                        vel = actor.velocity(xt, t, features, plan, dt=dt)
                    mean = xt + vel.float() * dt
                    if actor.intermediate_clip is not None:
                        mean = mean.clamp(-actor.intermediate_clip, actor.intermediate_clip)
                    mean = mean.detach()

                sigma_f, _ = self.compute_sigma(
                    cond_emb=cond_emb,
                    time=t,
                    x=xt,
                    step=step,
                    learn_exploration_noise=True,
                )
                residual = (target.detach().float() - mean.float()) * float(residual_scale_override)

                with torch.no_grad():
                    base_sigma = self.compute_base_sigma(
                        step, tuple(xt.shape), device=self.device, dtype=torch.float32
                    ).clamp(lower, upper)
                    e_sq = residual.square()
                    batch_mse = float(e_sq.mean().item())

                    prev_ema = self._stage_mse_ema[step]
                    if prev_ema is None or not math.isfinite(prev_ema) or prev_ema <= 0.0:
                        running_mse = max(batch_mse, 1e-12)
                    else:
                        running_mse = max(
                            self.ema_decay * prev_ema + (1.0 - self.ema_decay) * batch_mse,
                            1e-12,
                        )
                    if update_ema:
                        self._stage_mse_ema[step] = running_mse

                    r_sq = (e_sq / (running_mse + 1e-12)).clamp(min=0.0, max=self.ratio_sq_max)
                    if self.renorm_clamped_ratio:
                        batch_rsq_mean = float(r_sq.mean().item())
                        prev_rsq = self._stage_rsq_ema[step]
                        if prev_rsq is None or not math.isfinite(prev_rsq) or prev_rsq <= 0.0:
                            running_rsq = max(batch_rsq_mean, 1e-3)
                        else:
                            running_rsq = max(
                                self.ema_decay * prev_rsq + (1.0 - self.ema_decay) * batch_rsq_mean,
                                1e-3,
                            )
                        if update_ema:
                            self._stage_rsq_ema[step] = running_rsq
                        r_sq = (r_sq / running_rsq).clamp(min=0.0, max=self.ratio_sq_max)

                    target_var = base_sigma.square() * ((1.0 - self.alpha) * r_sq + self.alpha)

                nll = (
                    0.5 * target_var / (sigma_f.square() + 1e-12)
                    + torch.log(sigma_f.clamp_min(1e-12))
                    + const_half_log_2pi
                )
                if not torch.isfinite(nll).all():
                    raise FloatingPointError(f"Non-finite RAFE NLL at step {step}")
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

                if compute_correlations:
                    abs_e = residual.detach().abs().cpu().numpy().reshape(-1)
                    sig_np = sig_d.cpu().numpy().reshape(-1)
                    step_pearsons.append(_pearson_corr(abs_e, sig_np))
                    step_spearmans.append(_spearman_corr(abs_e, sig_np))
                    order = np.argsort(abs_e)
                    k20 = max(1, int(0.2 * order.size))
                    bot_mean = float(sig_np[order[:k20]].mean())
                    top_mean = float(sig_np[order[-k20:]].mean())
                    step_top_bot.append(top_mean / max(bot_mean, 1e-12))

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
                    "noise_sigma_at_lower_bound_ratio": float(
                        (sig_cat <= lower * (1.0 + 1e-5)).float().mean().item()
                    ),
                    "noise_sigma_at_upper_bound_ratio": float(
                        (sig_cat >= upper * (1.0 - 1e-5)).float().mean().item()
                    ),
                    "noise_residual_mse": float(res_cat.square().mean().item()),
                    "noise_residual_rms": float(math.sqrt(max(float(res_cat.square().mean().item()), 0.0))),
                    "noise_residual_abs_mean": float(res_cat.abs().mean().item()),
                }
            )
            if compute_correlations and step_pearsons:
                metrics["noise_pearson_mean"] = float(np.mean(step_pearsons))
                metrics["noise_spearman_mean"] = float(np.mean(step_spearmans))
                metrics["noise_top20_bot20_mean"] = float(np.mean(step_top_bot))
            return loss, metrics
        finally:
            for module, was_training in module_modes:
                module.training = was_training

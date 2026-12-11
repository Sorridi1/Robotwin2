"""Checkpoint save/load utilities shared between BC pretraining, eval, and RL."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from omegaconf import DictConfig, OmegaConf
import torch

from ..models.maniflow_policy import ManiFlowPolicy


def save_policy_checkpoint(
    path: Path,
    policy: ManiFlowPolicy,
    cfg: DictConfig,
    step: int,
    manifest_path: str,
    eval_metrics: Optional[Dict[str, float]] = None,
    raw_policy: Optional[ManiFlowPolicy] = None,
    optimizer_state: Optional[Dict[str, Any]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "step": int(step),
        "policy_state_dict": policy.state_dict(),
        "obs_mode": policy.obs_mode,
        "obs_meta": {k: list(v) for k, v in policy.obs_meta.items()},
        "action_dim": policy.action_dim,
        "manifest_path": str(manifest_path),
        "cfg": OmegaConf.to_container(cfg, resolve=True),
        "eval_metrics": dict(eval_metrics or {}),
    }
    if raw_policy is not None:
        payload["raw_policy_state_dict"] = raw_policy.state_dict()
    if optimizer_state is not None:
        payload["optimizer_state_dict"] = optimizer_state
    torch.save(payload, path)
    return path


def load_policy_checkpoint(
    path: str,
    device: str = "cuda",
    use_raw: bool = False,
) -> Tuple[ManiFlowPolicy, DictConfig, Dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ckpt["cfg"])
    obs_meta = {k: tuple(v) for k, v in ckpt["obs_meta"].items()}

    policy = ManiFlowPolicy(
        obs_mode=ckpt["obs_mode"],
        obs_meta=obs_meta,
        action_dim=int(ckpt["action_dim"]),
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
    key = "raw_policy_state_dict" if (use_raw and "raw_policy_state_dict" in ckpt) else "policy_state_dict"
    policy.load_state_dict(ckpt[key], strict=True)
    policy.to(device)
    policy.eval()
    return policy, cfg, ckpt

"""Read evaluation settings from the checkpoint that supplies the weights."""

from pathlib import Path

import dill
from omegaconf import OmegaConf, open_dict
import torch


def align_rl_actor_inference(cfg, actor=None):
    """Persist PPO inference settings, or recover them from legacy RL configs.

    Explicit policy settings in a new export are authoritative. Older exports
    only recorded these settings under rl.actor; SFT checkpoints have no such
    group and retain their original inference behavior.
    """
    clip_fields = ("denoised_clip_value", "final_action_clip_value")
    if actor is None:
        actor_cfg = OmegaConf.select(cfg, "rl.actor")
        if actor_cfg is None or all(key in cfg.policy for key in clip_fields):
            return cfg
        settings = {
            "denoised_clip_value": actor_cfg.get("denoised_clip_value", 1.5),
            "final_action_clip_value": actor_cfg.get("final_action_clip_value", 1.0),
        }
        inference_steps = actor_cfg.get("inference_steps")
    else:
        settings = {key: getattr(actor, key) for key in clip_fields}
        inference_steps = actor.inference_steps

    with open_dict(cfg.policy):
        for key, value in settings.items():
            if actor is not None or key not in cfg.policy:
                cfg.policy[key] = value
        if inference_steps is not None:
            cfg.policy.num_inference_steps = int(inference_steps)
    return cfg


def load_evaluation_config(run_dir, tag, fallback_cfg):
    checkpoint_dir = Path(run_dir) / "checkpoints"
    checkpoint = checkpoint_dir / f"{tag}.ckpt"
    if tag == "best" and not checkpoint.is_file():
        monitor_key = fallback_cfg.checkpoint.topk.monitor_key
        candidates = []
        for path in checkpoint_dir.glob("*.ckpt"):
            if "latest" in path.name:
                continue
            try:
                score = float(path.name.split(f"{monitor_key}=", 1)[1].split(".ckpt")[0])
            except (IndexError, ValueError):
                continue
            candidates.append((score, path))
        if not candidates:
            raise ValueError(f"No checkpoints found with monitor key: {monitor_key}")
        select = min if "loss" in monitor_key else max
        checkpoint = select(candidates, key=lambda item: item[0])[1]

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Evaluation checkpoint does not exist: {checkpoint}")
    payload = torch.load(
        str(checkpoint), map_location="cpu", mmap=True,
        pickle_module=dill, weights_only=False,
    )
    if "cfg" not in payload:
        raise ValueError(f"Evaluation checkpoint has no saved configuration: {checkpoint}")
    cfg = OmegaConf.create(OmegaConf.to_container(payload["cfg"], resolve=False))
    align_rl_actor_inference(cfg)
    return cfg, checkpoint

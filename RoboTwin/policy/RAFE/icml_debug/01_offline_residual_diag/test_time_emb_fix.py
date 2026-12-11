#!/usr/bin/env python3
"""Quick 20s verification: compare raw t in [0, 0.9] vs scaled t*1000 in SinusoidalPosEmb."""
import copy, math, sys, tempfile, time
from pathlib import Path
import dill, torch
sys.path.insert(0, "/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE/ManiFlow")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_residuals import collect_batches
from maniflow.model.rl.ppo_maniflow_pointcloud import (
    ActionConditionedResidualNoiseHead,
    compute_expert_interpolation_state,
)
from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import TrainReinFlowRLRoboTwinWorkspace

def run_fit(actor, train_batches, val_batches, device, time_scale: float, lr: float, steps_count: int = 32, sigma_floor: float = 0.008):
    K = actor.inference_steps
    dt = 1.0 / K
    head = ActionConditionedResidualNoiseHead(
        cond_dim=actor.noise_head.cond_proj.in_features,
        action_horizon=actor.horizon,
        action_dim=actor.action_dim,
        noise_backbone="tcn",
        noise_output_mode="full",
        action_conditioned_noise=True,
        model_dim=128, time_dim=16, action_embed_dim=64,
        activation="mish", zero_init_output=True, use_horizon_pos_emb=True,
        tcn_kernel_size=3, tcn_num_layers=2,
    ).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    log_base, log_min, log_max = math.log(0.015), math.log(0.003), math.log(0.06)
    gen = torch.Generator(device=device).manual_seed(999)
    for it in range(steps_count):
        batch = train_batches[it % len(train_batches)]
        obs_dev = {k: v.to(device=device, dtype=actor.dtype) for k, v in batch["obs"].items()}
        raw_action = batch["action"].to(device=device, dtype=actor.dtype)
        with torch.no_grad():
            action = actor.base_actor.normalizer["action"].normalize(raw_action).to(device=device, dtype=actor.dtype)
            vis_cond, cond_emb = actor._encode_obs(obs_dev)
            x0 = torch.randn(action.shape, device=device, dtype=actor.dtype, generator=gen)
        opt.zero_grad(set_to_none=True)
        losses = []
        for step in range(K):
            t = torch.full((action.shape[0],), step * dt, device=device, dtype=actor.dtype)
            xt = compute_expert_interpolation_state(x0, action, t)
            target = compute_expert_interpolation_state(x0, action, t + dt)
            with torch.no_grad():
                mean = (xt + actor._velocity(actor.base_actor, xt, t, vis_cond) * dt).clamp(-3.0, 3.0)
                sq_err = (target.float() - mean.float()).square()
            delta = head.predict_delta(cond_emb.float(), (t * time_scale).float(), xt.float())
            log_sigma = (log_base + delta).clamp(log_min, log_max)
            sigma = log_sigma.exp()
            losses.append((0.5 * (sq_err + sigma_floor ** 2) / (sigma.square() + 1e-12) + log_sigma).mean())
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

    head.eval()
    val_sig, val_tgt = [[] for _ in range(K)], [[] for _ in range(K)]
    gen_val = torch.Generator(device=device).manual_seed(4242)
    with torch.no_grad():
        for batch in val_batches:
            obs_dev = {k: v.to(device=device, dtype=actor.dtype) for k, v in batch["obs"].items()}
            raw_action = batch["action"].to(device=device, dtype=actor.dtype)
            action = actor.base_actor.normalizer["action"].normalize(raw_action).to(device=device, dtype=actor.dtype)
            vis_cond, cond_emb = actor._encode_obs(obs_dev)
            x0 = torch.randn(action.shape, device=device, dtype=actor.dtype, generator=gen_val)
            for step in range(K):
                t = torch.full((action.shape[0],), step * dt, device=device, dtype=actor.dtype)
                xt = compute_expert_interpolation_state(x0, action, t)
                target = compute_expert_interpolation_state(x0, action, t + dt)
                mean = (xt + actor._velocity(actor.base_actor, xt, t, vis_cond) * dt).clamp(-3.0, 3.0)
                sq_err = (target.float() - mean.float()).square()
                delta = head.predict_delta(cond_emb.float(), (t * time_scale).float(), xt.float())
                sigma = (log_base + delta).clamp(log_min, log_max).exp()
                val_sig[step].append(sigma.cpu())
                val_tgt[step].append((sq_err + sigma_floor ** 2).cpu())
    out = []
    for k in [0, 2, 4, 7, 8, 9]:
        sk = torch.cat(val_sig[k]).mean().item()
        tk = math.sqrt(torch.cat(val_tgt[k]).mean().item())
        out.append(f"s{k}={sk:.4f}/{tk:.4f}({sk/tk:.2f})")
    print(f"  scale={time_scale:6.1f} lr={lr:.0e} steps={steps_count:2d} | " + "  ".join(out), flush=True)

device = torch.device("cuda:0")
for name, ckpt, zarr in [
    ("place_empty_cup",
     "/media/Elements1/ljj/ManiFlow/outputs/place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-rafe_1112_seed0/checkpoints/latest_rl.ckpt",
     "/media/Elements1/ljj/ManiFlow/data/dataset/place_empty_cup-demo_messy_ur5-50.zarr"),
    ("beat_block_hammer",
     "/media/Elements1/ljj/ManiFlow/outputs/beat_block_hammer-reinflow_rl_pointcloud_robotwin2_beat_block_hammer-rafe-hammer_seed0/checkpoints/latest_rl.ckpt",
     "/media/Elements1/ljj/ManiFlow/data/dataset/beat_block_hammer-demo_messy_ur5-50.zarr"),
]:
    print(f"=== {name} (it=100, sf=0.008) ===", flush=True)
    payload = torch.load(ckpt, pickle_module=dill, map_location="cpu")
    cfg = copy.deepcopy(payload["cfg"])
    cfg.training.device = "cuda:0"; cfg.rl.actor.actor_old_device = "cuda:0"
    cfg.rl.ppo.use_amp = False; cfg.logging.mode = "disabled"
    cfg.rl.noise_guidance.dataset_path = zarr
    with tempfile.TemporaryDirectory() as tmp:
        ws = TrainReinFlowRLRoboTwinWorkspace(cfg, output_dir=tmp)
        ws.ppo_actor.load_state_dict(payload["ppo_actor"], strict=True)
        batches = collect_batches(ws.expert_data.dataset, 16, 16, 1234)
        for ts, lr, st in [(1.0, 3e-4, 32), (1000.0, 3e-4, 32), (1000.0, 3e-4, 64)]:
            run_fit(ws.ppo_actor, batches[:12], batches[12:], device, ts, lr, st)

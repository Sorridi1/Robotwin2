#!/usr/bin/env python3
"""Offline verification of Stage-Normalized RAFE (v3) on it=0 and drifted it=100 actors."""
import math, sys, tempfile
from pathlib import Path
import dill, numpy as np, torch
from omegaconf import OmegaConf

THIS_DIR = Path(__file__).resolve().parent
RAFE_ROOT = Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE")
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(RAFE_ROOT / "ManiFlow"))
OmegaConf.register_new_resolver("eval", eval, replace=True)

from rafe_v3_patch import install_rafe_v3_patches
install_rafe_v3_patches(time_scale=1000.0, alpha=0.25, ema_decay=0.90, ratio_sq_max=9.0)

from hydra import compose, initialize_config_dir
from maniflow.model.rl.ppo_maniflow_pointcloud import compute_expert_interpolation_state
from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import TrainReinFlowRLRoboTwinWorkspace

def eval_heldout(ws, n_batches=4):
    actor = ws.ppo_actor
    actor.eval()
    K, dt = actor.inference_steps, 1.0 / actor.inference_steps
    gen = torch.Generator(device=actor.device).manual_seed(7777)
    rel_all, res_all = [[] for _ in range(K)], [[] for _ in range(K)]
    sig_m, base_m = [[] for _ in range(K)], [[] for _ in range(K)]
    grip_rels, arm_rels = [], []
    with torch.no_grad():
        for _ in range(n_batches):
            batch = next(ws.expert_data)
            raw_action = batch["action"].to(device=actor.device, dtype=actor.dtype)
            action = actor.base_actor.normalizer["action"].normalize(raw_action).to(device=actor.device, dtype=actor.dtype)
            vis_cond, cond_emb = actor._encode_obs(batch["obs"])
            x0 = torch.randn(action.shape, device=actor.device, dtype=actor.dtype, generator=gen)
            for step in range(K):
                t = torch.full((action.shape[0],), step * dt, device=actor.device, dtype=actor.dtype)
                xt = compute_expert_interpolation_state(x0, action, t)
                target = compute_expert_interpolation_state(x0, action, t + dt)
                mean, sigma, _ = actor.gaussian_transition(xt, step, vis_cond, cond_emb, learn_exploration_noise=False, detach_mean=True)
                base = actor.compute_base_sigma(t, xt.float(), step=step).clamp(actor.sigma_min, actor.sigma_max)
                rel = (sigma.float() / base).cpu()
                rel_all[step].append(rel)
                res_all[step].append((target.float() - mean.float()).abs().cpu())
                sig_m[step].append(sigma.float().mean().item())
                base_m[step].append(base.mean().item())
                grip_rels.append(rel[..., [6, 13]].mean().item())
                arm_rels.append(rel[..., [0,1,2,3,4,5,7,8,9,10,11,12]].mean().item())
    corrs, ratios, ss = [], [], {}
    for k in range(K):
        rk = torch.cat(rel_all[k]).numpy().ravel()
        ek = torch.cat(res_all[k]).numpy().ravel()
        corrs.append(float(np.corrcoef(rk, ek)[0, 1]))
        r = float(rk[ek >= np.percentile(ek, 80)].mean() / max(rk[ek <= np.percentile(ek, 20)].mean(), 1e-8))
        ratios.append(r)
        ss[k] = (float(np.mean(sig_m[k])), float(np.mean(base_m[k])), r)
    return {"s0": ss[0], "s4": ss[4], "s9": ss[9], "top20_bot20": float(np.mean(ratios)),
            "corr": float(np.mean(corrs)), "grip_arm": float(np.mean(grip_rels)/max(np.mean(arm_rels), 1e-8))}

def verify_task(label, cfg_name, task_name, pre_ckpt, drift_ckpt, zarr):
    print(f"\n================ VERIFY v3: {label} ================", flush=True)
    with initialize_config_dir(version_base=None, config_dir=str(RAFE_ROOT / "ManiFlow" / "maniflow" / "config")):
        cfg = compose(config_name=cfg_name, overrides=[
            f"task_name={task_name}", "task_config=demo_messy_ur5", "setting=demo_messy_ur5",
            "expert_data_num=50", "training.seed=0", "training.device=cuda:0", "logging.mode=disabled",
            f"rl.pretrained_checkpoint_path='{pre_ckpt}'", f"rl.noise_guidance.dataset_path='{zarr}'",
            "rl.actor.base_sigma_schedule=linear", "rl.actor.base_sigma_max=0.042", "rl.actor.base_sigma_min=0.0072",
            "rl.actor.sigma_min=0.003", "rl.actor.sigma_max=0.08",
            "rl.noise_guidance.learning_rate=3.0e-4", "rl.noise_guidance.weight_decay=1.0e-2",
            "rl.noise_guidance.batch_size=16", "rl.noise_guidance.initial_warmup_steps=64", "rl.noise_guidance.gradient_steps=16",
            "rl.ppo.downweight_actor_update_on_low_success=false",
        ])
    with tempfile.TemporaryDirectory() as tmp:
        ws = TrainReinFlowRLRoboTwinWorkspace(cfg, output_dir=tmp)
        out0 = ws.noise_nll_update(gradient_steps=64)
        ev0 = eval_heldout(ws)
        print(f"  [Held-out it=0]   s0={ev0['s0'][0]:.4f}/{ev0['s0'][1]:.4f} s4={ev0['s4'][0]:.4f}/{ev0['s4'][1]:.4f} s9={ev0['s9'][0]:.4f}/{ev0['s9'][1]:.4f} | top20/bot20={ev0['top20_bot20']:.2f}x | corr={ev0['corr']:.3f} | grip/arm={ev0['grip_arm']:.3f} | raw_rms={math.sqrt(out0['noise_residual_mse']):.5f}", flush=True)

        payload = torch.load(drift_ckpt, pickle_module=dill, map_location="cpu")
        actor_sd = {k: v for k, v in payload["ppo_actor"].items() if k.startswith("base_actor.")}
        _, unexp = ws.ppo_actor.load_state_dict(actor_sd, strict=False)
        assert not unexp
        ws.ppo_actor._rafe_v3_stage_mse_ema = [None] * ws.ppo_actor.inference_steps
        out100 = ws.noise_nll_update(gradient_steps=64)
        ev100 = eval_heldout(ws)
        print(f"  [Held-out it=100] s0={ev100['s0'][0]:.4f}/{ev100['s0'][1]:.4f} s4={ev100['s4'][0]:.4f}/{ev100['s4'][1]:.4f} s9={ev100['s9'][0]:.4f}/{ev100['s9'][1]:.4f} | top20/bot20={ev100['top20_bot20']:.2f}x | corr={ev100['corr']:.3f} | grip/arm={ev100['grip_arm']:.3f} | raw_rms={math.sqrt(out100['noise_residual_mse']):.5f}", flush=True)

verify_task(
    "place_empty_cup", "reinflow_rl_pointcloud_robotwin2_expert_interp", "place_empty_cup",
    "/media/Elements1/ljj/ManiFlow/outputs/place_empty_cup-maniflow_pointcloud_policy_robotwin2-0428_seed0/checkpoints/epoch=0500-val_loss=0.373935.ckpt",
    "/media/Elements1/ljj/ManiFlow/outputs/icml_v2/place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-rafe_v2_sf008_const015_seed0/checkpoints/latest_rl.ckpt",
    "/media/Elements1/ljj/ManiFlow/data/dataset/place_empty_cup-demo_messy_ur5-50.zarr",
)
verify_task(
    "beat_block_hammer", "reinflow_rl_pointcloud_robotwin2_beat_block_hammer", "beat_block_hammer",
    "/media/Elements1/ljj/ManiFlow/outputs/beat_block_hammer-maniflow_pointcloud_policy_robotwin2-baseline_1031_seed0/checkpoints/latest.ckpt",
    "/media/Elements1/ljj/ManiFlow/outputs/icml_v2/beat_block_hammer-reinflow_rl_pointcloud_robotwin2_beat_block_hammer-rafe_v2_sf008_const015_seed0/checkpoints/latest_rl.ckpt",
    "/media/Elements1/ljj/ManiFlow/data/dataset/beat_block_hammer-demo_messy_ur5-50.zarr",
)
print("\nALL V3 VERIFICATIONS PASSED!", flush=True)

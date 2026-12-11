#!/usr/bin/env python3
"""Phase 1 Gate 1: Strict gradient/version isolation + pure-Actor checkpoint export test."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rafe_fpopp.runtime import POLICY_ROOT, configure_paths

configure_paths()

import hydra
from omegaconf import OmegaConf
import torch
from torch import nn

from rafe_fpopp.actor import RAFEFPOActor, execution_mask
from rafe_fpopp.checkpoint import load_payload, load_policy, restore_normalizer, verify_pure_actor_checkpoint
from rafe_fpopp.workspace import Workspace


def _snapshot_versions(module: nn.Module):
    return {name: (p._version, p.detach().clone()) for name, p in module.named_parameters()}


def _assert_unchanged(module: nn.Module, snap, label: str):
    for name, p in module.named_parameters():
        old_ver, old_val = snap[name]
        if p._version != old_ver:
            raise AssertionError(f"{label} parameter {name} version changed: {old_ver} -> {p._version}")
        if not torch.equal(p.detach(), old_val):
            raise AssertionError(f"{label} parameter {name} values modified!")


def _assert_changed(module: nn.Module, snap, label: str):
    changed = 0
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        old_ver, old_val = snap[name]
        if p._version != old_ver and not torch.equal(p.detach(), old_val):
            changed += 1
    if changed == 0:
        raise AssertionError(f"Expected {label} trainable parameters to update, but 0 changed!")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", type=Path, default=POLICY_ROOT / "configs/rafe_fpopp_place_empty_cup.yaml")
    args = parser.parse_args()

    tmp_root = Path(os.environ.get("TMPDIR", "/media/Elements1/ljj/.cache/tmp"))
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rafe_fpopp_iso_", dir=str(tmp_root)) as tmpdir:
        cfg = OmegaConf.merge(
            OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml"),
            OmegaConf.load(args.config),
        )
        cfg.device = args.device
        cfg.output_dir = tmpdir
        cfg.ppo.critic_warmup_iterations = 0
        cfg.ppo.update_epochs = 1
        cfg.ppo.batch_size = 4
        cfg.ppo.grad_accum_steps = 1
        cfg.fpo.mc_samples = 4
        cfg.fpo.mc_batch_size = 2
        cfg.fpo.bc_anchor_coeff = 0.02
        cfg.rafe.batch_size = 4
        cfg.rafe.gradient_steps = 2

        ws = Workspace(cfg)
        print("[1/4] Workspace initialized & startup parameter isolation assertions PASSED.", flush=True)

        # Test A: RAFE NLL update must NOT modify or leak grads to base_actor, critic, or actor_ref_model.
        actor_snap = _snapshot_versions(ws.actor.policy)
        critic_snap = _snapshot_versions(ws.critic)
        ref_snap = _snapshot_versions(ws.actor_ref_model)
        noise_snap = _snapshot_versions(ws.rafe_explorer)

        nll_metrics = ws.noise_nll_update(gradient_steps=3, tag="IsoTest")
        assert all(p.grad is None for p in ws.actor.policy.parameters()), "Grad leaked into base_actor!"
        assert all(p.grad is None for p in ws.critic.parameters()), "Grad leaked into critic!"
        assert all(p.grad is None for p in ws.actor_ref_model.parameters()), "Grad leaked into actor_ref_model!"
        _assert_unchanged(ws.actor.policy, actor_snap, "base_actor")
        _assert_unchanged(ws.critic, critic_snap, "critic")
        _assert_unchanged(ws.actor_ref_model, ref_snap, "actor_ref_model")
        n_noise_changed = _assert_changed(ws.rafe_explorer, noise_snap, "rafe_explorer")
        print(
            f"[2/4] Test A PASSED: RAFE NLL updated {n_noise_changed} noise params; "
            f"base_actor/critic/actor_ref had 0 grad & 0 version changes (spread={nll_metrics['noise_rel_spread_p90_p10_mean']:.2f}x).",
            flush=True,
        )

        # Test B: FPO++ CFM + bc_anchor update must NOT modify or leak grads to rafe_explorer or obs_encoder/normalizer/actor_ref.
        batch = ws.expert_data.next_batch()
        B = batch["action"].shape[0]
        obs = {k: v[:, : int(cfg.n_obs_steps)].to(ws.device, dtype=torch.float32) for k, v in batch["obs"].items()}
        with torch.no_grad():
            features, plan = ws.actor.encode(obs)
            _, targets, _ = ws.actor.sample(features, plan, zero_latent=False, rafe_explorer=ws.rafe_explorer)
            t_s, n_s = ws.actor.draw_cfm(targets, int(cfg.fpo.mc_samples))
            old_loss = ws.actor.cfm_losses(features, plan, targets, t_s, n_s)
        executed = [ws.actor.window[1] - ws.actor.window[0]] * B
        # Build synthetic 8-sample rollout buffer (2 batches of 4) so actor updates cleanly.
        synth_data = {
            "obs": {k: torch.cat([v.cpu(), v.cpu()], dim=0) for k, v in obs.items()},
            "features": torch.cat([features.cpu(), features.cpu()], dim=0),
            "actions": torch.cat([targets.cpu(), targets.cpu()], dim=0),
            "time": torch.cat([t_s.cpu(), t_s.cpu()], dim=0),
            "noise": torch.cat([n_s.cpu(), n_s.cpu()], dim=0),
            "old_loss": torch.cat([old_loss.cpu(), old_loss.cpu()], dim=0),
            "mask": torch.cat([execution_mask(ws.actor, executed).cpu()] * 2, dim=0),
            "advantage": torch.linspace(-1.0, 1.0, 2 * B),
            "returns": torch.linspace(0.0, 2.0, 2 * B),
        }
        if plan is not None:
            synth_data["plan"] = torch.cat([plan.cpu(), plan.cpu()], dim=0)

        noise_snap2 = _snapshot_versions(ws.rafe_explorer)
        obs_enc_snap = _snapshot_versions(ws.actor.policy.obs_encoder)
        norm_snap = _snapshot_versions(ws.actor.policy.normalizer)
        ref_snap2 = _snapshot_versions(ws.actor_ref_model)
        actor_model_snap = _snapshot_versions(ws.actor.policy.model)
        critic_snap2 = _snapshot_versions(ws.critic)

        upd = ws.update(synth_data)
        assert all(p.grad is None for p in ws.rafe_explorer.parameters()), "Grad leaked into rafe_explorer!"
        assert all(p.grad is None for p in ws.actor_ref_model.parameters()), "Grad leaked into actor_ref_model!"
        _assert_unchanged(ws.rafe_explorer, noise_snap2, "rafe_explorer")
        _assert_unchanged(ws.actor.policy.obs_encoder, obs_enc_snap, "obs_encoder")
        _assert_unchanged(ws.actor.policy.normalizer, norm_snap, "normalizer")
        _assert_unchanged(ws.actor_ref_model, ref_snap2, "actor_ref_model")
        n_actor_changed = _assert_changed(ws.actor.policy.model, actor_model_snap, "actor.model")
        n_critic_changed = _assert_changed(ws.critic, critic_snap2, "critic")
        print(
            f"[3/4] Test B PASSED: FPO++ + bc_anchor updated {n_actor_changed} actor params & {n_critic_changed} critic params; "
            f"rafe_explorer/obs_encoder/normalizer/actor_ref had 0 grad & 0 version changes "
            f"(bc_anchor={upd['loss/bc_anchor']:.6e}, clipfrac={upd['loss/clipfrac']:.4f}, kl={upd['loss/approx_kl']:.6e}).",
            flush=True,
        )

        # Test C: Pure-Actor best.ckpt export has 0 noise keys & loads strictly in ManiFlow with forward diff == 0.
        best_path = ws.save("best", full=False)
        payload = load_payload(best_path)
        verify_pure_actor_checkpoint(payload)
        model_keys = list(payload["state_dicts"]["model"].keys())
        noise_keys = [k for k in model_keys if "noise" in k.lower()]
        assert len(noise_keys) == 0, f"Found unexpected noise keys: {noise_keys}"

        # Strict load via pure ManiFlow policy instantiation (without RAFE_FPOpp wrapper).
        raw_policy = hydra.utils.instantiate(OmegaConf.create(payload["policy_cfg"]))
        nn.Module.load_state_dict(raw_policy, payload["state_dicts"]["model"], strict=True)
        restore_normalizer(raw_policy, payload["state_dicts"]["model"])
        raw_policy = raw_policy.to(ws.device).eval()

        # Also load via RAFEFPOActor pure-Actor path and compare bit-exact forward ODE outputs.
        loaded_policy, _, _ = load_policy(payload, device=args.device)
        actor_orig = RAFEFPOActor(ws.actor.policy, seed=123, **OmegaConf.to_container(cfg.actor, resolve=True)).eval()
        actor_pure = RAFEFPOActor(raw_policy, seed=123, **OmegaConf.to_container(cfg.actor, resolve=True)).eval()
        actor_deploy = RAFEFPOActor(loaded_policy, seed=123, **OmegaConf.to_container(cfg.actor, resolve=True)).eval()

        with torch.no_grad():
            f0, p0 = actor_orig.encode(obs)
            a0, _, _ = actor_orig.sample(f0, p0, zero_latent=False, rafe_explorer=None)
            f1, p1 = actor_pure.encode(obs)
            a1, _, _ = actor_pure.sample(f1, p1, zero_latent=False, rafe_explorer=None)
            f2, p2 = actor_deploy.encode(obs)
            a2, _, _ = actor_deploy.sample(f2, p2, zero_latent=False, rafe_explorer=None)
        diff_pure = float((a0 - a1).abs().max().item())
        diff_deploy = float((a0 - a2).abs().max().item())
        assert diff_pure == 0.0, f"Pure ManiFlow load forward diff != 0: {diff_pure}"
        assert diff_deploy == 0.0, f"Deploy load forward diff != 0: {diff_deploy}"
        print(
            f"[4/4] Test C PASSED: best.ckpt has 0 noise keys ({len(model_keys)} pure ManiFlow keys), "
            f"strict ManiFlow load diff={diff_pure:.1e}, deploy_policy load diff={diff_deploy:.1e}.",
            flush=True,
        )
        print("ALL ISOLATION & EXPORT UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()

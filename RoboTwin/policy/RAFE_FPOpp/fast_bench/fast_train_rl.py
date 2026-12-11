#!/usr/bin/env python3
"""Fast RAFE-FPO++ / FPO++ trainer on RoboTwin 2.0 using Fast*RLEnv (last_n_obs_only=True)
and parallel 8-env pure-Actor validation (shader=default, no video, ~3.5-7 min per 100 ep).

Zero modifications to existing RAFE_FPOpp/rafe_fpopp/workspace.py or any protected policy repo.
Supports:
  - RAFE-FPO++ (rafe.enabled=true), with optional rafe.max_train_episodes matching BC split 1:1
  - FPO++      (rafe.enabled=false)
"""

import argparse
from datetime import datetime
import gc
import json
import math
import random
from pathlib import Path
import shutil
import sys

POLICY_ROOT = Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE_FPOpp")
FAST_BENCH_ROOT = POLICY_ROOT / "fast_bench"
sys.path.insert(0, str(POLICY_ROOT))
sys.path.insert(0, str(FAST_BENCH_ROOT))

from rafe_fpopp.runtime import configure_paths

configure_paths()

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from rafe_fpopp.actor import RAFEFPOActor
from rafe_fpopp.checkpoint import FORMAT, load_payload, load_policy
from rafe_fpopp.rafe_explorer import ExpertZarrIterator, _capture_rng_state, _restore_rng_state
from rafe_fpopp.workspace import Workspace
from eval_rgb_bc_gate import run_parallel_eval


class BoundedExpertZarrIterator(ExpertZarrIterator):
    """ExpertZarrIterator honoring max_train_episodes so RAFE uses the exact same demo subset as BC."""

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
        max_train_episodes=None,
        use_pc_color: bool = True,
        pointcloud_color_aug_cfg=None,
        task_name=None,
    ):
        from maniflow.dataset.robotwin_dataset import RoboTwinDataset

        path = Path(str(zarr_path)).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"RAFE expert Zarr dataset not found: {path}")
        self.zarr_path = str(path)
        self.batch_size = int(batch_size)
        self.seed = int(seed) + 9109
        self.epoch = 0
        self.batch_offset = 0
        self._iterator = None

        outer = _capture_rng_state()
        try:
            # Match BC's exact RoboTwinDataset(seed=0, val_ratio=0.01, max_train_episodes=N) split!
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
            random.seed(int(seed))
            self.dataset = RoboTwinDataset(
                zarr_path=self.zarr_path,
                task_name=task_name,
                horizon=int(horizon),
                pad_before=int(n_obs_steps) - 1,
                pad_after=int(n_action_steps) - 1,
                seed=int(seed),
                val_ratio=float(val_ratio),
                max_train_episodes=int(max_train_episodes) if max_train_episodes is not None else None,
                use_pc_color=bool(use_pc_color),
                pointcloud_color_aug_cfg=pointcloud_color_aug_cfg,
            )
            self.horizon = int(horizon)
            self.n_obs_steps = int(n_obs_steps)
            self.action_dim = int(action_dim)
            if len(self.dataset) == 0:
                raise ValueError(f"Expert dataset has 0 windows: {self.zarr_path}")
            self.rng = _capture_rng_state()
        finally:
            _restore_rng_state(outer)
        self.signature = {
            "path": self.zarr_path,
            "size": len(self.dataset),
            "batch_size": self.batch_size,
            "seed": self.seed,
            "max_train_episodes": int(max_train_episodes) if max_train_episodes is not None else None,
        }


class FastWorkspace(Workspace):
    """Workspace subclass replacing serial eval.sh with fast parallel pure-Actor validation
    and enforcing exact BC/RAFE demo-subset parity via rafe.max_train_episodes.
    """

    def __init__(self, cfg, policy=None, critic=None, expert_data=None):
        if expert_data is None and bool(cfg.rafe.get("enabled", True)) and cfg.rafe.get("max_train_episodes") is not None:
            # Peek horizon/n_obs_steps/action_dim from checkpoint policy_cfg without loading twice
            src = cfg.resume if cfg.resume else cfg.checkpoint
            payload = load_payload(src)
            from rafe_fpopp.checkpoint import policy_configuration
            pcfg = policy_configuration(payload)
            aug_cfg = cfg.rafe.get("pointcloud_color_aug_cfg", None)
            expert_data = BoundedExpertZarrIterator(
                zarr_path=str(cfg.rafe.expert_dataset_path),
                horizon=int(pcfg.horizon),
                n_obs_steps=int(pcfg.n_obs_steps),
                n_action_steps=int(pcfg.n_action_steps),
                action_dim=int(pcfg.shape_meta.action.shape[0]),
                batch_size=int(cfg.rafe.batch_size),
                seed=int(cfg.seed),
                val_ratio=float(cfg.rafe.get("val_ratio", 0.01)),
                max_train_episodes=int(cfg.rafe.max_train_episodes),
                use_pc_color=bool(pcfg.get("use_pc_color", True)),
                pointcloud_color_aug_cfg=OmegaConf.to_container(aug_cfg, resolve=True) if aug_cfg is not None else None,
                task_name=str(cfg.task_name),
            )
            del payload
        super().__init__(cfg, policy=policy, critic=critic, expert_data=expert_data)

    def _apply_actor_lr_schedule(self):
        schedule = str(self.cfg.ppo.get("actor_lr_schedule", "cosine")).lower()
        base_lr = float(self.cfg.ppo.actor_lr)
        if schedule != "cosine":
            return base_lr
        warmup = int(self.cfg.ppo.critic_warmup_iterations)
        if self.iteration < warmup:
            cur_lr = base_lr
        else:
            total_active = max(1, int(self.cfg.max_iterations) - warmup)
            progress = min(1.0, max(0.0, float(self.iteration - warmup) / float(total_active)))
            min_ratio = float(self.cfg.ppo.get("actor_min_lr_ratio", 0.2))
            min_lr = base_lr * min_ratio
            cur_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in self.actor_optimizer.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    def update(self, data):
        cur_lr = self._apply_actor_lr_schedule()
        metrics = super().update(data)
        metrics["update/actor_lr"] = float(cur_lr)
        if self.device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        return metrics

    def noise_nll_update(self, gradient_steps=None, tag="Alternating"):
        metrics = super().noise_nll_update(gradient_steps=gradient_steps, tag=tag)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return metrics

    def validate(self):
        validation = self.cfg.validation
        task = str(self.cfg.task_name)
        n_eps = int(validation.episodes)
        seed_file = Path(str(validation.seed_file)).expanduser().resolve()
        cohort_key = "/".join((task, str(self.cfg.task_config), str(validation.scene_selection)))
        bank_data = json.loads(seed_file.read_text())
        scenes = bank_data["cohorts"][cohort_key]["scenes"][:n_eps]
        val_seeds = [int(s["seed"]) for s in scenes]
        if len(val_seeds) != n_eps:
            raise RuntimeError(f"Expected {n_eps} validation scenes in {seed_file}#{cohort_key}, got {len(val_seeds)}")

        overlap = self.training_seeds.intersection(val_seeds)
        if overlap:
            raise ValueError(f"Validation overlaps training seeds: {sorted(overlap)[:10]}")

        actor_path = self.save(name=f".validation_{self.iteration}", full=False)
        eval_n_envs = int(validation.get("n_envs", min(int(self.cfg.rollout.n_envs), 8)))
        render_cfg = OmegaConf.to_container(self.cfg.env.rendering, resolve=True)
        last_n_obs_only = bool(self.cfg.env.get("last_n_obs_only", True))

        modules = [self.actor, self.actor_ref_model, self.critic]
        if self.rafe_explorer is not None:
            modules.append(self.rafe_explorer)
        optimizers = [self.actor_optimizer, self.critic_optimizer]
        if self.noise_optimizer is not None:
            optimizers.append(self.noise_optimizer)

        def move_optimizers(target_device):
            for opt in optimizers:
                for state in opt.state.values():
                    for k, v in state.items():
                        if torch.is_tensor(v):
                            state[k] = v.to(target_device)

        try:
            for mod in modules:
                mod.to("cpu")
            move_optimizers("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            payload = load_payload(actor_path)
            eval_policy, _, _ = load_policy(payload, "model", str(self.device))
            eval_policy.eval()
            eval_actor = RAFEFPOActor(
                eval_policy,
                seed=int(validation.get("seed", 0)),
                inference_steps=self.cfg.actor.inference_steps,
                final_action_clip=self.cfg.actor.final_action_clip,
                intermediate_clip=self.cfg.actor.intermediate_clip,
                huber_delta=float(self.cfg.actor.huber_delta),
            ).eval()

            res = run_parallel_eval(
                actor=eval_actor,
                task=task,
                seeds=val_seeds,
                render_cfg=render_cfg,
                n_envs=eval_n_envs,
                label=f"{task}/val_itr{self.iteration}",
                last_n_obs_only=last_n_obs_only,
                base_sampling_seed=int(validation.get("seed", 0)),
            )

            del eval_actor, eval_policy, payload
            if self.device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

            eval_dir = self.output_dir / "evaluation"
            eval_dir.mkdir(parents=True, exist_ok=True)
            report_path = eval_dir / f"validation_itr{self.iteration:04d}.json"
            report_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

            score = float(res["successes"]) / float(res["n_episodes"])
            if score > self.best_score:
                self.best_score = score
                shutil.copyfile(actor_path, self.output_dir / "checkpoints/best.ckpt")
            print(
                f"[VAL itr={self.iteration}] {task} SR={100.0*score:.1f}% ({res['successes']}/{res['n_episodes']}) "
                f"| best={100.0*self.best_score:.1f}% | time={res['total_sec']:.1f}s",
                flush=True,
            )
            return score
        finally:
            for mod in modules:
                mod.to(self.device)
            move_optimizers(self.device)
            actor_path.unlink(missing_ok=True)


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--checkpoint", help="Input ManiFlow BC checkpoint")
    selection.add_argument("--resume", help="Full RAFE-FPO++ latest.ckpt to resume")
    parser.add_argument("--config", type=Path, required=False, help="Algorithm YAML")
    parser.add_argument("--task-name")
    parser.add_argument("--task-config")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("overrides", nargs="*", help="key=value overrides")
    args = parser.parse_args(argv)

    if args.resume:
        payload = load_payload(args.resume)
        if payload.get("format") != FORMAT:
            parser.error("--resume requires a RAFE-FPO++ checkpoint")
        cfg = OmegaConf.create(payload["cfg"])
    else:
        cfg = OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml")
        if args.config:
            cfg = OmegaConf.merge(cfg, OmegaConf.load(args.config))

    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    for name in ("checkpoint", "resume", "task_name", "task_config", "device", "seed"):
        value = getattr(args, name)
        if value is not None:
            cfg[name] = value
    if args.output_dir:
        cfg.output_dir = str(args.output_dir.expanduser().resolve())
    if not cfg.output_dir:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        cfg.output_dir = str(Path("/media/Elements1/ljj/ManiFlow/outputs/fast_dit_small_rgb") / f"{cfg.task_name}_{ts}_seed{cfg.seed}")
    cfg.output_dir = str(Path(cfg.output_dir).expanduser().resolve())
    return cfg


def main(argv=None):
    cfg = parse_config(argv)
    ws = FastWorkspace(cfg)
    ws.run()


if __name__ == "__main__":
    main()

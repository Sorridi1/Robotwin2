"""Pure-Actor deployment adapter for RoboTwin 2.0 script/eval_policy.py (zero noise head)."""

from collections import deque
from datetime import datetime
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rafe_fpopp.runtime import POLICY_ROOT, configure_paths

configure_paths()

import numpy as np
from omegaconf import OmegaConf
import torch

from rafe_fpopp.actor import RAFEFPOActor
from rafe_fpopp.checkpoint import COMPATIBLE_FORMATS, FORMAT, load_payload, load_policy
from rafe_fpopp.results import reserve_results


class EvaluationModel:
    def __init__(self, arguments):
        path = Path(arguments["checkpoint_path"]).expanduser().resolve()
        payload = load_payload(path)
        policy, policy_cfg, _ = load_policy(payload, device=arguments.get("device", "cuda:0"))
        actor_config = payload["cfg"]["actor"] if payload.get("format") in COMPATIBLE_FORMATS else {}
        self.base_sampling_seed = int(arguments.get("sampling_seed", 0))
        # Pure-Actor ODE inference: zero noise_head, zero inference overhead.
        self.actor = RAFEFPOActor(policy, seed=self.base_sampling_seed, **dict(actor_config)).eval()
        self.epoch = int(payload.get("iteration", 0))
        self.run_dir = arguments.get("eval_output_dir")
        if not self.run_dir:
            self.run_dir = (
                path.parent.parent
                if payload.get("format") in COMPATIBLE_FORMATS
                else Path("/media/Elements1/ljj/ManiFlow/outputs") / f"rafe_fpopp_eval_{datetime.now():%Y%m%d_%H%M%S}"
            )
        self.run_dir = str(Path(self.run_dir).expanduser().resolve())
        self.zero_latent = bool(arguments.get("zero_latent", False))
        self.history = deque(maxlen=int(policy.n_obs_steps))
        self.episode_index = -1
        scene_selection = arguments.get("eval_scene_selection", "expert")
        allow_training_seed_overlap = bool(arguments.get("eval_allow_training_seed_overlap", False))
        overlapping_seeds = set()
        seeds = set(payload.get("training_seeds", []))
        bank_path = arguments.get("eval_scene_seed_file")
        if bank_path and Path(bank_path).expanduser().is_file():
            state = json.loads(Path(bank_path).expanduser().read_text())
            key = "/".join((arguments["task_name"], arguments["task_config"], scene_selection))
            cohort = state.get("cohorts", {}).get(key, {})
            selected = {
                int(scene["seed"])
                for scene in cohort.get("scenes", [])[: int(arguments.get("eval_num_episodes", 100))]
            }
            overlapping_seeds = selected.intersection(seeds)
            if overlapping_seeds and not allow_training_seed_overlap:
                raise ValueError(
                    "Evaluation bank overlaps actual training seeds; use an independent shared bank "
                    "or set --eval_allow_training_seed_overlap True for a shared comparison cohort"
                )
        protocol_path = reserve_results(self.run_dir, self.epoch, scene_selection)
        archive = Path(self.run_dir) / ".hydra"
        archive.mkdir(parents=True, exist_ok=True)
        config_path = archive / "config.yaml"
        if not config_path.exists():
            if payload.get("format") in COMPATIBLE_FORMATS:
                cfg = OmegaConf.create(payload["cfg"])
            else:
                cfg = OmegaConf.load(POLICY_ROOT / "configs/rafe_fpopp_robotwin2.yaml")
                cfg = OmegaConf.create({"rl": {"env": OmegaConf.to_container(cfg.env, resolve=True)}})
            OmegaConf.save(cfg, config_path)
        protocol = {
            "format": FORMAT,
            "checkpoint": str(path),
            "policy_cfg": OmegaConf.to_container(policy_cfg, resolve=True),
            "actor": actor_config,
            "sampling_seed": self.base_sampling_seed,
            "zero_latent": self.zero_latent,
            "pure_actor_zero_noise_head": True,
            "action_window": self.actor.window,
            "training_seeds": sorted(seeds),
            "eval_scene_selection": scene_selection,
            "eval_scene_seed_file": bank_path,
            "eval_allow_training_seed_overlap": allow_training_seed_overlap,
            "overlapping_training_seeds": sorted(overlapping_seeds),
        }
        protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False))

    def observe(self, observation):
        self.history.append(
            {
                "agent_pos": np.array(observation["joint_action"]["vector"], dtype=np.float32, copy=True),
                "point_cloud": np.array(observation["pointcloud"], dtype=np.float32, copy=True),
            }
        )
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(self.history[0])

    @torch.no_grad()
    def actions(self):
        observations = {
            key: torch.as_tensor(np.stack([item[key] for item in self.history])[None], device=self.actor.device)
            for key in self.history[0]
        }
        features, plan = self.actor.encode(observations)
        actions, _, _ = self.actor.sample(features, plan, zero_latent=self.zero_latent, rafe_explorer=None)
        return actions[0].cpu().numpy()


def get_model(usr_args):
    if not usr_args.get("checkpoint_path"):
        raise ValueError("RAFE_FPOpp requires --checkpoint_path PATH")
    return EvaluationModel(usr_args)


def eval(TASK_ENV, model, observation):
    if not model.history:
        model.observe(observation)
    for action in model.actions():
        if TASK_ENV.eval_success or (TASK_ENV.step_lim is not None and TASK_ENV.take_action_cnt >= TASK_ENV.step_lim):
            break
        TASK_ENV.take_action(action, action_type="qpos")
        model.observe(TASK_ENV.get_obs())


def reset_model(model):
    model.history.clear()
    model.episode_index += 1
    model.actor.rng.manual_seed(model.base_sampling_seed + model.episode_index)

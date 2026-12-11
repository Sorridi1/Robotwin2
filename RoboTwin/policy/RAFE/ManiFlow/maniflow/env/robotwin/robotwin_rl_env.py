from collections import deque
from pathlib import Path
from typing import Dict, Optional
import gc
import copy
import importlib
import logging
import os
import sys
import time

import numpy as np
import yaml

from maniflow.common.robotwin_seed_cache import ExpertSeedCache, seed_cache_fingerprint
from maniflow.env.robotwin.scene_validator import CheapSceneValidator, SceneValidationResult
from maniflow.env.robotwin.beat_block_hammer_reward import BeatBlockHammerReward
from maniflow.env.robotwin.lift_pot_reward import LiftPotReward


ROBOTWIN_ROOT = Path(__file__).resolve().parents[6]
if str(ROBOTWIN_ROOT) not in sys.path:
    sys.path.append(str(ROBOTWIN_ROOT))
if str(ROBOTWIN_ROOT / "description" / "utils") not in sys.path:
    sys.path.append(str(ROBOTWIN_ROOT / "description" / "utils"))

CONFIGS_PATH = ROBOTWIN_ROOT / "task_config"
logger = logging.getLogger(__name__)


def _is_unstable_setup(exc):
    from envs.utils.create_actor import UnStableError
    return isinstance(exc, UnStableError)


class ExpertValidationError(RuntimeError):
    """A transient simulation/planning failure that must not be cached."""


def _read_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def _task_env(task_name: str):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
    except AttributeError as exc:
        raise RuntimeError(f"No RoboTwin task class named {task_name}") from exc
    return env_class()


class RoboTwinRLEnv:
    """RoboTwin task wrapper with ManiFlow-compatible stacked observations."""

    def __init__(
        self,
        task_name: str,
        task_config: str = "demo_clean_ur5",
        n_obs_steps: int = 2,
        n_action_steps: int = 16,
        seed: int = 0,
        start_seed: Optional[int] = None,
        training_scene_seeds=None,
        training_scene_fingerprint: Optional[str] = None,
        reward_mode: str = "sparse_success",
        reward_agg_method: str = "sum",
        expert_check: bool = True,
        instruction_type: str = "seen",
        ckpt_setting: str = "rl",
        render_freq: int = 0,
        clear_cache_freq: int = 5,
        max_seed_tries: int = 100,
        action_type: str = "qpos",
        reward_progress_scale: float = 1.0,
        reward_success_bonus: float = 1.0,
        reward_healthy: float = 0.0,
        reward_ctrl_cost_weight: float = 1.0e-3,
        reward_ctrl_cost_mode: str = "delta",
        reward_ctrl_cost_normalize: bool = True,
        reward_contact_cost_weight: float = 0.0,
        reward_time_cost: float = 0.0,
        reward_use_task_progress_fallback: bool = True,
        task_reward: Optional[Dict] = None,
        head_pointcloud_only: bool = False,
        render_on_observation_only: bool = False,
        rendering: Optional[Dict] = None,
        log_action_steps: bool = True,
        expert_seed_cache_dir: Optional[str] = None,
        expert_seed_cache_mode: str = "off",
        expert_seed_cache_namespace: str = "v1",
        scene_validation: Optional[Dict] = None,
        language_conditioned: bool = False,
        **kwargs,
    ):
        if reward_mode not in ("sparse_success", "stage_delta", "ant_style"):
            raise ValueError(f"Unsupported reward_mode={reward_mode}")
        if reward_agg_method != "sum":
            raise ValueError("RoboTwinRLEnv currently supports reward_agg_method='sum' only")
        if reward_ctrl_cost_mode not in ("delta", "absolute"):
            raise ValueError("reward_ctrl_cost_mode must be 'delta' or 'absolute'")

        self.task_name = task_name
        self.task_config = task_config
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.seed = seed
        self.training_scene_seeds = None if training_scene_seeds is None else tuple(training_scene_seeds)
        self._seed_cycle_index = None
        self._seed_cycle = None
        self.next_seed = int(start_seed if start_seed is not None else 100000 * (1 + seed))
        if self.training_scene_seeds is not None:
            if (not self.training_scene_seeds
                    or any(type(value) is not int or value < 0 for value in self.training_scene_seeds)
                    or len(set(self.training_scene_seeds)) != len(self.training_scene_seeds)):
                raise ValueError("Expected distinct nonnegative training scene seeds")
            self.next_seed = 0 if start_seed is None else int(start_seed)
            if self.next_seed < 0:
                raise ValueError("Training scene cursor must be nonnegative")
        self.reward_mode = reward_mode
        self.reward_agg_method = reward_agg_method
        self.expert_check = expert_check
        self.scene_validation = dict(scene_validation or {})
        self.validation_mode = str(self.scene_validation.get(
            "mode", "expert" if expert_check else "none",
        ))
        if self.validation_mode not in ("none", "cheap", "expert"):
            raise ValueError(f"Unsupported scene_validation.mode: {self.validation_mode}")
        self.scene_validator = CheapSceneValidator(self.scene_validation)
        self.language_conditioned = bool(language_conditioned)
        self.instruction_type = instruction_type
        self.ckpt_setting = ckpt_setting
        self.render_freq = render_freq
        self.clear_cache_freq = clear_cache_freq
        if int(clear_cache_freq) < 1:
            raise ValueError("clear_cache_freq must be >= 1")
        self._env_close_count = 0
        self.head_pointcloud_only = bool(head_pointcloud_only)
        self.render_on_observation_only = bool(render_on_observation_only)
        self.rendering = dict(rendering or {})
        self.log_action_steps = bool(log_action_steps)
        self.max_seed_tries = int(self.scene_validation.get("max_seed_tries", max_seed_tries))
        self.camera_allocation_retries = int(self.scene_validation.get("camera_allocation_retries", 3))
        if self.max_seed_tries < 1 or self.camera_allocation_retries < 1:
            raise ValueError("Scene validation attempts and camera allocation retries must be positive")
        self.action_type = action_type
        self.reward_progress_scale = float(reward_progress_scale)
        self.reward_success_bonus = float(reward_success_bonus)
        self.reward_healthy = float(reward_healthy)
        self.reward_ctrl_cost_weight = float(reward_ctrl_cost_weight)
        self.reward_ctrl_cost_mode = reward_ctrl_cost_mode
        self.reward_ctrl_cost_normalize = bool(reward_ctrl_cost_normalize)
        self.reward_contact_cost_weight = float(reward_contact_cost_weight)
        self.reward_time_cost = float(reward_time_cost)
        self.reward_use_task_progress_fallback = bool(reward_use_task_progress_fallback)
        self._hammer_reward = (
            BeatBlockHammerReward(**dict(task_reward or {}))
            if task_name == "beat_block_hammer" and self.reward_use_task_progress_fallback
            and reward_mode != "sparse_success" else None
        )
        self._pot_reward = (
            LiftPotReward(**dict(task_reward or {}))
            if task_name == "lift_pot" and self.reward_use_task_progress_fallback
            and reward_mode != "sparse_success" else None
        )
        self._task_progress = {}

        self._prev_cwd = os.getcwd()
        os.chdir(ROBOTWIN_ROOT)
        self.task_env = _task_env(task_name)
        self.obs = deque(maxlen=n_obs_steps + 1)
        self.episode_id = 0
        self.test_num = 0
        self._success_seen = False
        self._last_stage_reward = 0.0
        self._last_progress_value = 0.0
        self._initial_place_empty_cup_xy_dist = None
        self._initial_place_empty_cup_z = None
        self._last_observation = None
        self._has_active_env = False
        self.base_args = self._build_task_args()
        sources = list((ROBOTWIN_ROOT / "envs").rglob("*.py"))
        sources.extend([
            Path(__file__),
            Path(__file__).with_name("scene_validator.py"),
            CONFIGS_PATH / f"{self.task_config}.yml",
            CONFIGS_PATH / "_camera_config.yml",
            CONFIGS_PATH / "_embodiment_config.yml",
            Path(self.base_args["left_robot_file"]) / "config.yml",
            Path(self.base_args["right_robot_file"]) / "config.yml",
        ])
        self.scene_fingerprint = (
            seed_cache_fingerprint(
                {**self.base_args, "scene_validation": {
                    **self.scene_validator.config, "mode": self.validation_mode,
                }}, sources, expert_seed_cache_namespace,
            )
            if expert_seed_cache_mode != "off" or self.training_scene_seeds is not None else "disabled"
        )
        if self.training_scene_seeds is not None and (
            self.validation_mode != "expert" or training_scene_fingerprint != self.scene_fingerprint
        ):
            raise ValueError("Training scene pool was not verified with this expert environment configuration")
        self.expert_seed_cache = ExpertSeedCache(
            expert_seed_cache_dir, self.scene_fingerprint, mode=expert_seed_cache_mode,
        )
        self.last_reset_info = {}
        self._reset_validation_stats()

    def _clear_backend_cache(self):
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _close_active_env(self, clear_cache: Optional[bool] = None):
        self._env_close_count += 1
        if clear_cache is None:
            clear_cache = self._env_close_count % int(self.clear_cache_freq) == 0
        if self.task_env is not None:
            try:
                self.task_env.close_env(clear_cache=clear_cache)
            except Exception:
                logger.exception("Failed to close RoboTwin scene")
        self._has_active_env = False
        if clear_cache:
            self._clear_backend_cache()

    def _recreate_task_env(self):
        self._close_active_env(clear_cache=True)
        self.task_env = _task_env(self.task_name)

    def _build_task_args(self) -> Dict:
        task_cfg_path = ROBOTWIN_ROOT / "task_config" / f"{self.task_config}.yml"
        args = _read_yaml(task_cfg_path)
        args["task_name"] = self.task_name
        args["task_config"] = self.task_config
        args["ckpt_setting"] = self.ckpt_setting
        args["policy_name"] = "ManiFlow"
        args["eval_mode"] = True
        args["render_freq"] = self.render_freq
        args["eval_video_log"] = False
        args["eval_video_save_dir"] = None
        args["render_on_observation_only"] = self.render_on_observation_only
        args["rendering"] = self.rendering
        args["log_action_steps"] = self.log_action_steps
        if self.head_pointcloud_only:
            if args["data_type"].get("conbine", False):
                raise ValueError("head_pointcloud_only would change a combined multi-camera pointcloud")
            args["camera"]["collect_head_camera"] = True
            args["camera"]["collect_wrist_camera"] = False
            for key in ("rgb", "depth", "endpose", "mesh_segmentation", "actor_segmentation", "third_view"):
                args["data_type"][key] = False
            args["data_type"]["pointcloud"] = True
            args["data_type"]["qpos"] = True

        embodiment_config_path = Path(CONFIGS_PATH) / "_embodiment_config.yml"
        embodiment_types = _read_yaml(embodiment_config_path)

        def get_embodiment_file(embodiment_type):
            robot_file = embodiment_types[embodiment_type]["file_path"]
            if robot_file is None:
                raise RuntimeError(f"No embodiment file configured for {embodiment_type}")
            return robot_file

        def get_embodiment_config(robot_file):
            return _read_yaml(Path(robot_file) / "config.yml")

        camera_config = _read_yaml(Path(CONFIGS_PATH) / "_camera_config.yml")
        head_camera_type = args["camera"]["head_camera_type"]
        args["head_camera_h"] = camera_config[head_camera_type]["h"]
        args["head_camera_w"] = camera_config[head_camera_type]["w"]

        embodiment_type = args.get("embodiment")
        if len(embodiment_type) == 1:
            args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
            args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
            args["dual_arm_embodied"] = True
        elif len(embodiment_type) == 3:
            args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
            args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
            args["embodiment_dis"] = embodiment_type[2]
            args["dual_arm_embodied"] = False
        else:
            raise RuntimeError("embodiment items should be 1 or 3")
        args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
        args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])
        return args

    def _encode_obs(self, observation: Dict) -> Dict[str, np.ndarray]:
        obs = {
            "agent_pos": np.asarray(observation["joint_action"]["vector"], dtype=np.float32),
            "point_cloud": np.asarray(observation["pointcloud"], dtype=np.float32),
        }
        return obs

    def _stack_last_n_obs(self):
        assert len(self.obs) > 0
        result = {}
        for key in self.obs[0].keys():
            items = [o[key] for o in self.obs]
            out = np.zeros((self.n_obs_steps,) + items[-1].shape, dtype=items[-1].dtype)
            start_idx = -min(self.n_obs_steps, len(items))
            out[start_idx:] = np.asarray(items[start_idx:])
            if self.n_obs_steps > len(items):
                out[:start_idx] = out[start_idx]
            result[key] = out
        return result

    def _sample_instruction(self, episode_info):
        try:
            from generate_episode_instructions import generate_episode_descriptions
            episode_info_list = [episode_info["info"]]
            descriptions = generate_episode_descriptions(self.task_name, episode_info_list, 1)
            candidates = descriptions[0][self.instruction_type]
            return np.random.choice(candidates)
        except Exception:
            return None

    def _reset_validation_stats(self):
        self.last_validation_info = {
            "validation_mode": "expert_pool" if self.training_scene_seeds is not None else self.validation_mode,
            "validation_attempts": 0,
            "rejected_count": 0, "accepted_seed": None, "validation_time_sec": 0.0,
            "setup_demo_count": 0, "play_once_count": 0, "setup_time_sec": 0.0,
            "cache_hits": 0, "cache_misses": 0, "rejection_reasons": {},
            "setup_exception_types": {}, "last_metrics": {},
        }

    def _publish_validation_stats(self):
        self.last_reset_info["validation"] = copy.deepcopy(self.last_validation_info)

    def _cache_stat(self, hit):
        name = "cache_hits" if hit else "cache_misses"
        self.last_validation_info[name] += 1
        # Keep the existing performance metric names for older dashboards.
        key = "perf/expert_cache_hits" if hit else "perf/expert_cache_misses"
        self.last_reset_info[key] = self.last_reset_info.get(key, 0) + 1

    def _reject_candidate(self, seed, result):
        self.last_validation_info["rejected_count"] += 1
        reasons = self.last_validation_info["rejection_reasons"]
        reasons[result.reason] = reasons.get(result.reason, 0) + 1
        self.last_validation_info["last_rejected_seed"] = int(seed)
        self.last_validation_info["last_metrics"] = result.metrics

    def _setup_candidate(self, seed):
        for retry in range(self.camera_allocation_retries):
            started = time.perf_counter()
            self.last_validation_info["setup_demo_count"] += 1
            try:
                self.task_env.setup_demo(
                    now_ep_num=self.episode_id, seed=int(seed), is_test=True,
                    **copy.deepcopy(self.base_args),
                )
                self._has_active_env = True
                return
            except Exception as exc:
                types = self.last_validation_info["setup_exception_types"]
                name = type(exc).__name__
                types[name] = types.get(name, 0) + 1
                if (isinstance(exc, RuntimeError) and "cannot create buffer" in str(exc)
                        and retry + 1 < self.camera_allocation_retries):
                    logger.warning("Camera allocation failed at seed %s (%s); recreating scene", seed, name)
                    self._recreate_task_env()
                    continue
                raise
            finally:
                self.last_validation_info["setup_time_sec"] += time.perf_counter() - started

    def _scene_metadata(self):
        hook = getattr(self.task_env, "get_scene_metadata", None)
        return copy.deepcopy(hook() if callable(hook) else getattr(self.task_env, "info", {"info": {}}))

    @staticmethod
    def _validation_metadata(result, episode_info):
        info = copy.deepcopy(episode_info)
        info["scene_validation"] = {"reason": result.reason, "metrics": result.metrics}
        return info

    def _run_cheap_validation(self):
        started = time.perf_counter()
        try:
            return self.scene_validator.validate(self.task_env)
        finally:
            self.last_validation_info["validation_time_sec"] += time.perf_counter() - started

    def _validate_seed_in_temporary_scene(self, seed):
        """Offline validation and legacy expert path; online cheap reset does not use this."""
        started = time.perf_counter()
        try:
            self._setup_candidate(seed)
            if self.validation_mode == "expert":
                self.last_validation_info["play_once_count"] += 1
                validation_started = time.perf_counter()
                try:
                    episode_info = self.task_env.play_once()
                    valid = bool(self.task_env.plan_success and self.task_env.check_success())
                except Exception as exc:
                    raise ExpertValidationError(
                        f"Expert rollout failed for seed {seed}: {type(exc).__name__}: {exc}"
                    ) from exc
                finally:
                    self.last_validation_info["validation_time_sec"] += time.perf_counter() - validation_started
                result = SceneValidationResult(valid, "accepted" if valid else "expert_failure")
            else:
                episode_info = self._scene_metadata()
                result = (self._run_cheap_validation() if self.validation_mode == "cheap"
                          else SceneValidationResult(True))
            return result.valid, self._validation_metadata(result, episode_info)
        except Exception as exc:
            if _is_unstable_setup(exc):
                result = SceneValidationResult(False, "unstable_setup", {"exception_type": type(exc).__name__})
                return False, self._validation_metadata(result, {"info": {}})
            raise
        finally:
            self._close_active_env()
            if self.validation_mode == "expert":
                self.last_reset_info["perf/expert_check_sec"] = (
                    self.last_reset_info.get("perf/expert_check_sec", 0.0) + time.perf_counter() - started
                )

    def validate_seed(self, seed):
        """Prevalidate without keeping a scene; cache keys include mode and thresholds."""
        valid, info, hit = self.expert_seed_cache.get_or_validate(
            seed, lambda: self._validate_seed_in_temporary_scene(seed),
        )
        self._cache_stat(hit)
        return valid, info

    def _current_stage_reward(self) -> float:
        fn = getattr(self.task_env, "stage_reward", None)
        if fn is None or not callable(fn):
            if self.task_name in ("beat_block_hammer", "lift_pot"):
                return self._current_progress_value()
            return 0.0
        try:
            return float(fn())
        except Exception:
            return 0.0

    def _current_progress_value(self) -> float:
        fn = getattr(self.task_env, "stage_reward", None)
        if fn is not None and callable(fn):
            try:
                return float(fn())
            except Exception:
                pass
        if not self.reward_use_task_progress_fallback:
            return 0.0
        if self._hammer_reward is not None:
            self._task_progress = self._hammer_reward.evaluate(self.task_env)
            return self._task_progress["progress"]
        if self._pot_reward is not None:
            self._task_progress = self._pot_reward.evaluate(self.task_env)
            return self._task_progress["progress"]
        if self.task_name == "place_empty_cup":
            return self._place_empty_cup_progress_value()
        return 0.0

    def _place_empty_cup_progress_value(self) -> float:
        try:
            cup_pose = np.asarray(self.task_env.cup.get_functional_point(0, "pose").p, dtype=np.float32)
            coaster_pose = np.asarray(
                self.task_env.coaster.get_functional_point(0, "pose").p,
                dtype=np.float32,
            )
        except Exception:
            return 0.0

        xy_dist = float(np.linalg.norm(cup_pose[:2] - coaster_pose[:2], ord=2))
        z_dist = float(abs(cup_pose[2] - coaster_pose[2]))
        if self._initial_place_empty_cup_xy_dist is None:
            self._initial_place_empty_cup_xy_dist = max(xy_dist, 0.05)
        if self._initial_place_empty_cup_z is None:
            self._initial_place_empty_cup_z = float(cup_pose[2])

        xy_score = 1.0 - min(xy_dist / self._initial_place_empty_cup_xy_dist, 2.0)
        z_score = 1.0 - min(z_dist / 0.08, 2.0)
        lift_score = np.clip((float(cup_pose[2]) - self._initial_place_empty_cup_z) / 0.08, 0.0, 1.0)
        return float(0.7 * xy_score + 0.2 * z_score + 0.1 * lift_score)

    def _control_cost(self, action: np.ndarray, previous_observation: Optional[Dict]) -> float:
        if self.reward_ctrl_cost_weight <= 0.0:
            return 0.0
        action = np.asarray(action, dtype=np.float32)
        if self.reward_ctrl_cost_mode == "delta" and previous_observation is not None:
            try:
                reference = np.asarray(previous_observation["joint_action"]["vector"], dtype=np.float32)
                action_term = action - reference
            except Exception:
                action_term = action
        else:
            action_term = action

        cost = float(np.sum(np.square(action_term)))
        if self.reward_ctrl_cost_normalize and action_term.size > 0:
            cost /= float(action_term.size)
        return self.reward_ctrl_cost_weight * cost

    def _contact_cost(self) -> float:
        if self.reward_contact_cost_weight <= 0.0:
            return 0.0
        get_contacts = getattr(getattr(self.task_env, "scene", None), "get_contacts", None)
        if not callable(get_contacts):
            return 0.0
        try:
            return self.reward_contact_cost_weight * float(len(get_contacts()))
        except Exception:
            return 0.0

    def _finish_reset(self, episode_info):
        if self.language_conditioned or (self.validation_mode == "expert" and self.training_scene_seeds is None):
            instruction = self._sample_instruction(episode_info)
            if instruction is not None:
                self.task_env.set_instruction(instruction=instruction)
        self.obs.clear()
        self._success_seen = False
        self._initial_place_empty_cup_xy_dist = None
        self._initial_place_empty_cup_z = None
        self._task_progress = {}
        if self._hammer_reward is not None:
            self._hammer_reward.reset(self.task_env)
        if self._pot_reward is not None:
            self._pot_reward.reset(self.task_env)
        self._last_stage_reward = self._current_stage_reward()
        self._last_progress_value = self._current_progress_value()
        observation = self.task_env.get_obs()
        self._last_observation = observation
        self.obs.append(self._encode_obs(observation))
        self.episode_id += 1
        self.test_num += 1
        return self._stack_last_n_obs()

    def _next_scene_candidate(self):
        if self.training_scene_seeds is None:
            candidate = self.next_seed
            self.next_seed += 1
            return candidate
        cycle, index = divmod(self.next_seed, len(self.training_scene_seeds))
        if cycle != self._seed_cycle_index:
            rng = np.random.default_rng([self.seed, cycle])
            self._seed_cycle = rng.permutation(self.training_scene_seeds).tolist()
            self._seed_cycle_index = cycle
        return self._seed_cycle[index]

    def reset(self, seed: Optional[int] = None):
        self.last_reset_info = {}
        self._reset_validation_stats()
        fixed_pool = self.training_scene_seeds is not None
        if seed is not None:
            if fixed_pool:
                raise ValueError("A fixed training scene pool controls reset seeds")
            self.next_seed = int(seed)
        if self._has_active_env:
            self._close_active_env()

        observation_failures = 0
        try:
            for _ in range(self.camera_allocation_retries if fixed_pool else self.max_seed_tries):
                candidate = self._next_scene_candidate()
                self.last_validation_info["validation_attempts"] += 1
                try:
                    if self.validation_mode == "expert" and not fixed_pool:
                        valid, metadata = self.validate_seed(candidate)
                        if not valid:
                            cached = metadata.get("scene_validation", {})
                            self._reject_candidate(candidate, SceneValidationResult(
                                False, cached.get("reason", "expert_failure"), cached.get("metrics", {}),
                            ))
                            continue
                        # Expert execution changed the scene, so this mode must rebuild.
                        self._setup_candidate(candidate)
                    else:
                        cached = None
                        if self.validation_mode == "cheap":
                            cached = self.expert_seed_cache.lookup(candidate)
                            self._cache_stat(cached is not None)
                            if cached is not None and not cached[0]:
                                record = cached[1].get("scene_validation", {})
                                self._reject_candidate(candidate, SceneValidationResult(
                                    False, record.get("reason", "cached_invalid_scene"), record.get("metrics", {}),
                                ))
                                continue
                        self._setup_candidate(candidate)
                        metadata = self._scene_metadata()
                        if self.validation_mode == "cheap":
                            # Even a cached positive seed is checked on its fresh physical state.
                            result = self._run_cheap_validation()
                            self.last_validation_info["last_metrics"] = result.metrics
                            metadata = self._validation_metadata(result, metadata)
                            self.expert_seed_cache.store(candidate, result.valid, metadata)
                            if not result.valid:
                                self._reject_candidate(candidate, result)
                                self._close_active_env()
                                continue
                    obs = self._finish_reset(metadata)
                    if fixed_pool:
                        self.next_seed += 1
                    self.last_validation_info["accepted_seed"] = candidate
                    if (self.last_validation_info["rejected_count"]
                            and self.scene_validation.get("log_rejection_reason", True)):
                        logger.info(
                            "Scene validation mode=%s accepted seed=%s after %s rejections: %s",
                            self.validation_mode, candidate,
                            self.last_validation_info["rejected_count"],
                            self.last_validation_info["rejection_reasons"],
                        )
                    return obs
                except ExpertValidationError as exc:
                    self._reject_candidate(candidate, SceneValidationResult(
                        False, "expert_exception", {"exception_type": type(exc.__cause__).__name__},
                    ))
                    logger.warning("%s; transient failure not cached", exc)
                except Exception as exc:
                    if _is_unstable_setup(exc):
                        if fixed_pool:
                            raise RuntimeError(f"Prevalidated training scene {candidate} failed to initialize") from exc
                        result = SceneValidationResult(
                            False, "unstable_setup", {"exception_type": type(exc).__name__},
                        )
                        if self.validation_mode == "cheap":
                            self.expert_seed_cache.store(
                                candidate, False, self._validation_metadata(result, {"info": {}}),
                            )
                        self._reject_candidate(candidate, result)
                        self._close_active_env()
                        continue
                    if isinstance(exc, RuntimeError) and "cannot create buffer" in str(exc):
                        observation_failures += 1
                        if observation_failures < self.camera_allocation_retries:
                            # A resource error is not evidence that this seed is invalid.
                            logger.warning("Camera allocation failed for seed %s; retrying same seed", candidate)
                            self._recreate_task_env()
                            if not fixed_pool:
                                self.next_seed = candidate
                            continue
                    logger.exception("Scene initialization failed: seed=%s type=%s", candidate, type(exc).__name__)
                    self._close_active_env(clear_cache=True)
                    raise
            raise RuntimeError(
                f"No acceptable {self.validation_mode} scene for {self.task_name} after "
                f"{self.max_seed_tries} candidates; rejections="
                f"{self.last_validation_info['rejection_reasons']}"
            )
        finally:
            self._publish_validation_stats()

    def _raw_reward_after_action(
        self,
        action: np.ndarray,
        was_success: bool,
        previous_observation: Optional[Dict],
    ):
        now_success = bool(getattr(self.task_env, "eval_success", False))
        if self.reward_mode == "sparse_success":
            reward = 1.0 if (not self._success_seen and not was_success and now_success) else 0.0
            if now_success:
                self._success_seen = True
            return reward, {
                "forward": 0.0,
                "success": reward,
                "healthy": 0.0,
                "ctrl": 0.0,
                "contact": 0.0,
                "time": 0.0,
            }

        if self.reward_mode == "stage_delta":
            current_stage = self._current_stage_reward()
            reward = current_stage - self._last_stage_reward
            self._last_stage_reward = current_stage
            return float(reward), {
                "forward": float(reward),
                "success": 0.0,
                "healthy": 0.0,
                "ctrl": 0.0,
                "contact": 0.0,
                "time": 0.0,
            }

        current_progress = self._current_progress_value()
        progress_reward = self.reward_progress_scale * (current_progress - self._last_progress_value)
        self._last_progress_value = current_progress

        success_reward = (
            self.reward_success_bonus if (not self._success_seen and not was_success and now_success) else 0.0
        )
        healthy_reward = self.reward_healthy
        ctrl_cost = self._control_cost(action, previous_observation)
        contact_cost = self._contact_cost()
        time_cost = self.reward_time_cost

        reward = progress_reward + success_reward + healthy_reward - ctrl_cost - contact_cost - time_cost
        if now_success:
            self._success_seen = True
        return float(reward), {
            "forward": float(progress_reward),
            "success": float(success_reward),
            "healthy": float(healthy_reward),
            "ctrl": float(-ctrl_cost),
            "contact": float(-contact_cost),
            "time": float(-time_cost),
        }

    def step(self, action_chunk):
        action_chunk = np.asarray(action_chunk, dtype=np.float32)
        if action_chunk.ndim == 1:
            action_chunk = action_chunk[None]

        raw_rewards = []
        reward_terms_list = []
        substep_success = []
        executed = 0
        for action in action_chunk[: self.n_action_steps]:
            if bool(getattr(self.task_env, "eval_success", False)):
                break
            if self.task_env.step_lim is not None and self.task_env.take_action_cnt >= self.task_env.step_lim:
                break

            was_success = bool(getattr(self.task_env, "eval_success", False))
            previous_observation = self._last_observation
            self.task_env.take_action(action, action_type=self.action_type)
            raw_reward, reward_terms = self._raw_reward_after_action(action, was_success, previous_observation)
            raw_rewards.append(raw_reward)
            substep_success.append(bool(getattr(self.task_env, "eval_success", False)))
            reward_terms_list.append(reward_terms)
            observation = self.task_env.get_obs()
            self._last_observation = observation
            self.obs.append(self._encode_obs(observation))
            executed += 1

            if bool(getattr(self.task_env, "eval_success", False)):
                break
            if self.task_env.step_lim is not None and self.task_env.take_action_cnt >= self.task_env.step_lim:
                break

        terminated = bool(getattr(self.task_env, "eval_success", False))
        truncated = bool(
            self.task_env.step_lim is not None and self.task_env.take_action_cnt >= self.task_env.step_lim
        )
        reward = float(np.sum(raw_rewards)) if len(raw_rewards) > 0 else 0.0
        reward_terms_sum = {
            key: float(np.sum([terms.get(key, 0.0) for terms in reward_terms_list]))
            for key in ("forward", "success", "healthy", "ctrl", "contact", "time")
        }
        info = {
            "raw_rewards": raw_rewards,
            "reward_terms": reward_terms_list,
            "reward_forward": reward_terms_sum["forward"],
            "reward_success": reward_terms_sum["success"],
            "reward_healthy": reward_terms_sum["healthy"],
            "reward_ctrl": reward_terms_sum["ctrl"],
            "reward_contact": reward_terms_sum["contact"],
            "reward_time": reward_terms_sum["time"],
            "substep_success": substep_success,
            "success": terminated or self._success_seen,
            "executed_action_steps": executed,
            "take_action_cnt": int(getattr(self.task_env, "take_action_cnt", 0)),
            "step_lim": int(self.task_env.step_lim) if self.task_env.step_lim is not None else None,
        }
        if self._task_progress and self.reward_mode != "sparse_success":
            info["task_progress"] = dict(self._task_progress)
        return self._stack_last_n_obs(), reward, terminated, truncated, info

    def close(self, clear_cache: bool = False):
        if self.task_env is not None and self._has_active_env:
            self._close_active_env(clear_cache=clear_cache)

"""Fast zero-side-effect RoboTwin 2.0 RL environment wrappers with last-N-obs-only rendering.

In standard RoboTwinRLEnv.step(), get_obs() (camera render + pointcloud + CUDA FPS) is invoked
on all 16 substeps of every action chunk even though self.obs is a deque(maxlen=n_obs_steps=2)
that discards the first 14 rendered frames.

Because:
  1. Physics & eval_success are updated inside take_action() independently of get_obs(),
  2. Progress & contact rewards read SAPIEN actor poses / contacts directly,
  3. Delta control cost only reads the 14D joint vector (pure CPU read, <0.02 ms),
  4. Truncation step_lim is known in advance (so planned_steps = min(len(chunk), remaining)),

skipping full get_obs() on intermediate substeps (i < planned_steps - n_obs_steps) and updating
only the lightweight joint vector for _control_cost yields BITWISE-IDENTICAL observations
(on all continuing and truncated chunks), BITWISE-IDENTICAL rewards/reward_terms, and
BITWISE-IDENTICAL episode trajectories while eliminating 14/16 redundant camera+FPS passes.
"""

from typing import Optional
import numpy as np

from maniflow.env.robotwin.robotwin_rl_env import RoboTwinRLEnv
from .robotwin_hammer_env import BeatBlockHammerRLEnv
from .robotwin_lift_pot_env import LiftPotRLEnv


class _LastNObsOnlyMixin:
    """Mixin overriding step() to render full get_obs() only on the last n_obs_steps substeps."""

    def __init__(self, *args, last_n_obs_only: bool = True, **kwargs):
        self.last_n_obs_only = bool(last_n_obs_only)
        super().__init__(*args, **kwargs)

    def _fast_joint_obs(self):
        left_js = self.task_env.robot.get_left_arm_jointState()
        right_js = self.task_env.robot.get_right_arm_jointState()
        return {"joint_action": {"vector": np.array(left_js + right_js)}}

    def step(self, action_chunk):
        if not self.last_n_obs_only:
            return super().step(action_chunk)

        action_chunk = np.asarray(action_chunk, dtype=np.float32)
        if action_chunk.ndim == 1:
            action_chunk = action_chunk[None]

        actions = action_chunk[: self.n_action_steps]
        step_lim: Optional[int] = getattr(self.task_env, "step_lim", None)
        if step_lim is not None:
            remaining = max(0, int(step_lim) - int(getattr(self.task_env, "take_action_cnt", 0)))
            planned_steps = min(len(actions), remaining)
        else:
            planned_steps = len(actions)

        raw_rewards = []
        reward_terms_list = []
        substep_success = []
        executed = 0

        for idx in range(planned_steps):
            action = actions[idx]
            if bool(getattr(self.task_env, "eval_success", False)):
                break
            if step_lim is not None and self.task_env.take_action_cnt >= step_lim:
                break

            was_success = bool(getattr(self.task_env, "eval_success", False))
            previous_observation = self._last_observation
            self.task_env.take_action(action, action_type=self.action_type)
            raw_reward, reward_terms = self._raw_reward_after_action(action, was_success, previous_observation)
            raw_rewards.append(raw_reward)
            now_success = bool(getattr(self.task_env, "eval_success", False))
            substep_success.append(now_success)
            reward_terms_list.append(reward_terms)
            executed += 1

            now_trunc = step_lim is not None and self.task_env.take_action_cnt >= step_lim
            done_now = now_success or now_trunc
            need_full_obs = done_now or (idx >= planned_steps - int(self.n_obs_steps))

            if need_full_obs:
                observation = self.task_env.get_obs()
                self._last_observation = observation
                self.obs.append(self._encode_obs(observation))
            else:
                self._last_observation = self._fast_joint_obs()

            if done_now:
                break

        terminated = bool(getattr(self.task_env, "eval_success", False))
        truncated = bool(step_lim is not None and self.task_env.take_action_cnt >= step_lim)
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
            "step_lim": int(step_lim) if step_lim is not None else None,
        }
        task_progress = getattr(self, "_task_progress", None)
        if task_progress and self.reward_mode != "sparse_success":
            info["task_progress"] = dict(task_progress)
        return self._stack_last_n_obs(), reward, terminated, truncated, info


class FastPlaceEmptyCupRLEnv(_LastNObsOnlyMixin, RoboTwinRLEnv):
    """Fast last-N-obs-only wrapper for place_empty_cup."""


class FastLiftPotRLEnv(_LastNObsOnlyMixin, LiftPotRLEnv):
    """Fast last-N-obs-only wrapper for lift_pot."""


class FastBeatBlockHammerRLEnv(_LastNObsOnlyMixin, BeatBlockHammerRLEnv):
    """Fast last-N-obs-only wrapper for beat_block_hammer."""

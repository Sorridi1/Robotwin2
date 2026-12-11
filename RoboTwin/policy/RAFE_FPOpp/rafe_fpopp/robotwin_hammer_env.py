"""RAFE-FPO++ hammer adapter sharing RAFE's task reward and ManiFlow's environment.

Load the NumPy-only reward by file path so the model's ``maniflow`` namespace
continues to resolve to the original ManiFlow source used by checkpoints.
"""

import importlib.util
import sys

from maniflow.env.robotwin.robotwin_rl_env import RoboTwinRLEnv

from .runtime import ROBOTWIN_ROOT


REWARD_SOURCE = (
    ROBOTWIN_ROOT / "policy/RAFE/ManiFlow/maniflow/env/robotwin/beat_block_hammer_reward.py"
)
_spec = importlib.util.spec_from_file_location("rafe_fpopp._shared_hammer_reward", REWARD_SOURCE)
_reward_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _reward_module
_spec.loader.exec_module(_reward_module)
BeatBlockHammerReward = _reward_module.BeatBlockHammerReward


class BeatBlockHammerRLEnv(RoboTwinRLEnv):
    def __init__(self, task_name, task_reward=None, **kwargs):
        if task_name != "beat_block_hammer":
            raise ValueError("BeatBlockHammerRLEnv is only for task_name=beat_block_hammer")
        super().__init__(task_name=task_name, **kwargs)
        self._hammer_reward = (
            BeatBlockHammerReward(**dict(task_reward or {}))
            if self.reward_use_task_progress_fallback and self.reward_mode != "sparse_success"
            else None
        )
        self._task_progress = {}

    def _current_progress_value(self):
        hook = getattr(self.task_env, "stage_reward", None)
        if callable(hook):
            try:
                return float(hook())
            except Exception:
                pass
        if self._hammer_reward is None:
            return 0.0
        self._task_progress = self._hammer_reward.evaluate(self.task_env)
        return self._task_progress["progress"]

    def _current_stage_reward(self):
        if callable(getattr(self.task_env, "stage_reward", None)):
            return super()._current_stage_reward()
        return self._current_progress_value()

    def _finish_reset(self, episode_info):
        self._task_progress = {}
        if self._hammer_reward is not None:
            self._hammer_reward.reset(self.task_env)
        return super()._finish_reset(episode_info)

    def step(self, action_chunk):
        observation, reward, terminated, truncated, info = super().step(action_chunk)
        if self._task_progress and self.reward_mode != "sparse_success":
            info["task_progress"] = dict(self._task_progress)
        return observation, reward, terminated, truncated, info

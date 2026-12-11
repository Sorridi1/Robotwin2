"""Hammer reward integration without a renderer or planner."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from fpopp.robotwin_hammer_env import BeatBlockHammerRLEnv, BeatBlockHammerReward, REWARD_SOURCE
from fpopp.runtime import POLICY_ROOT
from fpopp.workspace import source_fingerprint


class HammerTask:
    def __init__(self):
        self.hammer = SimpleNamespace(
            actor=object(), get_contact_point=lambda *args: SimpleNamespace(p=self.handle),
            get_functional_point=lambda *args: SimpleNamespace(p=self.head),
        )
        self.block = SimpleNamespace(get_functional_point=lambda *args: SimpleNamespace(p=self.target))
        self.fingers = [object(), object()]
        links = [SimpleNamespace(entity=entity, get_name=lambda i=i: f"finger_{i}")
                 for i, entity in enumerate(self.fingers)]
        self.robot = SimpleNamespace(
            right_entity=SimpleNamespace(get_links=lambda: links),
            right_fix_gripper_name=["finger_0", "finger_1"], right_gripper=[],
            get_right_tcp_pose=lambda: [*self.tcp, 1, 0, 0, 0],
            get_right_gripper_val=lambda: self.opening,
        )
        self.scene = SimpleNamespace(get_contacts=lambda: self.contacts)
        self.info = {"info": {}}
        self.step_lim = 400
        self.setup_demo()

    def setup_demo(self, **kwargs):
        self.handle = np.array([0.0, -0.06, 0.783])
        self.head = np.array([0.06, -0.06, 0.783])
        self.target = np.array([0.20, 0.08, 0.785])
        self.tcp = self.handle + np.array([0.0, -0.25, 0.10])
        self.opening, self.contacts = 1.0, []
        self.eval_success, self.take_action_cnt = False, 0

    def take_action(self, action, **kwargs):
        self.take_action_cnt += 1
        self.tcp = self.handle.copy()
        if action[0] >= 1:
            self.opening = 0.0
            self.contacts = [SimpleNamespace(
                points=[object()], bodies=[SimpleNamespace(entity=self.hammer.actor),
                                           SimpleNamespace(entity=finger)],
            ) for finger in self.fingers]
        if action[0] >= 2:
            self.head = self.target.copy()
            self.eval_success = True

    def get_obs(self):
        return {"joint_action": {"vector": np.zeros(14, dtype=np.float32)},
                "pointcloud": np.zeros((1024, 6), dtype=np.float32)}

    def close_env(self, **kwargs):
        pass


def make_env(monkeypatch, **kwargs):
    monkeypatch.chdir(Path.cwd())  # Restore the cwd changed by RoboTwin's constructor.
    task = HammerTask()
    monkeypatch.setattr("maniflow.env.robotwin.robotwin_rl_env._task_env", lambda name: task)
    options = dict(task_config="demo_messy_ur5", reward_mode="ant_style",
                   reward_success_bonus=1.5, reward_ctrl_cost_weight=0.0,
                   scene_validation={"mode": "none"})
    options.update(kwargs)
    return BeatBlockHammerRLEnv("beat_block_hammer", **options)


def test_shared_reward_identity_and_chunk_success(monkeypatch):
    assert Path(inspect.getfile(BeatBlockHammerReward)).resolve() == REWARD_SOURCE.resolve()
    env = make_env(monkeypatch)
    try:
        env.reset()
        initial = env._last_progress_value
        actions = np.zeros((5, 14), dtype=np.float32)
        actions[:, 0] = np.arange(5)
        obs, reward, terminated, truncated, info = env.step(actions)
        assert terminated and not truncated
        assert reward == pytest.approx(1.0 - initial + 1.5)
        assert info["reward_success"] == 1.5
        assert info["executed_action_steps"] == 3
        assert info["task_progress"]["progress"] == 1.0
        assert obs["point_cloud"].shape == (2, 1024, 6)
        assert env.step(actions)[1] == 0.0
        env.reset()
        assert env._last_progress_value == pytest.approx(initial)
    finally:
        env.close()


@pytest.mark.parametrize("options", [{"reward_mode": "sparse_success"},
                                    {"reward_use_task_progress_fallback": False}])
def test_fallback_switch_and_timeout(monkeypatch, options):
    env = make_env(monkeypatch, **options)
    try:
        assert env._hammer_reward is None
        env.reset()
        env.task_env.step_lim = 1
        _, reward, terminated, truncated, info = env.step(np.zeros((2, 14)))
        assert reward == 0.0 and not terminated and truncated
        assert info["executed_action_steps"] == 1
    finally:
        env.close()


def test_other_tasks_keep_the_existing_environment():
    with pytest.raises(ValueError, match="only for"):
        BeatBlockHammerRLEnv("place_empty_cup")
    original = OmegaConf.load(POLICY_ROOT / "configs/fpopp_robotwin2.yaml")
    assert original.env._target_ == "maniflow.env.robotwin.robotwin_rl_env.RoboTwinRLEnv"


def test_hammer_profile_and_shared_source_fingerprint(tmp_path):
    from train import parse_config
    cfg, _ = parse_config([
        "--config", str(POLICY_ROOT / "configs/fpopp_beat_block_hammer.yaml"),
        "--output-dir", str(tmp_path / "new-run"), "--dry-run",
    ])
    assert cfg.task_name == "beat_block_hammer" and cfg.state_key == "ema_model"
    assert cfg.env._target_ == "fpopp.robotwin_hammer_env.BeatBlockHammerRLEnv"
    assert cfg.max_iterations == 100 and cfg.total_action_steps == 400000
    assert cfg.actor.intermediate_clip == 3.0 and cfg.actor.final_action_clip == 1.0
    assert cfg.validation.interval == 20 and cfg.validation.episodes == 100
    assert cfg.validation.scene_selection == "expert"
    assert cfg.validation.seed_file.endswith("eval_scene_seeds_fixedlight_1030.json")
    assert cfg.rollout.start_seed == 1000000
    assert "policy/RAFE/ManiFlow/maniflow/env/robotwin/beat_block_hammer_reward.py" in source_fingerprint(cfg.task_name)

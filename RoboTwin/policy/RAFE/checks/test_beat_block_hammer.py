"""CPU reward and wrapper contract checks, with no renderer or planner."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hydra
import numpy as np
from omegaconf import OmegaConf

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT / "ManiFlow"))

from maniflow.env.robotwin.beat_block_hammer_reward import BeatBlockHammerReward
from maniflow.env.robotwin.robotwin_rl_env import RoboTwinRLEnv


class Entity:
    def __init__(self, name):
        self.name = name

    def get_name(self):
        return self.name


class FakeTask:
    def __init__(self, side=1):
        self.side = side
        self.robot = SimpleNamespace()
        self.fingers = {}
        for arm in ("left", "right"):
            # Deliberately duplicate names across arms, as in the real UR5s.
            entities = [Entity("finger_left"), Entity("finger_right")]
            self.fingers[arm] = entities
            links = [SimpleNamespace(entity=entity, get_name=entity.get_name) for entity in entities]
            setattr(self.robot, f"{arm}_entity", SimpleNamespace(get_links=lambda links=links: links))
            setattr(self.robot, f"{arm}_fix_gripper_name", [entity.name for entity in entities])
            setattr(self.robot, f"{arm}_gripper", [])
            setattr(self.robot, f"get_{arm}_tcp_pose", lambda: [*self.tcp, 1, 0, 0, 0])
            setattr(self.robot, f"get_{arm}_gripper_val", lambda: self.opening)
        self.hammer = SimpleNamespace(
            actor=Entity("hammer"),
            get_contact_point=lambda index, ret: SimpleNamespace(p=self.handle),
            get_functional_point=lambda index, ret: SimpleNamespace(p=self.head),
        )
        self.block = SimpleNamespace(get_functional_point=lambda index, ret: SimpleNamespace(p=self.target))
        self.scene = SimpleNamespace(get_contacts=lambda: self.contacts)
        self.info = {"info": {}}
        self.step_lim = 400
        self.setup_demo()

    def setup_demo(self, **kwargs):
        self.target = np.array([self.side * 0.2, 0.08, 0.785])
        self.handle = np.array([0.0, -0.06, 0.783])
        self.head = np.array([0.06, -0.06, 0.783])
        self.tcp = self.handle + np.array([0.0, -0.25, 0.1])
        self.opening = 1.0
        self.contacts = []
        self.eval_success = False
        self.take_action_cnt = 0

    def touch(self, arm=None, count=2):
        arm = arm or ("left" if self.side < 0 else "right")
        self.contacts = [SimpleNamespace(
            bodies=[SimpleNamespace(entity=self.hammer.actor), SimpleNamespace(entity=finger)],
            points=[SimpleNamespace()],
        ) for finger in self.fingers[arm][:count]]

    def take_action(self, action, action_type="qpos"):
        self.take_action_cnt += 1
        stage = int(action[0])
        if stage >= 0:
            self.tcp = self.handle.copy()
        if stage >= 1:
            self.opening = 0.0
            self.touch()
        if stage >= 2:
            self.handle[2] = 0.853
            self.head[2] = 0.853
            self.tcp = self.handle.copy()
        if stage >= 3:
            self.head = self.target + np.array([0.0, 0.0, 0.06])
        if stage >= 4:
            self.head = self.target.copy()
            self.handle[2] = 0.803
            self.tcp = self.handle.copy()
            self.eval_success = True

    def get_obs(self):
        return {"joint_action": {"vector": np.zeros(14, dtype=np.float32)},
                "pointcloud": np.zeros((1024, 6), dtype=np.float32)}

    def close_env(self, **kwargs):
        pass


class HammerRewardTest(unittest.TestCase):
    def test_stages_increase_and_stationary_state_has_no_increment(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                task = FakeTask(side)
                reward = BeatBlockHammerReward()
                reward.reset(task)
                values = [reward.evaluate(task)["progress"]]
                for stage in range(5):
                    task.take_action([stage])
                    metrics = reward.evaluate(task)
                    self.assertEqual(metrics["arm"], "left" if side < 0 else "right")
                    values.append(metrics["progress"])
                    self.assertEqual(reward.evaluate(task)["progress"], values[-1])
                self.assertTrue(np.all(np.diff(values) > 0), values)
                self.assertEqual(values[-1], 1.0)

    def test_transport_needs_selected_arm_contact_and_current_grasp(self):
        task = FakeTask()
        reward = BeatBlockHammerReward()
        reward.reset(task)
        task.take_action([3])
        held = reward.evaluate(task)
        task.touch(arm="left")  # Same names, different articulation.
        wrong_arm = reward.evaluate(task)
        self.assertEqual(wrong_arm["held"], 0)
        self.assertEqual(wrong_arm["alignment"], 0)
        task.touch(count=1)
        self.assertEqual(reward.evaluate(task)["held"], 0)
        task.touch()
        task.opening = 1.0
        self.assertEqual(reward.evaluate(task)["held"], 0)
        task.opening = 0.0
        task.contacts = []
        task.head = task.target.copy()
        dropped = reward.evaluate(task)
        self.assertLess(dropped["progress"], held["progress"])
        self.assertEqual(dropped["strike"], 0)

    def test_reset_and_table_height_translation(self):
        task = FakeTask()
        reward = BeatBlockHammerReward()
        reward.reset(task)
        task.take_action([2])
        reference = reward.evaluate(task)["progress"]
        task.setup_demo()
        task.target[2] += 0.13
        task.handle[2] += 0.13
        task.head[2] += 0.13
        reward.reset(task)
        task.handle[2] += 0.07
        task.head[2] += 0.07
        task.tcp = task.handle.copy()
        task.opening = 0.0
        task.touch()
        self.assertAlmostEqual(reward.evaluate(task)["progress"], reference)
        reward.reset(task)
        self.assertEqual(reward.evaluate(task)["lift"], 0.0)

    def test_invalid_state_fails_instead_of_silently_zeroing_reward(self):
        with self.assertRaises(ValueError):
            BeatBlockHammerReward(lift_height=0)
        task = FakeTask()
        reward = BeatBlockHammerReward()
        reward.reset(task)
        task.head[0] = np.nan
        with self.assertRaises(ValueError):
            reward.evaluate(task)


class HammerWrapperTest(unittest.TestCase):
    def make_env(self, mode="ant_style", **kwargs):
        with patch("maniflow.env.robotwin.robotwin_rl_env._task_env", return_value=FakeTask()):
            env = RoboTwinRLEnv(
                "beat_block_hammer", task_config="demo_messy_ur5", reward_mode=mode,
                reward_ctrl_cost_weight=0.0, reward_success_bonus=1.5,
                scene_validation={"mode": "none"}, **kwargs,
            )
        self.addCleanup(lambda: __import__("os").chdir(env._prev_cwd))
        self.addCleanup(env.close)
        return env

    def test_chunk_reward_telescopes_stops_on_success_and_reset_clears_state(self):
        env = self.make_env()
        env.reset(seed=100000)
        initial = env._last_progress_value
        actions = np.zeros((8, 14), dtype=np.float32)
        actions[:, 0] = np.arange(8)
        obs, total, terminated, truncated, info = env.step(actions)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["executed_action_steps"], 5)
        self.assertEqual(obs["point_cloud"].shape, (2, 1024, 6))
        self.assertAlmostEqual(info["reward_forward"], 1.0 - initial)
        self.assertEqual(info["reward_success"], 1.5)
        self.assertAlmostEqual(total, sum(info["raw_rewards"]))
        self.assertAlmostEqual(total, 1.0 - initial + 1.5)
        self.assertEqual(info["task_progress"]["progress"], 1.0)
        self.assertEqual(env.step(actions)[1], 0.0)
        env.reset(seed=100001)
        self.assertFalse(env._success_seen)
        self.assertAlmostEqual(env._last_progress_value, initial)

    def test_stationary_and_regressing_actions(self):
        env = self.make_env()
        env.reset()
        actions = np.zeros((1, 14), dtype=np.float32)
        self.assertGreater(env.step(actions)[1], 0)
        self.assertEqual(env.step(actions)[1], 0)
        # Return to the initial state without resetting the wrapper potential.
        env.task_env.setup_demo()
        actions[0, 0] = -1
        self.assertLess(env.step(actions)[1], 0)

    def test_stage_delta_sparse_fallback_switch_and_timeout(self):
        for mode in ("stage_delta", "sparse_success"):
            with self.subTest(mode=mode):
                env = self.make_env(mode)
                env.reset()
                actions = np.zeros((5, 14), dtype=np.float32)
                actions[:, 0] = np.arange(5)
                total = env.step(actions)[1]
                self.assertGreater(total, 0)
                if mode == "sparse_success":
                    self.assertEqual(total, 1.0)
        env = self.make_env(reward_use_task_progress_fallback=False)
        env.reset()
        env.task_env.step_lim = 1
        _, total, terminated, truncated, info = env.step(np.zeros((2, 14)))
        self.assertEqual(total, 0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["executed_action_steps"], 1)

    def test_task_config_composes_and_uses_the_hammer_baseline(self):
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        with hydra.initialize_config_dir(
            config_dir=str(POLICY_ROOT / "ManiFlow/maniflow/config"), version_base="1.2",
        ):
            cfg = hydra.compose(config_name="reinflow_rl_pointcloud_robotwin2_beat_block_hammer")
        self.assertTrue(cfg.rl.noise_guidance.enabled)
        self.assertEqual(cfg.task_name, "beat_block_hammer")
        self.assertIn("beat_block_hammer-", cfg.task.dataset.zarr_path)
        self.assertEqual(cfg.rl.eval.baseline_checkpoint, cfg.rl.pretrained_checkpoint_path)
        self.assertEqual(cfg.rl.eval.policy_name, "RAFE")
        self.assertEqual(cfg.rl.env.task_reward.min_grasp_contacts, 2)


class TaskRewardRoutingTest(unittest.TestCase):
    def make_env(self, task_name, task):
        module = "maniflow.env.robotwin.robotwin_rl_env"
        with patch(f"{module}._task_env", return_value=task), patch(
            f"{module}.BeatBlockHammerReward",
            side_effect=AssertionError("Other tasks must not construct the hammer reward"),
        ):
            env = RoboTwinRLEnv(
                task_name, task_config="demo_messy_ur5", reward_mode="ant_style",
                reward_ctrl_cost_weight=0.0, scene_validation={"mode": "none"},
            )
        self.addCleanup(lambda: __import__("os").chdir(env._prev_cwd))
        self.addCleanup(env.close)
        self.assertIsNone(env._hammer_reward)
        return env

    def test_place_empty_cup_retains_its_distance_and_lift_reward(self):
        task = FakeTask()
        cup = np.array([0.0, 0.0, 0.80])
        coaster = np.array([0.20, 0.0, 0.76])
        task.cup = SimpleNamespace(get_functional_point=lambda *args: SimpleNamespace(p=cup))
        task.coaster = SimpleNamespace(get_functional_point=lambda *args: SimpleNamespace(p=coaster))
        env = self.make_env("place_empty_cup", task)
        env.reset()
        self.assertAlmostEqual(env._last_progress_value, 0.10, places=5)
        # Halfway to the coaster and lifted 4 cm: original potential becomes 0.40.
        cup[:] = [0.10, 0.0, 0.84]
        _, reward, _, _, info = env.step(np.zeros((1, 14)))
        self.assertAlmostEqual(reward, 0.30, places=5)
        self.assertNotIn("task_progress", info)
        self.assertAlmostEqual(env.step(np.zeros((1, 14)))[1], 0.0, places=5)

    def test_existing_task_stage_reward_still_takes_priority(self):
        task = FakeTask()
        stage = [0.5]
        task.stage_reward = lambda: stage[0]
        env = self.make_env("place_empty_cup", task)
        # No cup/coaster attributes: this also verifies the fallback is not used.
        with patch.object(env, "_place_empty_cup_progress_value", side_effect=AssertionError):
            env.reset()
            stage[0] = 0.75
            self.assertAlmostEqual(env.step(np.zeros((1, 14)))[1], 0.25)

    def test_other_task_does_not_receive_hammer_progress(self):
        env = self.make_env("press_stapler", FakeTask())
        env.reset()
        _, reward, _, _, info = env.step(np.zeros((1, 14)))
        self.assertEqual(reward, 0.0)
        self.assertNotIn("task_progress", info)


if __name__ == "__main__":
    unittest.main()

"""CPU checks for two-arm reward shaping, task routing and rollout seed ranges."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT / "ManiFlow"))

from maniflow.common.task_progress_metrics import summarize_task_progress
from maniflow.env.robotwin.lift_pot_reward import LiftPotReward
from maniflow.env.robotwin.robotwin_rl_env import RoboTwinRLEnv
from maniflow.model.rl.ppo_maniflow_pointcloud import PPOManiFlowPointcloud
from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import TrainReinFlowRLRoboTwinWorkspace
from script.eval_seed_bank import SharedTrainingSeedBank


class PotTask:
    def __init__(self):
        self.pot_link = SimpleNamespace(entity=SimpleNamespace(per_scene_id=1))
        self.pot = SimpleNamespace(
            get_pose=lambda: SimpleNamespace(p=self.position, q=self.quaternion),
            get_contact_point=lambda index, ret="list": SimpleNamespace(
                p=self.handle(index), q=[2**-0.5, 2**-0.5, 0, 0],
            ),
            link_dict={"pot": self.pot_link},
        )
        self.robot = SimpleNamespace()
        self.fingers = []
        for index, arm in enumerate(("left", "right")):
            setattr(self.robot, f"get_{arm}_tcp_pose", lambda index=index: [*self.tcp[index], *self.tcp_quat[index]])
            setattr(self.robot, f"get_{arm}_gripper_val", lambda index=index: self.opening[index])
            finger = SimpleNamespace(entity=SimpleNamespace(per_scene_id=index + 2, name="finger_left"))
            self.fingers.append(finger)
            setattr(self.robot, f"{arm}_entity", SimpleNamespace(find_link_by_name=lambda name, link=finger: link))
            setattr(self.robot, f"{arm}_fix_gripper_name", ["finger_left"])
        self.scene = SimpleNamespace(get_contacts=lambda: self.contacts)
        self.info = {"info": {}}
        self.step_lim = 200
        self.setup_demo()

    def handle(self, index):
        return self.position + np.array([-0.10 if index == 0 else 0.10, 0.0, 0.0])

    def setup_demo(self, **kwargs):
        self.position = np.array([0.0, 0.0, 0.75])
        self.quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        self.tcp = [self.handle(i) + np.array([0.0, -0.25, 0.10]) for i in range(2)]
        self.tcp_quat = [[1, 0, 0, 0], [1, 0, 0, 0]]
        self.opening = [1.0, 1.0]
        self.contacts = []
        self.eval_success = False
        self.take_action_cnt = 0

    def take_action(self, action, **kwargs):
        self.take_action_cnt += 1
        if action[0] >= 1:
            self.opening = [0.0, 0.0]
        if action[0] >= 2:
            self.position[2] = 0.79
        if action[0] >= 3:
            self.position[2] = 0.835
            self.eval_success = True
        self.tcp = [self.handle(i) for i in range(2)]
        self.contacts = [self.finger_contact(i, i) for i in range(2) if self.opening[i] <= 0.25]

    def finger_contact(self, arm, handle):
        return SimpleNamespace(
            bodies=[self.fingers[arm], self.pot_link],
            points=[SimpleNamespace(position=self.handle(handle), impulse=np.ones(3))],
        )

    def get_obs(self):
        return {"joint_action": {"vector": np.zeros(14, dtype=np.float32)},
                "pointcloud": np.zeros((1024, 6), dtype=np.float32)}

    def close_env(self, **kwargs):
        pass


def compose_config(name="reinflow_rl_pointcloud_robotwin2_lift_pot", overrides=None):
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with hydra.initialize_config_dir(
        config_dir=str(POLICY_ROOT / "ManiFlow/maniflow/config"), version_base="1.2",
    ):
        return hydra.compose(config_name=name, overrides=overrides or [])


class PotRewardTest(unittest.TestCase):
    def setUp(self):
        self.task = PotTask()
        self.reward = LiftPotReward()
        self.reward.reset(self.task)

    def advance(self, stage=0):
        self.task.take_action([stage])
        return self.reward.evaluate(self.task)

    def ready(self):
        self.reward.evaluate(self.task)
        self.task.opening = [0.5, 0.5]
        for _ in range(2):
            self.assertEqual(self.advance()["both_ready"], 0.0)
        self.assertEqual(self.advance()["both_ready"], 1.0)

    def test_ready_synchronized_grasp_lift_and_success(self):
        self.ready()
        first = self.advance(1)
        self.assertEqual(first["synchronized_close"], 1.0)
        self.assertEqual(first["grasp"], 0.5)
        self.assertEqual(first["dual_hold"], 0.0)
        self.assertEqual(self.reward.evaluate(self.task), first)
        second = self.advance(1)
        self.assertGreater(second["progress"], first["progress"])
        self.assertEqual(second["dual_hold"], 1.0)
        lifted = self.advance(2)
        self.assertAlmostEqual(lifted["lift"], 0.5)
        self.assertGreater(lifted["progress"], second["progress"])
        self.assertEqual(self.advance(3)["progress"], 1.0)

    def test_unilateral_close_outside_sync_window_still_allows_physical_recovery(self):
        self.ready()
        self.task.opening[1] = 0.0
        for _ in range(4):
            result = self.advance()
        self.assertEqual(result["right_hold"], 1.0)
        self.assertEqual(result["left_grasp"], 0.0)
        self.assertEqual(result["lift"], 0.0)
        self.advance(2)
        result = self.advance(2)
        self.assertEqual(result["synchronized_close"], 0.0)
        self.assertEqual(result["dual_hold"], 1.0)
        self.assertGreater(result["lift"], 0.0)

    def test_one_step_close_delay_is_synchronized(self):
        self.ready()
        self.task.opening[1] = 0.0
        self.assertEqual(self.advance()["synchronized_close"], 0.0)
        self.assertEqual(self.advance(1)["synchronized_close"], 1.0)

    def test_empty_close_and_contact_on_wrong_handle_do_not_unlock_lift(self):
        self.ready()
        for _ in range(2):
            self.task.take_action([2])
            self.task.contacts = [self.task.finger_contact(0, 1), self.task.finger_contact(1, 1)]
            result = self.reward.evaluate(self.task)
        self.assertEqual(result["right_hold"], 1.0)
        self.assertEqual(result["left_hold"], 0.0)
        self.assertEqual(result["lift"], 0.0)
        self.assertEqual(result["unilateral_lift"], 1.0)

    def test_early_closure_does_not_earn_sync_and_alignment_is_per_hand(self):
        self.reward.evaluate(self.task)
        self.task.tcp_quat[0] = [2**-0.5, 2**-0.5, 0, 0]
        for _ in range(3):
            result = self.advance()
        self.assertEqual(result["left_ready"], 0.0)
        self.assertEqual(result["right_ready"], 1.0)
        self.task.tcp_quat[0] = [1, 0, 0, 0]
        result = self.advance(1)
        self.assertEqual(result["both_ready"], 0.0)
        self.assertEqual(result["synchronized_close"], 0.0)
        self.assertEqual(result["grasp"], 0.0)

    def test_tilt_and_release_remove_progress(self):
        self.ready()
        self.advance(1)
        self.advance(1)
        upright = self.advance(2)
        self.task.quaternion = np.array([0.0, 1.0, 0.0, 0.0])
        tipped = self.advance()
        self.assertEqual(tipped["upright"], -1.0)
        self.assertEqual(tipped["lift"], 0.0)
        self.assertLess(tipped["progress"], upright["progress"])
        self.task.quaternion = np.array([2.0, 0.0, 0.0, 0.0])
        self.assertEqual(self.advance(), upright)
        self.task.opening = [1.0, 1.0]
        released = self.advance()
        self.assertEqual(released["grasp"], 0.0)
        self.assertLess(released["progress"], upright["progress"])

    def test_height_is_normalized_from_each_episode_start(self):
        self.task.position[2] = 0.70
        self.reward.reset(self.task)
        self.task.take_action([1])
        self.task.position[2] = (0.70 + 0.83) / 2
        self.task.tcp = [self.task.handle(i) for i in range(2)]
        self.assertAlmostEqual(self.reward.evaluate(self.task)["height_progress"], 0.5)
        self.reward.reset(self.task)
        self.assertEqual(self.reward.evaluate(self.task)["height_progress"], 0.0)

    def test_official_success_is_authoritative(self):
        self.task.eval_success = True
        self.assertEqual(self.reward.evaluate(self.task)["progress"], 1.0)

    def test_invalid_values_raise(self):
        for options in ({"min_lift_height": 0}, {"reach_scale": np.nan}):
            with self.assertRaises(ValueError):
                LiftPotReward(**options)
        self.task.quaternion[:] = 0.0
        with self.assertRaises(ValueError):
            self.reward.evaluate(self.task)
        self.task.quaternion[:] = [1, 0, 0, 0]
        self.task.position[2] = np.nan
        with self.assertRaises(ValueError):
            self.reward.evaluate(self.task)


class PotActionSmoothnessTest(unittest.TestCase):
    def test_regularizer_shares_ode_and_ignores_grippers_and_unexecuted_prefix(self):
        actor = PPOManiFlowPointcloud.__new__(PPOManiFlowPointcloud)
        torch.nn.Module.__init__(actor)
        actor.base_actor = actor.actor_old = SimpleNamespace()
        actor.horizon, actor.action_dim = 5, 14
        actor.n_obs_steps, actor.n_action_steps = 2, 4
        actions = torch.zeros(1, 5, 14)
        actions[0, 0] = 100
        actions[0, 1:, 6] = torch.tensor([0, 10, 0, 10])
        actions[0, 1:, 13] = -actions[0, 1:, 6]
        actions[0, 1:, 7] = torch.tensor([0, 1, 2, 3])
        actions.requires_grad_()
        obs = {"agent_pos": torch.zeros(1, 2, 14)}
        with patch.object(PPOManiFlowPointcloud, "device", torch.device("cpu")), patch.object(
            PPOManiFlowPointcloud, "dtype", torch.float32,
        ), patch.object(actor, "_deterministic_normalized_action", return_value=actions) as ode:
            bc, smooth = actor._action_regularization_losses(obs, use_bc_loss=True, use_smoothness=True)
            self.assertEqual(ode.call_count, 2)
            self.assertIs(ode.call_args_list[0].kwargs["initial_x"], ode.call_args_list[1].kwargs["initial_x"])
            self.assertEqual(float(bc), 0.0)
            self.assertEqual(float(smooth), 0.0)
            with torch.no_grad():
                actions[0, 2, 0] = 1
            _, smooth = actor._action_regularization_losses(obs, use_bc_loss=False, use_smoothness=True)
            smooth.backward()
            self.assertGreater(float(smooth), 0.0)
            self.assertGreater(float(actions.grad[..., 0].abs().sum()), 0.0)
            self.assertEqual(float(actions.grad[..., [6, 13]].abs().sum()), 0.0)


class PotWrapperTest(unittest.TestCase):
    def make_env(self, **kwargs):
        module = "maniflow.env.robotwin.robotwin_rl_env"
        options = dict(reward_mode="ant_style", reward_ctrl_cost_weight=0.0, reward_success_bonus=1.5,
                       scene_validation={"mode": "none"})
        options.update(kwargs)
        with patch(f"{module}._task_env", return_value=PotTask()), patch(
            f"{module}.BeatBlockHammerReward", side_effect=AssertionError("Wrong task reward"),
        ):
            env = RoboTwinRLEnv("lift_pot", task_config="demo_messy_ur5", **options)
        self.addCleanup(lambda: os.chdir(env._prev_cwd))
        self.addCleanup(env.close)
        self.assertIsNone(env._hammer_reward)
        return env

    def test_chunk_reward_success_once_and_reset(self):
        env = self.make_env()
        env.reset()
        initial = env._last_progress_value
        actions = np.zeros((8, 14), dtype=np.float32)
        actions[:, 0] = np.arange(8)
        obs, total, terminated, truncated, info = env.step(actions)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["executed_action_steps"], 4)
        self.assertAlmostEqual(total, 1.0 - initial + 1.5)
        self.assertEqual(info["reward_success"], 1.5)
        self.assertEqual(info["task_progress"]["progress"], 1.0)
        self.assertEqual(obs["agent_pos"].shape, (2, 14))
        self.assertEqual(env.step(actions)[1], 0.0)
        env.reset()
        self.assertFalse(env._success_seen)
        self.assertAlmostEqual(env._last_progress_value, initial)

    def test_stationary_drop_and_timeout(self):
        env = self.make_env()
        env.reset()
        action = np.zeros((1, 14), dtype=np.float32)
        action[0, 0] = 2
        self.assertGreater(env.step(action)[1], 0.0)
        env.step(action)
        self.assertGreater(env.step(action)[1], 0.0)  # Contact persists for two stable steps.
        self.assertEqual(env.step(action)[1], 0.0)
        env.task_env.opening[1] = 1.0
        action[0, 0] = 0
        self.assertLess(env.step(action)[1], 0.0)
        env.reset()
        env.task_env.step_lim = 1
        _, _, terminated, truncated, info = env.step(np.zeros((8, 14)))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["executed_action_steps"], 1)

    def test_sparse_stage_and_fallback_switch(self):
        for mode in ("sparse_success", "stage_delta"):
            env = self.make_env(reward_mode=mode)
            env.reset()
            initial = env._last_progress_value
            action = np.full((1, 14), 3, dtype=np.float32)
            total = env.step(action)[1]
            self.assertAlmostEqual(total, 1.0 if mode == "sparse_success" else 1.0 - initial)
        env = self.make_env(reward_use_task_progress_fallback=False)
        env.reset()
        self.assertIsNone(env._pot_reward)
        self.assertEqual(env.step(np.zeros((1, 14)))[1], 0.0)

    def test_native_stage_hook_keeps_priority(self):
        env = self.make_env()
        stage = [0.25]
        env.task_env.stage_reward = lambda: stage[0]
        env.reset()
        stage[0] = 0.50
        with patch.object(env._pot_reward, "evaluate", side_effect=AssertionError):
            self.assertAlmostEqual(env.step(np.zeros((1, 14)))[1], 0.25)

    def test_fixed_pool_replays_each_seed_and_restores_cursor(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        config = {"scene_validation": {"mode": "expert"}, "expert_seed_cache_dir": temp.name}
        verifier = self.make_env(expert_seed_cache_mode="readwrite", **config)
        options = {**config, "training_scene_seeds": [500, 501, 502],
                   "training_scene_fingerprint": verifier.scene_fingerprint}
        env = self.make_env(**options)

        def sample(env, n):
            with patch.object(env, "validate_seed", side_effect=AssertionError("Repeated expert validation")):
                seeds = []
                for _ in range(n):
                    env.reset()
                    validation = env.last_reset_info["validation"]
                    self.assertEqual(validation["validation_mode"], "expert_pool")
                    seeds.append(validation["accepted_seed"])
                return seeds

        first = sample(env, 4)
        resumed = self.make_env(start_seed=env.next_seed, **options)
        rest = sample(env, 5)
        self.assertEqual(sample(resumed, 5), rest)
        sequence = first + rest
        for offset in range(0, len(sequence), 3):
            self.assertEqual(set(sequence[offset:offset + 3]), {500, 501, 502})


class PotConfigurationTest(unittest.TestCase):
    def test_preset_uses_pot_assets_and_independent_seeds(self):
        cfg = compose_config(overrides=["training.seed=0"])
        self.assertEqual(cfg.task_name, "lift_pot")
        self.assertTrue(cfg.rl.noise_guidance.enabled)
        self.assertFalse(cfg.rl.ppo.downweight_actor_update_on_low_success)
        self.assertEqual(cfg.rl.action_smoothness.coeff, 0.05)
        self.assertIn("lift_pot-", cfg.rl.pretrained_checkpoint_path)
        self.assertIn("lift_pot-", cfg.task.dataset.zarr_path)
        self.assertEqual(cfg.rl.eval.baseline_checkpoint, cfg.rl.pretrained_checkpoint_path)
        self.assertTrue(cfg.rl.eval.scene_seed_file.endswith("eval_scene_seeds.json"))
        self.assertEqual(cfg.rl.rollout.start_seed, 1000000)

    def capture_env_configs(self, cfg, cursors=None):
        work = TrainReinFlowRLRoboTwinWorkspace.__new__(TrainReinFlowRLRoboTwinWorkspace)
        work.cfg = cfg
        work.cfg.rl.rollout.backend = "serial"
        work.cfg.rl.rollout.n_envs = 2
        work.training_scene_pool = work._load_training_scene_pool()
        work.training_seed_cursors = [0, 0]
        with patch("maniflow.workspace.train_reinflow_rl_robotwin2_workspace.SerialEnvPool",
                   side_effect=lambda configs: SimpleNamespace(configs=configs)):
            return work._make_envs(start_seeds=cursors).configs

    def test_rollout_seed_selection_and_existing_defaults(self):
        configs = self.capture_env_configs(compose_config(overrides=["training.seed=1"]))
        self.assertEqual([c["start_seed"] for c in configs], [2000000, 2010000])
        configs = self.capture_env_configs(compose_config(), cursors=[1000017, 1010023])
        self.assertEqual([c["start_seed"] for c in configs], [1000017, 1010023])
        original = compose_config("reinflow_rl_pointcloud_robotwin2_beat_block_hammer",
                                  ["training.seed=0"])
        configs = self.capture_env_configs(original)
        self.assertEqual([c["start_seed"] for c in configs], [100000, 101000])

    def test_task_metrics_accept_different_reward_schemas(self):
        summary = summarize_task_progress([
            {"task_progress": {"progress": 0.2, "stability": 0.3}},
            {"task_progress": {"progress": 0.4, "stability": 0.5}},
            {"task_progress": {"arm": "left", "strike": 0.7}}, {},
        ])
        self.assertAlmostEqual(summary["task/progress_mean"], 0.3)
        self.assertAlmostEqual(summary["task/stability_mean"], 0.4)
        self.assertEqual(summary["task/strike_mean"], 0.7)
        self.assertNotIn("task/arm_mean", summary)
        self.assertEqual(summarize_task_progress([{}]), {})

    def test_training_pool_preserves_evaluation_and_partitions_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seeds.json"
            evaluation = {"lift_pot/demo_messy_ur5/expert": {"scenes": [{"seed": 101}]}}
            path.write_text(json.dumps({"version": 1, "cohorts": evaluation}))
            bank = SharedTrainingSeedBank(path, "lift_pot", "demo_messy_ur5")
            with self.assertRaisesRegex(ValueError, "overlap"):
                bank.publish_pool([101, 102], "test-fingerprint")
            seeds = list(range(1000, 1500))
            bank.publish_pool(seeds, "test-fingerprint")
            bank.publish_pool(seeds[:10], "test-fingerprint")
            self.assertEqual(bank.load_pool()["seeds"], seeds)
            self.assertEqual(json.loads(path.read_text())["cohorts"], evaluation)

            cfg = compose_config(overrides=[
                "rl.rollout.training_scene_count=500", f"rl.rollout.training_scene_bank={path}",
            ])
            configs = self.capture_env_configs(cfg, cursors=[12, 34])
            a, b = [set(config["training_scene_seeds"]) for config in configs]
            self.assertEqual((len(a), len(b)), (250, 250))
            self.assertFalse(a.intersection(b))
            self.assertEqual(a.union(b), set(seeds))
            self.assertEqual([config["start_seed"] for config in configs], [12, 34])

    def test_training_replay_matches_prevalidation_fingerprint(self):
        cfg = compose_config(overrides=["rl.rollout.backend=serial", "rl.rollout.n_envs=1"])
        expert = compose_config(overrides=["rl.env.scene_validation.mode=expert"])
        self.addCleanup(os.chdir, os.getcwd())
        with patch("maniflow.env.robotwin.robotwin_rl_env._task_env", return_value=PotTask()):
            verifier = hydra.utils.instantiate(expert.rl.env)
            work = TrainReinFlowRLRoboTwinWorkspace.__new__(TrainReinFlowRLRoboTwinWorkspace)
            work.cfg = cfg
            work.training_scene_pool = {"seeds": [211], "scene_fingerprint": verifier.scene_fingerprint}
            work.training_seed_cursors = [0]
            pool = work._make_envs()
            self.addCleanup(pool.close)
            pool.reset()
            self.assertEqual(pool.last_reset_infos[0]["validation"]["accepted_seed"], 211)


if __name__ == "__main__":
    unittest.main()

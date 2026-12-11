"""CPU regression checks for PPO-to-Actor inference consistency."""

import copy
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest

import dill
import hydra
from omegaconf import OmegaConf
import torch

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT / "ManiFlow"))

from maniflow.common.eval_checkpoint import load_evaluation_config
from maniflow.model.rl.ppo_maniflow_pointcloud import PPOManiFlowPointcloud
from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import TrainReinFlowRLRoboTwinWorkspace


def policy_config(time_mode="relative"):
    return {
        "_target_": "maniflow.policy.maniflow_pointcloud_policy.ManiFlowTransformerPointcloudPolicy",
        "shape_meta": {
            "obs": {"point_cloud": {"shape": [8, 6], "type": "point_cloud"},
                    "agent_pos": {"shape": [14], "type": "low_dim"}},
            "action": {"shape": [14]},
        },
        "horizon": 16, "n_obs_steps": 2, "n_action_steps": 16,
        "num_inference_steps": 2, "n_layer": 1, "n_head": 2, "n_emb": 16,
        "visual_cond_len": 8, "encoder_output_dim": 8,
        "diffusion_timestep_embed_dim": 8, "diffusion_target_t_embed_dim": 8,
        "sample_target_t_mode": time_mode, "use_pc_color": True,
        "pointnet_type": "pointnet", "downsample_points": False,
        "pointcloud_encoder_cfg": {
            "in_channels": 6, "out_channels": 8, "use_layernorm": True,
            "final_norm": "layernorm", "num_points": 8, "pointwise": True,
        },
    }


class ActorExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        # The models log their architecture on construction; keep failures and
        # unittest results visible without repeating that output for each case.
        self.output = io.StringIO()
        self.redirect = redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def make_workspace(self, directory, time_mode="relative", intermediate=0.6, final=0.25):
        cfg = OmegaConf.create({
            "policy": policy_config(time_mode), "training": {"use_ema": False},
            "rl": {"actor": {
                "inference_steps": 10, "ft_denoising_steps": 10,
                "denoised_clip_value": intermediate, "final_action_clip_value": final,
                "account_for_initial_stochasticity": False,
                "min_logprob_denoising_std": 0.01, "max_logprob_denoising_std": 0.04,
            }},
        })
        model = hydra.utils.instantiate(cfg.policy).eval()
        generator = torch.Generator().manual_seed(17)
        model.normalizer.fit({
            "action": torch.randn(32, 16, 14, generator=generator),
            "agent_pos": torch.randn(32, 14, generator=generator),
            "point_cloud": torch.randn(32, 8, 6, generator=generator),
        })
        # Nonzero velocities exercise the full ODE, rather than an initial
        # zero-output DiTX whose final clipping alone could hide a regression.
        with torch.no_grad():
            model.model.final_layer.ffn_final.fc2.weight.normal_(std=0.2)
            model.model.final_layer.ffn_final.fc2.bias.normal_(std=0.2)
        actor = PPOManiFlowPointcloud(model, **OmegaConf.to_container(cfg.rl.actor)).eval()
        workspace = TrainReinFlowRLRoboTwinWorkspace.__new__(TrainReinFlowRLRoboTwinWorkspace)
        workspace.cfg, workspace.model, workspace.ppo_actor = cfg, model, actor
        workspace._output_dir, workspace.itr, workspace.global_step = directory, 7, 120
        observations = {
            "point_cloud": torch.randn(2, 2, 8, 6, generator=generator),
            "agent_pos": torch.randn(2, 2, 14, generator=generator),
        }
        return workspace, observations

    def assert_sampler_matches(self, workspace, observations, cfg, checkpoint):
        restored = hydra.utils.instantiate(cfg.policy).eval()
        payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill, weights_only=False)
        restored.load_state_dict(payload["state_dicts"]["model"], strict=True)
        for seed in (921, 922):
            torch.manual_seed(seed)
            expected = workspace.ppo_actor.get_actions(
                observations, eval_mode=True, save_chains=False, ret_logprob=False,
            )[0]
            torch.manual_seed(seed)
            with torch.no_grad():
                result = restored.predict_action(observations)
            self.assertEqual(tuple(result["action"].shape), (2, 15, 14))
            torch.testing.assert_close(result["action"], expected, rtol=0, atol=0)
            if restored.final_action_clip_value is not None:
                normalized = restored.normalizer["action"].normalize(result["action_pred"])
                self.assertLessEqual(normalized.abs().max().item(), restored.final_action_clip_value + 1e-6)

    def test_export_roundtrip_matches_ten_step_rollout(self):
        for time_mode in ("relative", "absolute"):
            for intermediate, final in ((0.6, 0.25), (None, 0.25), (0.6, None), (None, None)):
                with self.subTest(time_mode=time_mode, intermediate=intermediate, final=final):
                    with tempfile.TemporaryDirectory() as directory:
                        workspace, observations = self.make_workspace(directory, time_mode, intermediate, final)
                        original = OmegaConf.to_container(workspace.cfg, resolve=True)
                        path = workspace.export_actor_checkpoint()
                        cfg, checkpoint = load_evaluation_config(directory, "latest", None)
                        self.assertEqual(str(checkpoint), path)
                        self.assertEqual(cfg.policy.num_inference_steps, 10)
                        self.assertEqual(cfg.policy.denoised_clip_value, intermediate)
                        self.assertEqual(cfg.policy.final_action_clip_value, final)
                        self.assertEqual(OmegaConf.to_container(workspace.cfg, resolve=True), original)
                        self.assert_sampler_matches(workspace, observations, cfg, checkpoint)

    def test_legacy_rl_export_recovers_settings_from_its_own_config(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace, observations = self.make_workspace(directory)
            path = Path(workspace.export_actor_checkpoint())
            payload = torch.load(path, pickle_module=dill, weights_only=False)
            # Legacy exports contain the training policy config without any
            # inference bounds, and may use a different number of PPO steps.
            payload["cfg"] = copy.deepcopy(workspace.cfg)
            torch.save(payload, path, pickle_module=dill)
            cfg, checkpoint = load_evaluation_config(directory, "latest", None)
            self.assertEqual(cfg.policy.num_inference_steps, 10)
            self.assert_sampler_matches(workspace, observations, cfg, checkpoint)

    def test_new_export_uses_runtime_actor_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace, observations = self.make_workspace(directory)
            workspace.ppo_actor.denoised_clip_value = 0.4
            workspace.ppo_actor.final_action_clip_value = 0.15
            workspace.ppo_actor.inference_steps = 3
            workspace.export_actor_checkpoint()
            cfg, checkpoint = load_evaluation_config(directory, "latest", None)
            self.assertEqual(cfg.policy.num_inference_steps, 3)
            self.assertEqual(cfg.policy.denoised_clip_value, 0.4)
            self.assertEqual(cfg.policy.final_action_clip_value, 0.15)
            self.assert_sampler_matches(workspace, observations, cfg, checkpoint)

    def test_sft_checkpoint_retains_unclipped_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace, observations = self.make_workspace(directory, intermediate=None, final=None)
            workspace.ppo_actor.inference_steps = workspace.model.num_inference_steps
            path = Path(directory) / "checkpoints/latest.ckpt"
            path.parent.mkdir()
            torch.save({
                "cfg": OmegaConf.create({"policy": policy_config()}),
                "state_dicts": {"model": workspace.model.state_dict()},
            }, path, pickle_module=dill)
            cfg, checkpoint = load_evaluation_config(directory, "latest", None)
            self.assertNotIn("denoised_clip_value", cfg.policy)
            self.assertNotIn("final_action_clip_value", cfg.policy)
            self.assertEqual(cfg.policy.num_inference_steps, 2)
            self.assert_sampler_matches(workspace, observations, cfg, checkpoint)


if __name__ == "__main__":
    unittest.main()

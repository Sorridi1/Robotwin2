"""CPU checks for checkpoint integrity and interrupted evaluation recovery."""

import errno
import json
import pathlib
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dill
from omegaconf import OmegaConf
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ManiFlow"))

from maniflow.common import checkpoint_io
from maniflow.workspace import train_reinflow_rl_robotwin2_workspace as training


class CheckpointIOTest(unittest.TestCase):
    def test_alias_roundtrip_and_storage_count(self):
        state = {"weight": torch.arange(1024, dtype=torch.float32)}
        payload = {"state_dicts": {"model": state, "ema_model": state}}
        self.assertEqual(checkpoint_io._storage_bytes(payload, set()), 4096)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "latest.ckpt"
            checkpoint_io.atomic_torch_save(payload, path)
            with path.open("rb") as stream:
                restored = torch.load(stream, pickle_module=dill)
            models = restored["state_dicts"]
            self.assertTrue(torch.equal(models["model"]["weight"], state["weight"]))
            self.assertIs(models["model"], models["ema_model"])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_partial_save_preserves_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "latest_rl.ckpt"
            checkpoint_io.atomic_torch_save({"itr": 19}, path)
            before = path.read_bytes()

            def disk_full(payload, stream, **kwargs):
                stream.write(b"partial checkpoint")
                raise OSError(errno.ENOSPC, "simulated disk full")

            with patch.object(checkpoint_io.torch, "save", side_effect=disk_full):
                with self.assertRaises(OSError):
                    checkpoint_io.atomic_torch_save({"itr": 20}, path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_space_check_preserves_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "latest_rl.ckpt"
            path.write_bytes(b"previous checkpoint")
            with patch.object(checkpoint_io.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
                with self.assertRaises(OSError) as result:
                    checkpoint_io.atomic_torch_save({"weight": torch.ones(4)}, path)
            self.assertEqual(result.exception.errno, errno.ENOSPC)
            self.assertEqual(path.read_bytes(), b"previous checkpoint")
            self.assertEqual(list(path.parent.iterdir()), [path])


class PeriodicEvaluationTest(unittest.TestCase):
    def make_workspace(self, directory, **eval_config):
        workspace = training.TrainReinFlowRLRoboTwinWorkspace.__new__(
            training.TrainReinFlowRLRoboTwinWorkspace,
        )
        workspace._output_dir = directory
        workspace.itr, workspace.global_step = 0, 72248
        workspace.best_eval_score, workspace.best_eval_itr = float("-inf"), -1
        workspace.cfg = OmegaConf.create({
            "task_name": "lift_pot", "task_config": "demo_messy_ur5", "expert_data_num": 50,
            "training": {"seed": 0},
            "rl": {
                "ppo": {"num_iterations": 20},
                "eval": {"enabled": True, "interval": 20, **eval_config},
            },
        })
        return workspace

    def test_missing_periodic_evaluation_is_recovered_once(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.make_workspace(directory)
            workspace.itr = 20
            with patch.object(workspace, "run_eval_and_update_best", return_value={
                "eval/exported_actor_success_rate": 0.75,
            }) as evaluate, patch.object(workspace, "save_resume_checkpoint") as save:
                workspace._recover_pending_evaluation()
                workspace._recover_pending_evaluation()
                workspace.itr = 7
                workspace._recover_pending_evaluation()
                evaluate.assert_called_once_with(20, full_eval=True, quick_eval=False)
                save.assert_called_once_with("latest_rl", itr=20)
            rows = (pathlib.Path(directory) / "metrics.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 1)
            self.assertEqual(json.loads(rows[0])["global_step"], 72248)

    def test_quick_and_full_evaluation_use_the_same_prefix_and_only_full_selects_best(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.make_workspace(directory, quick_interval=5, quick_num_episodes=10)
            schedule = {step: workspace._evaluation_due(step) for step in range(1, 21)}
            self.assertEqual({step for step, (full, _) in schedule.items() if full}, {20})
            self.assertEqual({step for step, (_, quick) in schedule.items() if quick}, {5, 10, 15, 20})
            checkpoints = pathlib.Path(directory) / "checkpoints"
            checkpoints.mkdir()

            def export(tag, itr):
                path = checkpoints / f"{tag}.ckpt"
                path.write_text(str(itr))
                return path

            def evaluate(command, **kwargs):
                count = int(command[command.index("--eval_num_episodes") + 1])
                self.assertEqual(count, 10 if workspace.itr == 4 else 100)
                path = pathlib.Path(directory) / "eval_results" / f"epoch_{workspace.itr + 1}"
                path.mkdir(parents=True)
                outcomes = [True] * 7 + [False] * 3 + [True] * (count - 10)
                (path / "_result.txt").write_text(str(sum(outcomes) / count))
                (path / "_scene_selection.json").write_text(json.dumps({
                    "status": "complete", "completed_episodes": count,
                    "episodes": [{"success": success} for success in outcomes],
                }))
                return SimpleNamespace(returncode=0)

            with patch.object(workspace, "export_actor_checkpoint", side_effect=export), patch.object(
                training.subprocess, "run", side_effect=evaluate,
            ) as evaluator:
                workspace.itr = 4
                quick_log = workspace.run_eval_and_update_best(5, full_eval=False, quick_eval=True)
                self.assertEqual(quick_log["eval/quick_success_rate"], 0.7)
                self.assertNotIn("eval/success_rate", quick_log)
                self.assertFalse((checkpoints / "best.ckpt").exists())
                workspace.itr = 19
                full_log = workspace.run_eval_and_update_best(20, full_eval=True, quick_eval=True)
                self.assertEqual(full_log["eval/quick_success_rate"], 0.7)
                self.assertEqual(full_log["eval/success_rate"], 0.97)
                self.assertEqual(workspace.best_eval_itr, 20)
                self.assertEqual((checkpoints / "best.ckpt").read_text(), "20")
                self.assertEqual(evaluator.call_count, 2)

    def test_quick_evaluation_recovers_without_rewriting_best(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.make_workspace(directory, quick_interval=5)
            workspace.itr = 5
            with patch.object(workspace, "run_eval_and_update_best", return_value={
                "eval/quick_success_rate": 0.7,
            }) as evaluate, patch.object(workspace, "save_resume_checkpoint") as save:
                workspace._recover_pending_evaluation()
                workspace._recover_pending_evaluation()
                evaluate.assert_called_once_with(5, full_eval=False, quick_eval=True)
                save.assert_not_called()


if __name__ == "__main__":
    unittest.main()

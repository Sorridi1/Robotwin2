import inspect
import json
from pathlib import Path
import sys

import hydra
import maniflow
import numpy as np
from omegaconf import OmegaConf

from fpopp.robotwin_lift_pot_env import LiftPotRLEnv
from fpopp.runtime import MANIFLOW_SOURCE, POLICY_ROOT, ROBOTWIN_ROOT
from fpopp.workspace import Workspace, load_training_scene_pool
from script.eval_seed_bank import SharedTrainingSeedBank
from train import parse_config


def test_lift_pot_pool_matches_rafe_prevalidation(tmp_path, monkeypatch):
    rafe_source = ROBOTWIN_ROOT / "policy/RAFE/ManiFlow/maniflow"
    assert Path(inspect.getfile(LiftPotRLEnv)) == rafe_source / "env/robotwin/robotwin_rl_env.py"
    assert all(Path(path).is_relative_to(MANIFLOW_SOURCE) for path in maniflow.__path__)
    monkeypatch.chdir(Path.cwd())
    monkeypatch.setattr(sys.modules[LiftPotRLEnv.__module__], "_task_env", lambda name: None)

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with hydra.initialize_config_dir(config_dir=str(rafe_source / "config"), version_base="1.2"):
        verifier_cfg = hydra.compose(
            config_name="reinflow_rl_pointcloud_robotwin2_lift_pot",
            overrides=["training.seed=0", "rl.env.scene_validation.mode=expert"],
        )
    verifier_env = OmegaConf.to_container(verifier_cfg.rl.env, resolve=True)
    verifier_env["_target_"] = "fpopp.robotwin_lift_pot_env.LiftPotRLEnv"
    fingerprint = hydra.utils.instantiate(verifier_env).scene_fingerprint

    path = tmp_path / "seed-bank.json"
    path.write_text(json.dumps({"version": 1, "cohorts": {
        "lift_pot/demo_messy_ur5/expert": {"scenes": [{"seed": 7}]},
    }}))
    seeds = list(range(10000, 10500))
    SharedTrainingSeedBank(path, "lift_pot", "demo_messy_ur5").publish_pool(seeds, fingerprint)
    cfg, _ = parse_config([
        "--config", str(POLICY_ROOT / "configs/fpopp_lift_pot.yaml"), "--dry-run",
        f"validation.seed_file={path}",
    ])
    cfg.env.update(task_name="lift_pot", task_config="demo_messy_ur5", ckpt_setting="demo_messy_ur5")
    cfg.n_obs_steps = 2
    cfg.shape_meta = OmegaConf.to_container(verifier_cfg.shape_meta, resolve=True)
    work = Workspace.__new__(Workspace)
    work.cfg = cfg
    work.next_seeds = [7, 8, 9, 10]
    work.training_scene_pool = load_training_scene_pool(cfg)
    monkeypatch.setattr("maniflow.common.robotwin_env_pool.SubprocessEnvPool", lambda configs, **kwargs: configs)
    configs = work._make_envs()
    ordered = np.random.default_rng(0).permutation(seeds).tolist()
    assert [item["training_scene_seeds"] for item in configs] == [ordered[i::4] for i in range(4)]
    for config, cursor in zip(configs, work.next_seeds):
        assert config.pop("_target_") == "fpopp.robotwin_lift_pot_env.LiftPotRLEnv"
        env = LiftPotRLEnv(**config)
        assert env.scene_fingerprint == fingerprint
        assert env.next_seed == cursor

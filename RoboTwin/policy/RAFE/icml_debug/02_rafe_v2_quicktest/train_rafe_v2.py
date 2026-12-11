#!/usr/bin/env python3
"""Isolated Hydra training entrypoint for RAFE v2 quicktests.

Loads original Hydra configs from RAFE/ManiFlow/maniflow/config and injects
the RAFE v2 runtime patches without modifying any original source file.
"""

import os
import pathlib
import sys

RAFE_ROOT = pathlib.Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE")
MANIFLOW_PKG = RAFE_ROOT / "ManiFlow"
WORKSPACE_DIR = MANIFLOW_PKG / "maniflow" / "workspace"
CONFIG_DIR = MANIFLOW_PKG / "maniflow" / "config"
THIS_DIR = pathlib.Path(__file__).resolve().parent

sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(MANIFLOW_PKG))
os.chdir(str(MANIFLOW_PKG))

import hydra
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)

from rafe_v2_patch import install_rafe_v2_patches


@hydra.main(version_base=None, config_path=str(CONFIG_DIR))
def main(cfg):
    time_scale = float(os.environ.get("RAFE_V2_TIME_SCALE", "1000.0"))
    sigma_floor = float(os.environ.get("RAFE_V2_SIGMA_FLOOR", "0.008"))
    install_rafe_v2_patches(time_scale=time_scale, sigma_floor=sigma_floor)

    from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import (
        TrainReinFlowRLRoboTwinWorkspace,
    )

    workspace = TrainReinFlowRLRoboTwinWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Isolated Hydra training entrypoint for Stage-Normalized RAFE (v3)."""
import os, pathlib, sys
RAFE_ROOT = pathlib.Path("/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE")
MANIFLOW_PKG = RAFE_ROOT / "ManiFlow"
CONFIG_DIR = MANIFLOW_PKG / "maniflow" / "config"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(MANIFLOW_PKG))
os.chdir(str(MANIFLOW_PKG))
import hydra
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
from rafe_v3_patch import install_rafe_v3_patches

@hydra.main(version_base=None, config_path=str(CONFIG_DIR))
def main(cfg):
    install_rafe_v3_patches(
        time_scale=float(os.environ.get("RAFE_V3_TIME_SCALE", "1000.0")),
        alpha=float(os.environ.get("RAFE_V3_ALPHA", "0.25")),
        ema_decay=float(os.environ.get("RAFE_V3_EMA_DECAY", "0.90")),
        ratio_sq_max=float(os.environ.get("RAFE_V3_RATIO_SQ_MAX", "9.0")),
    )
    from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import TrainReinFlowRLRoboTwinWorkspace
    TrainReinFlowRLRoboTwinWorkspace(cfg).run()

if __name__ == "__main__":
    main()

"""Seeding and environment path guards."""

import os
import random
import numpy as np
import torch


DEFAULT_DATA_ROOT = "/media/Elements1/ljj/RAFE_ManiSkill"


def ensure_ms_asset_dir(data_root: str = DEFAULT_DATA_ROOT) -> str:
    """Force ManiSkill asset/demo directory onto large storage to avoid filling /."""
    os.environ["MS_ASSET_DIR"] = str(data_root)
    return str(data_root)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and disable TF32 for ManiSkill GPU IK precision.

    Note:
        On Ampere+ GPUs (e.g. RTX A6000), TF32 reduces matmul mantissa from 23 bits to
        10 bits, which severely degrades ManiSkill 3's GPU PyTorch Kinematics Jacobian
        IK solver (PDEEPoseController / PDEEPosController). Keep IEEE FP32 enabled.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

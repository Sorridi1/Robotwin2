"""Use RAFE's verified lift_pot environment with the original ManiFlow model."""

from importlib import util
import sys

from maniflow.env import robotwin

from .runtime import ROBOTWIN_ROOT


def _load_environment():
    source = ROBOTWIN_ROOT / "policy/RAFE/ManiFlow/maniflow/env/robotwin"
    spec = util.spec_from_file_location("rafe_fpopp._rafe_robotwin_rl_env", source / "robotwin_rl_env.py")
    module = util.module_from_spec(spec)
    # The environment imports task rewards by name. Keep the ManiFlow model
    # and other packages on the original checkout.
    paths = robotwin.__path__
    robotwin.__path__ = [*paths, str(source)]
    try:
        spec.loader.exec_module(module)
    finally:
        robotwin.__path__ = paths
    sys.modules[spec.name] = module
    return module.RoboTwinRLEnv


LiftPotRLEnv = _load_environment()

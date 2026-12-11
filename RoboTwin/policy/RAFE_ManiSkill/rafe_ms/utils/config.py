"""OmegaConf-based YAML configuration loader with hierarchical merging."""

from pathlib import Path
from typing import Iterable, Optional, Sequence
from omegaconf import DictConfig, OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


def _resolve_yaml_path(path_or_name: str, subdir: str) -> Path:
    p = Path(path_or_name)
    if p.exists():
        return p
    candidate = CONFIGS_DIR / subdir / (path_or_name if path_or_name.endswith(".yaml") else f"{path_or_name}.yaml")
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find config {path_or_name!r} (checked {p} and {candidate})")


def load_config(
    base_config: Optional[str] = None,
    task_config: Optional[str] = None,
    method_config: Optional[str] = None,
    overrides: Optional[Sequence[str]] = None,
) -> DictConfig:
    """Load base.yaml, merge task and method configs, and apply CLI dotlist overrides."""
    base_path = Path(base_config) if base_config else (CONFIGS_DIR / "base.yaml")
    cfg = OmegaConf.load(base_path)

    if task_config:
        task_path = _resolve_yaml_path(task_config, "tasks")
        cfg = OmegaConf.merge(cfg, OmegaConf.load(task_path))

    if method_config:
        method_path = _resolve_yaml_path(method_config, "methods")
        cfg = OmegaConf.merge(cfg, OmegaConf.load(method_path))

    if overrides:
        cli_cfg = OmegaConf.from_dotlist(list(overrides))
        cfg = OmegaConf.merge(cfg, cli_cfg)

    OmegaConf.resolve(cfg)
    return cfg


def resolve_paths(cfg: DictConfig) -> DictConfig:
    """Ensure data_root / demos_dir / outputs_dir exist."""
    data_root = Path(cfg.paths.data_root)
    demos_dir = Path(cfg.paths.demos_dir)
    outputs_dir = Path(cfg.paths.outputs_dir)
    for d in (data_root, demos_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)
    return cfg


def save_config(cfg: DictConfig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)

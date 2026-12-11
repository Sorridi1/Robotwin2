"""Structured JSONL + optional WandB logger with compact console summaries."""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            value = value.item()
        else:
            return value.detach().cpu().tolist()
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(value)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return str(value)


class MetricsLogger:
    """Writes structured metrics to metrics.jsonl and optionally WandB."""

    def __init__(
        self,
        run_dir: Path,
        wandb_cfg: Optional[Dict[str, Any]] = None,
        config_dict: Optional[Dict[str, Any]] = None,
    ):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self.start_time = time.time()
        self._wandb_run = None

        if wandb_cfg and bool(wandb_cfg.get("enabled", False)):
            import wandb

            self._wandb_run = wandb.init(
                project=wandb_cfg.get("project", "rafe_maniskill"),
                entity=wandb_cfg.get("entity", None),
                name=wandb_cfg.get("name", self.run_dir.name),
                group=wandb_cfg.get("group", None),
                tags=list(wandb_cfg.get("tags", [])) if wandb_cfg.get("tags") else None,
                mode=wandb_cfg.get("mode", "offline"),
                dir=str(self.run_dir),
                config=config_dict,
            )

    def log(self, metrics: Dict[str, Any], step: int) -> Dict[str, Any]:
        record = {"step": int(step), "wall_time_sec": round(time.time() - self.start_time, 3)}
        for k, v in metrics.items():
            record[str(k)] = _to_jsonable(v)

        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if self._wandb_run is not None:
            wb_metrics = {
                k: v for k, v in record.items()
                if k != "step" and isinstance(v, (int, float))
            }
            self._wandb_run.log(wb_metrics, step=int(step))

        return record

    def close(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None

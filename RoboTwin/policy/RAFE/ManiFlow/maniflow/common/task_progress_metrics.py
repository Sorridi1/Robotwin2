"""Aggregate task-specific numeric diagnostics without assuming one task schema."""

from collections import defaultdict
import math
from numbers import Real


def summarize_task_progress(infos):
    values = defaultdict(list)
    for info in infos:
        for key, value in info.get("task_progress", {}).items():
            if isinstance(value, Real):
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite task progress metric: {key}")
                values[key].append(value)
    return {f"task/{key}_mean": sum(items) / len(items) for key, items in values.items()}

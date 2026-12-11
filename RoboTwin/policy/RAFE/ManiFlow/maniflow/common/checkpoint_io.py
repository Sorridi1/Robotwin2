"""Save checkpoints without truncating the last usable copy on write failure."""

from collections.abc import Mapping
import errno
import os
from pathlib import Path
import shutil
import tempfile

import dill
import torch


def _storage_bytes(value, seen):
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        key = (str(value.device), storage.data_ptr(), storage.nbytes())
        if key in seen:
            return 0
        seen.add(key)
        return storage.nbytes()
    if isinstance(value, Mapping):
        return sum(_storage_bytes(item, seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_storage_bytes(item, seen) for item in value)
    return 0


def atomic_torch_save(payload, path):
    """Write beside the destination, then replace it only after a complete save."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    required = _storage_bytes(payload, set()) + 64 * 1024**2
    available = shutil.disk_usage(path.parent).free
    if available < required:
        raise OSError(
            errno.ENOSPC,
            f"Checkpoint needs about {required / 1024**3:.2f} GiB of free space; "
            f"{available / 1024**3:.2f} GiB available. Existing checkpoint preserved",
            str(path),
        )
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(payload, stream, pickle_module=dill)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

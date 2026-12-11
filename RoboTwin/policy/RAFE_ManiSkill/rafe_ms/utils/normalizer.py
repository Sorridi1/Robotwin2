"""LinearNormalizer for actions and multi-modal observations.

Supports 'limits' (scaling to [-1, 1]) and 'gaussian' (zero-mean unit-var)
with safe handling of constant/near-constant feature dimensions and full
state_dict serialization as an nn.Module.
"""

from typing import Dict, Union
import numpy as np
import torch
import torch.nn as nn


def _to_tensor(x: Union[torch.Tensor, np.ndarray], dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


class SingleFieldLinearNormalizer(nn.Module):
    """Affine normalizer y = x * scale + offset for a single tensor field."""

    available_modes = ("limits", "gaussian", "identity")

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("offset", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("input_min", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("input_max", torch.ones(1, dtype=torch.float32))
        self.register_buffer("input_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("input_std", torch.ones(1, dtype=torch.float32))
        self.register_buffer("clip_bound", torch.tensor(0.0, dtype=torch.float32))
        self._initialized = False
        self.mode = "limits"

    @torch.no_grad()
    def fit(
        self,
        data: Union[torch.Tensor, np.ndarray],
        mode: str = "limits",
        output_min: float = -1.0,
        output_max: float = 1.0,
        range_eps: float = 1e-4,
        min_std: float = 0.02,
        clip_output: float = 0.0,
        last_n_dims: int = 1,
    ) -> "SingleFieldLinearNormalizer":
        if mode not in self.available_modes:
            raise ValueError(f"Unsupported normalizer mode={mode!r}, expected {self.available_modes}")
        self.mode = mode

        x = _to_tensor(data, dtype=torch.float32)
        if last_n_dims > 0:
            feature_shape = x.shape[-last_n_dims:]
            flat = x.reshape(-1, *feature_shape)
        else:
            feature_shape = (1,)
            flat = x.reshape(-1, 1)

        in_min = flat.amin(dim=0)
        in_max = flat.amax(dim=0)
        in_mean = flat.mean(dim=0)
        in_std = flat.std(dim=0, unbiased=False)

        if mode == "identity":
            scale = torch.ones_like(in_min)
            offset = torch.zeros_like(in_min)
        elif mode == "limits":
            in_range = in_max - in_min
            is_const = in_range < range_eps
            safe_range = torch.where(is_const, torch.ones_like(in_range), in_range)
            scale = (output_max - output_min) / safe_range
            offset = output_min - scale * in_min
            mid = 0.5 * (output_max + output_min)
            scale = torch.where(is_const, torch.ones_like(scale), scale)
            offset = torch.where(is_const, mid - in_min, offset)
        elif mode == "gaussian":
            # Keep dead/near-constant physical dims (e.g. flat object tilt
            # quaternions with solver jitter ~1e-5) at unit scale while giving
            # active low-amplitude dims (like gripper qpos, std ~0.01) full
            # unit-variance resolution.
            is_dead = in_std < float(min_std)
            safe_std = torch.where(is_dead, torch.ones_like(in_std), in_std)
            scale = 1.0 / safe_std
            offset = -in_mean * scale
        else:
            raise AssertionError("unreachable")

        self.register_buffer("scale", scale.to(torch.float32))
        self.register_buffer("offset", offset.to(torch.float32))
        self.register_buffer("input_min", in_min.to(torch.float32))
        self.register_buffer("input_max", in_max.to(torch.float32))
        self.register_buffer("input_mean", in_mean.to(torch.float32))
        self.register_buffer("input_std", in_std.to(torch.float32))
        self.register_buffer("clip_bound", torch.tensor(float(clip_output or 0.0), dtype=torch.float32))
        self._initialized = True
        return self

    def _broadcast_params(self, x: torch.Tensor):
        scale = self.scale.to(device=x.device, dtype=x.dtype)
        offset = self.offset.to(device=x.device, dtype=x.dtype)
        while scale.ndim < x.ndim:
            scale = scale.unsqueeze(0)
            offset = offset.unsqueeze(0)
        return scale, offset

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        scale, offset = self._broadcast_params(x)
        y = x * scale + offset
        bound = float(self.clip_bound.item())
        if bound > 0.0:
            y = y.clamp(-bound, bound)
        return y

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        scale, offset = self._broadcast_params(x)
        return (x - offset) / scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalize(x)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Resize buffers dynamically to match saved feature shape before loading.
        for name in ("scale", "offset", "input_min", "input_max", "input_mean", "input_std", "clip_bound"):
            key = prefix + name
            if key in state_dict:
                saved = state_dict[key]
                buf = getattr(self, name)
                if buf.shape != saved.shape:
                    self.register_buffer(name, torch.empty_like(saved))
        self._initialized = True
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class LinearNormalizer(nn.Module):
    """Dictionary-of-fields normalizer stored cleanly as nn.ModuleDict."""

    def __init__(self):
        super().__init__()
        self.fields = nn.ModuleDict()

    @torch.no_grad()
    def fit(
        self,
        data: Dict[str, Union[torch.Tensor, np.ndarray]],
        mode: Union[str, Dict[str, str]] = "limits",
        output_min: float = -1.0,
        output_max: float = 1.0,
        range_eps: float = 1e-4,
        min_std: Union[float, Dict[str, float]] = 0.02,
        clip_output: Union[float, Dict[str, float]] = 0.0,
        last_n_dims: Union[int, Dict[str, int]] = 1,
    ) -> "LinearNormalizer":
        for key, value in data.items():
            key_mode = mode[key] if isinstance(mode, dict) else mode
            key_dims = last_n_dims[key] if isinstance(last_n_dims, dict) else last_n_dims
            key_min_std = min_std[key] if isinstance(min_std, dict) else min_std
            key_clip = clip_output[key] if isinstance(clip_output, dict) else clip_output
            field = SingleFieldLinearNormalizer()
            field.fit(
                value,
                mode=key_mode,
                output_min=output_min,
                output_max=output_max,
                range_eps=range_eps,
                min_std=key_min_std,
                clip_output=key_clip,
                last_n_dims=key_dims,
            )
            self.fields[key] = field
        return self

    def __contains__(self, key: str) -> bool:
        return key in self.fields

    def __getitem__(self, key: str) -> SingleFieldLinearNormalizer:
        return self.fields[key]

    def __setitem__(self, key: str, value: SingleFieldLinearNormalizer) -> None:
        self.fields[key] = value

    def normalize(self, x: Union[Dict[str, torch.Tensor], torch.Tensor]):
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                out[k] = self.fields[k].normalize(v) if k in self.fields else v
            return out
        raise TypeError("LinearNormalizer.normalize expects a dict; use normalizer[key].normalize(tensor)")

    def unnormalize(self, x: Union[Dict[str, torch.Tensor], torch.Tensor]):
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                out[k] = self.fields[k].unnormalize(v) if k in self.fields else v
            return out
        raise TypeError("LinearNormalizer.unnormalize expects a dict; use normalizer[key].unnormalize(tensor)")

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        fields_prefix = prefix + "fields."
        for key in list(state_dict.keys()):
            if key.startswith(fields_prefix):
                rem = key[len(fields_prefix) :]
                field_name = rem.split(".", 1)[0]
                if field_name and field_name not in self.fields:
                    self.fields[field_name] = SingleFieldLinearNormalizer()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        for key in list(state_dict.keys()):
            if key.startswith("fields."):
                parts = key.split(".")
                if len(parts) >= 3:
                    field_name = parts[1]
                    if field_name not in self.fields:
                        self.fields[field_name] = SingleFieldLinearNormalizer()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

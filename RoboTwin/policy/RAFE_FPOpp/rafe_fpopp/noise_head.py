"""Action-conditioned residual exploration noise head for RAFE-FPO++.

Key invariant:
    Continuous flow time t in [0, 1] is ALWAYS multiplied by time_scale=1000.0
    before SinusoidalPosEmb so compact noise heads cleanly resolve every flow
    stage k in {0, ..., K-1}. Output layer is zero-initialized so sigma == base_sigma
    at initialization.
"""

import math
from typing import Sequence

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000.0) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb_scale)
        emb = x.float()[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat((emb, torch.zeros_like(emb[:, :1])), dim=-1)
        return emb


def _make_activation(name: str) -> nn.Module:
    name = str(name).lower()
    if name == "mish":
        return nn.Mish()
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation={name!r}")


class MLPNoiseBackbone(nn.Module):
    def __init__(self, model_dim: int, hidden_dims: Sequence[int] = (128, 128), activation: str = "mish"):
        super().__init__()
        layers = []
        last_dim = int(model_dim)
        for dim in hidden_dims:
            layers.extend([nn.Linear(last_dim, int(dim)), _make_activation(activation)])
            last_dim = int(dim)
        layers.extend([nn.Linear(last_dim, int(model_dim)), _make_activation(activation)])
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class TemporalConvBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3, activation: str = "mish"):
        super().__init__()
        if int(kernel_size) % 2 != 1:
            raise ValueError(f"tcn_kernel_size must be odd for same padding, got {kernel_size}")
        self.conv = nn.Conv1d(dim, dim, int(kernel_size), padding=int(kernel_size) // 2)
        self.norm = nn.GroupNorm(1, dim)
        self.act = _make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.norm(self.conv(x)))


class TCNNoiseBackbone(nn.Module):
    def __init__(
        self,
        model_dim: int,
        kernel_size: int = 3,
        num_layers: int = 2,
        activation: str = "mish",
    ):
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                TemporalConvBlock(int(model_dim), kernel_size=kernel_size, activation=activation)
                for _ in range(int(num_layers))
            ]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.blocks(z.transpose(1, 2)).transpose(1, 2)


class ActionConditionedResidualNoiseHead(nn.Module):
    """Predicts per-horizon, per-action-dim log-std residual delta in R^{B x H x Da}.

    Given observation embedding cond_emb, flow time t_k in [0, 1], and intermediate
    chunk x_k in R^{B x H x Da}, predicts delta_k such that:
        log sigma_k = log base_sigma_k + residual_scale * delta_k
    """

    def __init__(
        self,
        cond_dim: int,
        action_horizon: int,
        action_dim: int,
        time_dim: int = 16,
        time_scale: float = 1000.0,
        model_dim: int = 128,
        action_embed_dim: int = 64,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "mish",
        action_conditioned_noise: bool = True,
        noise_output_mode: str = "full",
        noise_backbone: str = "tcn",
        tcn_kernel_size: int = 3,
        tcn_num_layers: int = 2,
        residual_scale: float = 1.0,
        zero_init_output: bool = True,
        use_horizon_pos_emb: bool = True,
    ):
        super().__init__()
        if noise_output_mode not in ("full", "chunk_shared", "dim_shared"):
            raise ValueError(f"Unsupported noise_output_mode={noise_output_mode!r}")
        if noise_backbone not in ("tcn", "mlp"):
            raise ValueError(f"Unsupported noise_backbone={noise_backbone!r}; expected 'tcn' or 'mlp'")
        if float(time_scale) <= 0.0:
            raise ValueError(f"time_scale must be positive, got {time_scale}")

        self.cond_dim = int(cond_dim)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.time_dim = int(time_dim)
        self.time_scale = float(time_scale)
        self.model_dim = int(model_dim)
        self.action_conditioned_noise = bool(action_conditioned_noise)
        self.noise_output_mode = str(noise_output_mode)
        self.noise_backbone = str(noise_backbone)
        self.residual_scale = float(residual_scale)

        self.time_embedding = SinusoidalPosEmb(self.time_dim)
        self.cond_proj = nn.Linear(self.cond_dim, self.model_dim)
        self.time_proj = nn.Linear(self.time_dim, self.model_dim)
        if self.action_conditioned_noise:
            self.action_proj = nn.Sequential(
                nn.Linear(self.action_dim, int(action_embed_dim)),
                _make_activation(activation),
                nn.Linear(int(action_embed_dim), self.model_dim),
            )
        else:
            self.action_proj = None

        if use_horizon_pos_emb:
            self.horizon_pos_emb = nn.Parameter(torch.zeros(1, self.action_horizon, self.model_dim))
            nn.init.normal_(self.horizon_pos_emb, mean=0.0, std=0.02)
        else:
            self.horizon_pos_emb = None

        self.token_norm = nn.LayerNorm(self.model_dim)
        if self.noise_backbone == "tcn":
            self.backbone = TCNNoiseBackbone(
                model_dim=self.model_dim,
                kernel_size=tcn_kernel_size,
                num_layers=tcn_num_layers,
                activation=activation,
            )
        else:
            self.backbone = MLPNoiseBackbone(
                model_dim=self.model_dim,
                hidden_dims=hidden_dims,
                activation=activation,
            )

        out_dim = 1 if self.noise_output_mode == "dim_shared" else self.action_dim
        self.out_proj = nn.Linear(self.model_dim, out_dim)
        if zero_init_output:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def _build_tokens(self, cond_emb: torch.Tensor, time: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        batch_size, horizon, action_dim = x.shape
        if horizon != self.action_horizon or action_dim != self.action_dim:
            raise ValueError(
                f"Expected x shape [B,{self.action_horizon},{self.action_dim}], got {tuple(x.shape)}"
            )
        if cond_emb.ndim != 2 or cond_emb.shape != (batch_size, self.cond_dim):
            raise ValueError(
                f"Expected cond_emb shape [{batch_size},{self.cond_dim}], got {tuple(cond_emb.shape)}"
            )
        x = x.float()
        cond_emb = cond_emb.to(device=x.device, dtype=torch.float32)
        time = time.reshape(batch_size).to(device=x.device, dtype=torch.float32)
        time_emb = self.time_embedding(time * self.time_scale).to(dtype=torch.float32)
        cond_token = self.cond_proj(cond_emb)[:, None, :].expand(batch_size, horizon, self.model_dim)
        time_token = self.time_proj(time_emb)[:, None, :].expand(batch_size, horizon, self.model_dim)
        z = cond_token + time_token
        if self.action_proj is not None:
            z = z + self.action_proj(x)
        if self.horizon_pos_emb is not None:
            z = z + self.horizon_pos_emb.to(device=x.device, dtype=torch.float32)
        return self.token_norm(z)

    def forward_raw(self, cond_emb: torch.Tensor, time: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        batch_size, horizon, action_dim = x.shape
        z = self._build_tokens(cond_emb, time, x)
        y = self.backbone(z)
        if self.noise_output_mode == "chunk_shared":
            y = y.mean(dim=1, keepdim=True)
        raw_delta = self.out_proj(y)
        if self.noise_output_mode in ("chunk_shared", "dim_shared"):
            raw_delta = raw_delta.expand(batch_size, horizon, action_dim)
        return raw_delta

    def predict_delta(self, cond_emb: torch.Tensor, time: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.residual_scale * self.forward_raw(cond_emb, time, x).float()

    def forward(
        self,
        cond_emb: torch.Tensor,
        time: torch.Tensor,
        x: torch.Tensor,
        return_raw: bool = False,
    ) -> torch.Tensor:
        if return_raw:
            return self.forward_raw(cond_emb, time, x)
        return self.predict_delta(cond_emb, time, x)

"""State-value Critic shared across Fixed, ReinFlow, FPO++, and RAFE."""

import math
from typing import Dict, Optional, Sequence
import torch
import torch.nn as nn

from ..models.obs_encoders import BaseObsEncoder


def _make_act(name: str) -> nn.Module:
    name = str(name).lower()
    if name == "mish":
        return nn.Mish()
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported critic activation={name!r}")


class ValueCritic(nn.Module):
    """MLP Value function V(o) operating on cond_emb (or an optional dedicated obs_encoder).

    When `own_obs_encoder=None` (default), callers pass `cond_emb.detach()` from
    the frozen policy observation encoder so Critic updates never leak gradients
    into the Actor's observation encoder while remaining modality-agnostic
    (state / pointcloud / rgbd).
    """

    def __init__(
        self,
        cond_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        activation: str = "mish",
        use_layernorm: bool = True,
        own_obs_encoder: Optional[BaseObsEncoder] = None,
        n_obs_steps: int = 2,
    ):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.own_obs_encoder = own_obs_encoder
        self.n_obs_steps = int(n_obs_steps)

        layers = []
        last_dim = self.cond_dim
        for dim in hidden_dims:
            lin = nn.Linear(last_dim, int(dim))
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            if use_layernorm:
                layers.append(nn.LayerNorm(int(dim)))
            layers.append(_make_act(activation))
            last_dim = int(dim)

        out = nn.Linear(last_dim, 1)
        nn.init.orthogonal_(out.weight, gain=0.01)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def encode_own_obs(
        self,
        obs_dict: Dict[str, torch.Tensor],
        normalizer,
    ) -> torch.Tensor:
        assert self.own_obs_encoder is not None
        nobs = normalizer.normalize(obs_dict)
        ref = next(iter(nobs.values()))
        B = ref.shape[0]
        To = self.n_obs_steps
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        flat = {
            k: v[:, :To].reshape(B * To, *v.shape[2:]).to(device=device, dtype=dtype)
            for k, v in nobs.items()
            if k in self.own_obs_encoder.obs_keys
        }
        tokens = self.own_obs_encoder(flat)
        L, D = self.own_obs_encoder.num_tokens, self.own_obs_encoder.output_dim
        return tokens.reshape(B, To, L, D).mean(dim=2).reshape(B, To * D)

    def forward(self, cond_emb: torch.Tensor) -> torch.Tensor:
        """Map cond_emb [B, cond_dim] -> value [B]."""
        return self.net(cond_emb).squeeze(-1)

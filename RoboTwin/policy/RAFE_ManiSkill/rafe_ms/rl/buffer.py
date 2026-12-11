"""GPU-resident Rollout Buffer with exact GAE truncation bootstrapping.

Supports both:
- Stochastic-flow PPO methods (Fixed, ReinFlow, RAFE): stores chains [T, N, K+1, H, Da] & logprobs [T, N]
- FPO++: stores norm_actions, vis_cond, cfm_time, cfm_noise, old_cfm_loss, exec_mask

GAE Boundary Semantics:
- Natural termination (`terminated=True`): next value = 0.0, GAE recursion resets (nonterminal = 0.0).
- Time-limit truncation (`truncated=True, terminated=False`): bootstraps from `bootstrap_values[t]`
  evaluated on `final_obs_hist` BEFORE partial reset, and resets GAE recursion (nonterminal = 0.0)
  so advantages from the next episode never leak backward across episode boundaries.
"""

from typing import Any, Dict, Iterator, List, Optional, Tuple
import torch


class RunningRewardScaler:
    """Running return-std reward scaling (optional, shared across methods)."""

    def __init__(self, num_envs: int, gamma: float, device: torch.device, eps: float = 1e-8):
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.device = device
        self.returns = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.mean = torch.zeros((), device=device, dtype=torch.float32)
        self.var = torch.ones((), device=device, dtype=torch.float32)
        self.count = 1e-4

    @torch.no_grad()
    def update_and_scale(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> torch.Tensor:
        self.returns = self.returns * self.gamma + rewards
        batch_mean = self.returns.mean()
        batch_var = self.returns.var(unbiased=False)
        batch_count = float(self.returns.numel())

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

        self.returns = torch.where(dones, torch.zeros_like(self.returns), self.returns)
        return rewards / torch.sqrt(self.var + self.eps)


class RolloutBuffer:
    """GPU-resident rollout storage for vectorized chunk-stepping environments."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        device: torch.device,
    ):
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.device = device
        self.reset()

    def reset(self) -> None:
        self._ptr = 0
        self.obs_list: List[Dict[str, torch.Tensor]] = []
        self.rewards = torch.zeros((self.num_steps, self.num_envs), device=self.device, dtype=torch.float32)
        self.values = torch.zeros((self.num_steps, self.num_envs), device=self.device, dtype=torch.float32)
        self.bootstrap_values = torch.zeros((self.num_steps, self.num_envs), device=self.device, dtype=torch.float32)
        self.terminated = torch.zeros((self.num_steps, self.num_envs), device=self.device, dtype=torch.bool)
        self.truncated = torch.zeros((self.num_steps, self.num_envs), device=self.device, dtype=torch.bool)
        self.extras: Dict[str, List[torch.Tensor]] = {}
        self.advantages: Optional[torch.Tensor] = None
        self.returns: Optional[torch.Tensor] = None

    def add(
        self,
        obs_hist: Dict[str, torch.Tensor],
        reward: torch.Tensor,
        value: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        bootstrap_value: Optional[torch.Tensor] = None,
        **extra_tensors: torch.Tensor,
    ) -> None:
        if self._ptr >= self.num_steps:
            raise RuntimeError(f"RolloutBuffer full ({self.num_steps} steps)")
        t = self._ptr
        self.obs_list.append({k: v.detach().to(self.device) for k, v in obs_hist.items()})
        self.rewards[t] = reward.detach().to(device=self.device, dtype=torch.float32)
        self.values[t] = value.detach().to(device=self.device, dtype=torch.float32)
        self.terminated[t] = terminated.detach().to(device=self.device, dtype=torch.bool)
        self.truncated[t] = truncated.detach().to(device=self.device, dtype=torch.bool)
        if bootstrap_value is not None:
            self.bootstrap_values[t] = bootstrap_value.detach().to(device=self.device, dtype=torch.float32)
        for k, v in extra_tensors.items():
            if k not in self.extras:
                self.extras[k] = []
            self.extras[k].append(v.detach().to(self.device))
        self._ptr += 1

    @torch.no_grad()
    def compute_gae(
        self,
        last_values: torch.Tensor,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation with exact truncation bootstrapping."""
        T = self._ptr
        if T == 0:
            raise RuntimeError("Cannot compute GAE on empty buffer")
        last_values = last_values.detach().to(device=self.device, dtype=torch.float32)

        advantages = torch.zeros((T, self.num_envs), device=self.device, dtype=torch.float32)
        last_gae = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        for t in reversed(range(T)):
            term_t = self.terminated[t]
            trunc_t = self.truncated[t] & (~term_t)
            done_t = term_t | trunc_t

            next_val_cont = last_values if t == T - 1 else self.values[t + 1]
            # Natural termination -> 0; time-limit truncation -> V(s_final); continuing -> V(s_{t+1})
            next_val = torch.where(
                term_t,
                torch.zeros_like(next_val_cont),
                torch.where(trunc_t, self.bootstrap_values[t], next_val_cont),
            )
            # Never bleed GAE recursion backward across ANY episode boundary (term or trunc)
            next_nonterminal = (~done_t).float()

            delta = self.rewards[t] + gamma * next_val - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae

        returns = advantages + self.values[:T]
        self.advantages = advantages
        self.returns = returns
        return advantages, returns

    def build_flat_dataset(self) -> Dict[str, Any]:
        """Stack [T, N, ...] into flat [T*N, ...] tensors on GPU for fast minibatching."""
        if self.advantages is None or self.returns is None:
            raise RuntimeError("Call compute_gae() before build_flat_dataset()")
        T = self._ptr
        total = T * self.num_envs

        obs_keys = list(self.obs_list[0].keys())
        flat_obs = {
            k: torch.stack([step_obs[k] for step_obs in self.obs_list[:T]], dim=0).reshape(
                total, *self.obs_list[0][k].shape[1:]
            )
            for k in obs_keys
        }
        data: Dict[str, Any] = {
            "obs": flat_obs,
            "values": self.values[:T].reshape(total),
            "advantages": self.advantages[:T].reshape(total),
            "returns": self.returns[:T].reshape(total),
            "rewards": self.rewards[:T].reshape(total),
            "size": total,
        }
        for k, lst in self.extras.items():
            stacked = torch.stack(lst[:T], dim=0)
            data[k] = stacked.reshape(total, *stacked.shape[2:])
        return data

    @staticmethod
    def iter_minibatches(
        flat_data: Dict[str, Any],
        minibatch_size: int,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[Dict[str, Any]]:
        total = int(flat_data["size"])
        device = flat_data["advantages"].device
        perm = torch.randperm(total, device=device, generator=generator)
        mb = int(minibatch_size)
        for start in range(0, total, mb):
            idx = perm[start : start + mb]
            batch: Dict[str, Any] = {
                "obs": {k: v[idx] for k, v in flat_data["obs"].items()},
            }
            for k, v in flat_data.items():
                if k in ("obs", "size"):
                    continue
                batch[k] = v[idx]
            yield batch

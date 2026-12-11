# 02_rafe_v2_quicktest

Isolated RAFE v2 prototype (zero modification to original RAFE source files).

## Algorithmic Changes (via `rafe_v2_patch.py`)
1. `noise_time_scale = 1000.0`: scales continuous flow time `t in [0, 1]` before `SinusoidalPosEmb`.
2. `sigma_floor = 0.008`: variance-floored Gaussian NLL `0.5 * (e^2 + sigma_floor^2) / sigma^2 + log(sigma)`.
3. `base_sigma_schedule = constant (0.015)`, `noise_lr = 3e-4`, `weight_decay = 1e-2`, `initial_warmup_steps = 64`, `gradient_steps = 16`, `batch_size = 16`, `downweight_actor_update_on_low_success = false`.
4. Live terminal calibration line (`[RAFE-v2 Noise]`) printed after every noise update.

## Output Directory
All checkpoints and logs are saved cleanly under `/media/Elements1/ljj/ManiFlow/outputs/icml_v2/` (will never overwrite existing runs).

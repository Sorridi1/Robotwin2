# ICML Debug & Experiment Workspace (Isolated)

All diagnostic scripts, algorithm prototypes, configs, and logs for ICML preparation
live under this directory. Original RAFE source files are NOT modified unless explicitly promoted.

## Subfolders
- `01_offline_residual_diag/`: Offline diagnostic of per-step residual RMS, perturbed-obs sensitivity, contact-phase contrast, and variance-floored NLL dry-run fitting.
- `02_rafe_v2_quicktest/`: Non-invasive RAFE v2 training wrapper (time_scale=1000, sigma_floor=0.008, constant base_sigma, lr=3e-4) and launch scripts.
- `03_stage_norm_rafe/`: Stage-Normalized Geometry-Aligned RAFE (v3) preserving macro stage envelope with relative residual budget allocation.

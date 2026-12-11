# RAFE_ManiSkill

High-speed GPU-parallel ManiSkill 3 training & evaluation framework for **RAFE: Reference-Aware Flow Exploration for Online Fine-Tuning of Robotic Manipulation Policies** (ICML).

## Directory Layout
- `configs/`: Hierarchical OmegaConf YAML configs (`base.yaml`, `tasks/*.yaml`, `methods/*.yaml`).
- `rafe_ms/utils/`: Config merging, seeding (`MS_ASSET_DIR` guard), structured `metrics.jsonl` + WandB logging, `LinearNormalizer`, checkpoints.
- `rafe_ms/data/`: Official ManiSkill 3 demo download + replay pipeline, fixed train/val split manifests, GPU-preloadable `ManiSkillChunkDataset`.
- `rafe_ms/models/`: Pluggable `ObsEncoder` (`StateObsEncoder`, `PointCloudObsEncoder`, `RGBDObsEncoder`), lightweight ManiFlow `DiT-X-Small` (~10M default, configurable ~22M), EMA, Consistency Flow `ManiFlowPolicy`.
- `rafe_ms/envs/`: Native GPU `ManiSkillChunkEnv` (chunk-boundary partial GPU resets, Dict action flattening) and unbiased 128-episode `ParallelEvaluator`.
- `scripts/`: CLI entrypoints (`prepare_demos.py`, `train_bc.py`, `eval_policy.py`, and Milestone 2+ RL/analysis scripts).
- `tests/`: Unit & calibration tests.

## Quickstart (Milestone 1)
```bash
PY=/opt/shared/Prog/anaconda3/envs/maniskill/bin/python

# 1. Run Milestone 1 unit tests
CUDA_VISIBLE_DEVICES=3 $PY tests/test_milestone1_core.py

# 2. Download & replay official ManiSkill 3 demos to /media/Elements1/ljj/RAFE_ManiSkill/demos
$PY scripts/prepare_demos.py --task stack_cube
$PY scripts/prepare_demos.py --task peg_insertion_side

# 3. Train lightweight DiT-X-Small (~10M) BC policy with 128-episode parallel GPU eval
CUDA_VISIBLE_DEVICES=3 $PY scripts/train_bc.py --task stack_cube
CUDA_VISIBLE_DEVICES=3 $PY scripts/train_bc.py --task peg_insertion_side
```

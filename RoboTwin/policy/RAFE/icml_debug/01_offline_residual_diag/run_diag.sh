#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" /opt/shared/Prog/anaconda3/envs/maniflow/bin/python     "${SCRIPT_DIR}/diagnose_residuals.py" --device cuda:0

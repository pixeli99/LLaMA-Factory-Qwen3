#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/.cache/matplotlib}"

# 设置 GPU
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

# YAML 配置文件路径
CONFIG_FILE="${CONFIG_FILE:-examples/train_full/qwen3_vl_interleave.yaml}"

# bash scripts/train_qwen3_vl_interleave.sh --output_dir custom_output --num_train_epochs 5.0
python -m llamafactory.cli train "$CONFIG_FILE" "$@"

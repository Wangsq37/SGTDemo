#!/bin/bash
set -euo pipefail

export TZREC_MLP_BACKEND="${TZREC_MLP_BACKEND:-flagtree}"
export TZREC_FLAGTREE_BRIDGE="${TZREC_FLAGTREE_BRIDGE:-flagos.flagtree_impl.flagtree_bridge:FlagTreeTritonBridge}"
export TZREC_FLAGTREE_STRICT="${TZREC_FLAGTREE_STRICT:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python3 - <<'PY'
from importlib import import_module, metadata
import os
import sys

import torch

errors = []

try:
    print(f"[check] flagtree={metadata.version('flagtree')}")
except metadata.PackageNotFoundError:
    errors.append("missing python package: flagtree")

try:
    import_module("triton")
except Exception as exc:  # noqa: BLE001
    errors.append(f"failed to import triton: {exc}")

bridge_target = os.environ["TZREC_FLAGTREE_BRIDGE"]
try:
    module_name, symbol_name = bridge_target.rsplit(":", 1)
    getattr(import_module(module_name), symbol_name)
except Exception as exc:  # noqa: BLE001
    errors.append(f"failed to import bridge {bridge_target}: {exc}")

if not torch.cuda.is_available():
    errors.append("torch.cuda.is_available() is False")

if errors:
    for err in errors:
        print(f"[check] {err}", file=sys.stderr)
    sys.exit(1)
PY

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
torchrun --master_addr=localhost --master_port=32556 \
    --nnodes=1 --nproc-per-node=1 --node_rank=0 \
    -m tzrec.train_eval \
    --pipeline_config_path multi_tower_din_taobao_local.config \
    --train_input_path data/taobao_data_train/\*.parquet \
    --eval_input_path data/taobao_data_eval/\*.parquet \
    --model_dir experiments/multi_tower_din_taobao_local_flagtree_mlp \
    2>&1 | tee single_GPU_train_flagtree.log

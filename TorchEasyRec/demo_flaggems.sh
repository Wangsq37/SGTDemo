#!/bin/bash
# 确保脚本遇到错误立即停止，避免后续步骤无意义执行
set -e

export TZREC_MLP_BACKEND=flaggems
CUDA_VISIBLE_DEVICES=0 \
LD_LIBRARY_PATH= \
torchrun --master_addr=localhost --master_port=32555 \
    --nnodes=1 --nproc-per-node=1 --node_rank=0 \
    -m tzrec.train_eval \
    --pipeline_config_path multi_tower_din_taobao_local.config \
    --train_input_path data/taobao_data_train/\*.parquet \
    --eval_input_path data/taobao_data_eval/\*.parquet \
    --model_dir experiments/multi_tower_din_taobao_local_flaggems_mlp \
    2>&1 | tee single_GPU_train_flaggems.log

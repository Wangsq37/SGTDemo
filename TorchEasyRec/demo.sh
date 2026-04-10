#!/bin/bash
# 确保脚本遇到错误立即停止，避免后续步骤无意义执行
set -e

CUDA_VISIBLE_DEVICES=0 \
LD_LIBRARY_PATH= \
torchrun --master_addr=localhost --master_port=32555 \
    --nnodes=1 --nproc-per-node=1 --node_rank=0 \
    -m tzrec.train_eval \
    --pipeline_config_path multi_tower_din_taobao_local.config \
    --train_input_path data/taobao_data_train/\*.parquet \
    --eval_input_path data/taobao_data_eval/\*.parquet \
    --model_dir experiments/multi_tower_din_taobao_local \
    2>&1 | tee single_GPU_train.log


CUDA_VISIBLE_DEVICES=0 \
LD_LIBRARY_PATH= \
torchrun --master_addr=localhost --master_port=32555 \
    --nnodes=1 --nproc-per-node=1 --node_rank=0 \
    -m tzrec.eval \
    --pipeline_config_path experiments/multi_tower_din_taobao_local/pipeline.config \
    --eval_input_path data/taobao_data_eval/\*.parquet \
    2>&1 | tee single_GPU_eval.log


CUDA_VISIBLE_DEVICES=0 \
LD_LIBRARY_PATH= \
torchrun --master_addr=localhost --master_port=32555 \
    --nnodes=1 --nproc-per-node=1 --node_rank=0 \
    -m tzrec.export \
    --pipeline_config_path experiments/multi_tower_din_taobao_local/pipeline.config \
    --export_dir experiments/multi_tower_din_taobao_local/export \
    2>&1 | tee single_GPU_export.log


CUDA_VISIBLE_DEVICES=0 \
LD_LIBRARY_PATH= \
torchrun --master_addr=localhost --master_port=32555 \
    --nnodes=1 --nproc-per-node=1 --node_rank=0 \
    -m tzrec.predict \
    --scripted_model_path experiments/multi_tower_din_taobao_local/export \
    --predict_input_path data/taobao_data_eval/\*.parquet \
    --predict_output_path experiments/multi_tower_din_taobao_local/predict_result \
    --reserved_columns user_id,adgroup_id,clk \
    2>&1 | tee single_GPU_predict.log
    



#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH=$PYTHONPATH:$(pwd)

models=(
    "Qwen/Qwen2.5-72B-Instruct"
    "meta-llama/Llama-3.3-70B-Instruct"
    "meta-llama/Llama-3.2-3B-Instruct"
    "meta-llama/Llama-3.2-1B-Instruct"
    "mistralai/Mistral-Small-24B-Instruct-2501"
    "mistralai/Mixtral-8x22B-Instruct-v0.1"
    "microsoft/phi-4"
)

modes=(
    "separated"
    "iterative"
)

for model in "${models[@]}"; do
  for mode in "${modes[@]}"; do
    echo "Running inference for model: $model in $mode generation"

    python run.py \
        --model_name "$model" \
        --iterative_extraction_model_name "$model" \
        --feedback_model_name "$model" \
        --gpu_memory_utilization 0.95 \
        --generative_mode "$mode" \
        --max_tokens 2048 \
        --max_model_len 16384
  done
done

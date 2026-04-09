#!/bin/bash

export PYTHONPATH=$PYTHONPATH:$(pwd)

models=(
    "gpt-4o"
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
        --gpu_memory_utilization 0.95 \
        --generative_mode "$mode" \
        --max_tokens 2048 \
        --requests_per_minute 50 \
        --api \
        --api_key "$OPENAI_API_KEY"
  done
done

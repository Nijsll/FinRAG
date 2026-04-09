#!/bin/bash

export PYTHONPATH=$PYTHONPATH:$(pwd)

# Evaluate separated generation
python3 evaluate.py \
    --response_path outputs/separated \
    --output_path evaluated_outputs/separated \
    --evaluate_mode both \
    --api

# Evaluate iterative generation (first iteration)
python3 evaluate.py \
    --response_path outputs/iterative \
    --output_path evaluated_outputs/iterative \
    --evaluate_mode both \
    --api

# Evaluate iterative generation (last iteration)
python3 evaluate.py \
    --response_path outputs/iterative \
    --output_path evaluated_outputs/iterative \
    --evaluate_mode both \
    --last_iteration True \
    --api

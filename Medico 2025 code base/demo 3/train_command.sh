#!/bin/bash

swift sft --model_type paligemma --model google/paligemma-3b-pt-224 --dataset data_quick/train.jsonl --val_dataset data_quick/eval.jsonl --num_train_epochs 1 --per_device_train_batch_size 2 --per_device_eval_batch_size 4 --gradient_accumulation_steps 2 --learning_rate 2e-05 --max_length 512 --output_dir medico_quick_run --seed 42

#!/usr/bin/env python3
"""
Medico 2025 QUICK BASELINE - Evidence-Based Run
================================================
Goal: Prove the pipeline works end-to-end with actual metrics
Time: 30-60 minutes (NOT 20 hours!)
Output: All required artifacts for Prof Lee

Prof's Requirements:
✓ Training + evaluation without crashes/OOM
✓ Actual metrics produced
✓ NO disabling evaluation as workaround
✓ Evidence: config, logs, predictions, metrics
"""

import os
import json
import torch
import random
import numpy as np
import requests
from pathlib import Path
from datetime import datetime
from PIL import Image

print("="*80)
print("MEDICO 2025 QUICK BASELINE RUN")
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# STEP 0: CONFIGURATION (All hyperparameters documented)
# ============================================================================

CONFIG = {
    # Reproducibility
    "seed": 42,
    "pytorch_version": torch.__version__,
    
    # Dataset - SMALL SUBSET for speed
    "dataset_name": "SimulaMet/Kvasir-VQA-x1",
    "train_samples": 500,      # Only 500 for quick training
    "eval_samples": 100,       # Only 100 for quick eval
    
    # Model
    "model_name": "google/paligemma-3b-pt-224",
    "model_type": "paligemma",
    
    # LoRA - Reduced for speed
    "lora_rank": 8,            # Reduced from 16
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "lora_target_modules": "all-linear",
    
    # Quantization
    "quantization_bit": 4,
    "bnb_4bit_quant_type": "nf4",
    
    # Training - Fast settings
    "num_train_epochs": 1,     # Just 1 epoch
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 2,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_length": 256,         # Shorter = faster
    
    # Memory optimization
    "gradient_checkpointing": True,
    "freeze_vit": True,
    
    # Evaluation
    "eval_strategy": "epoch",
    "per_device_eval_batch_size": 4,
    
    # Checkpointing
    "save_strategy": "epoch",
    "save_total_limit": 1,
    "logging_steps": 10,
    
    # Output
    "output_dir": "./medico_quick_run",
    "run_timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
}

# ============================================================================
# STEP 1: SETUP
# ============================================================================

print("Step 1: Setup and Reproducibility")
print("-" * 80)

def set_seed(seed):
    """Ensure reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"✓ All random seeds set to: {seed}")

set_seed(CONFIG["seed"])

# Create directories
output_dir = Path(CONFIG["output_dir"])
output_dir.mkdir(parents=True, exist_ok=True)
data_dir = Path("./data_quick")
data_dir.mkdir(parents=True, exist_ok=True)

print(f"✓ Output directory: {output_dir}")
print(f"✓ Data directory: {data_dir}")

# Check GPU
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"✓ GPU: {gpu_name} ({gpu_memory:.1f} GB)")
else:
    print("❌ No GPU available!")
    exit(1)

# Save configuration
config_path = output_dir / "config.json"
with open(config_path, 'w') as f:
    json.dump(CONFIG, f, indent=2)
print(f"✓ Configuration saved: {config_path}")

# ============================================================================
# STEP 2: PREPARE DATA
# ============================================================================

print("\n" + "="*80)
print("Step 2: Data Preparation")
print("-" * 80)

from datasets import load_dataset

print(f"Downloading dataset: {CONFIG['dataset_name']}")
dataset = load_dataset(CONFIG['dataset_name'])

print(f"\nOriginal dataset sizes:")
print(f"  Train: {len(dataset['train']):,} samples")
print(f"  Test:  {len(dataset['test']):,} samples")

# Create small subsets
print(f"\nCreating subsets with seed={CONFIG['seed']}...")
train_subset = dataset['train'].shuffle(seed=CONFIG['seed']).select(range(CONFIG['train_samples']))
eval_subset = dataset['test'].shuffle(seed=CONFIG['seed']).select(range(CONFIG['eval_samples']))

print(f"  Train subset: {len(train_subset)} samples")
print(f"  Eval subset:  {len(eval_subset)} samples")

# Convert to ms-swift JSONL format
train_jsonl = data_dir / "train.jsonl"
eval_jsonl = data_dir / "eval.jsonl"

print("\nConverting to ms-swift format and downloading images...")
print("This may take a few minutes depending on network speed...")

def save_dataset_swift(dataset, jsonl_path, prefix):
    """Convert and save dataset in ms-swift format"""
    from PIL import Image as PILImage
    import requests
    from io import BytesIO
    
    with open(jsonl_path, 'w') as f:
        for idx, sample in enumerate(dataset):
            # Progress indicator
            if (idx + 1) % 100 == 0:
                print(f"  Processing {prefix}: {idx+1}/{len(dataset)}")
            
            # Handle image - could be PIL Image, URL, or local path
            if isinstance(sample['image'], str):
                # It's a string - check if URL or path
                if sample['image'].startswith('http://') or sample['image'].startswith('https://'):
                    # It's a URL - download it
                    try:
                        response = requests.get(sample['image'], timeout=10)
                        response.raise_for_status()
                        img = PILImage.open(BytesIO(response.content))
                    except Exception as e:
                        print(f"    Warning: Failed to download image {idx}: {e}")
                        continue
                else:
                    # It's a local path - load it
                    img = PILImage.open(sample['image'])
            else:
                # It's already a PIL Image
                img = sample['image']
            
            # Convert to RGB if needed (some images might be grayscale or RGBA)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Save image
            img_path = data_dir / f"{prefix}_{idx}.jpg"
            img.save(img_path, 'JPEG')
            
            # Create JSONL entry
            entry = {
                "messages": [
                    {"role": "user", "content": f"<image>{sample['question']}"},
                    {"role": "assistant", "content": sample['answer']}
                ],
                "images": [str(img_path)]
            }
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

save_dataset_swift(train_subset, train_jsonl, "train")
save_dataset_swift(eval_subset, eval_jsonl, "eval")

print(f"✓ Train data: {train_jsonl}")
print(f"✓ Eval data:  {eval_jsonl}")

# ============================================================================
# STEP 3: TRAINING
# ============================================================================

print("\n" + "="*80)
print("Step 3: Model Training")
print("-" * 80)

train_cmd = (
    f"swift sft "
    f"--model_type {CONFIG['model_type']} "
    f"--model {CONFIG['model_name']} "
    f"--dataset {str(train_jsonl)} "
    f"--val_dataset {str(eval_jsonl)} "
    f"--sft_type lora "
    f"--lora_rank {CONFIG['lora_rank']} "
    f"--lora_alpha {CONFIG['lora_alpha']} "
    f"--lora_dropout {CONFIG['lora_dropout']} "
    f"--lora_target_modules {CONFIG['lora_target_modules']} "
    f"--quantization_bit {CONFIG['quantization_bit']} "
    f"--bnb_4bit_quant_type {CONFIG['bnb_4bit_quant_type']} "
    f"--num_train_epochs {CONFIG['num_train_epochs']} "
    f"--per_device_train_batch_size {CONFIG['per_device_train_batch_size']} "
    f"--per_device_eval_batch_size {CONFIG['per_device_eval_batch_size']} "
    f"--gradient_accumulation_steps {CONFIG['gradient_accumulation_steps']} "
    f"--learning_rate {CONFIG['learning_rate']} "
    f"--weight_decay {CONFIG['weight_decay']} "
    f"--warmup_ratio {CONFIG['warmup_ratio']} "
    f"--max_length {CONFIG['max_length']} "
    f"--gradient_checkpointing {str(CONFIG['gradient_checkpointing']).lower()} "
    f"--freeze_vit {str(CONFIG['freeze_vit']).lower()} "
    f"--eval_strategy {CONFIG['eval_strategy']} "
    f"--logging_steps {CONFIG['logging_steps']} "
    f"--save_strategy {CONFIG['save_strategy']} "
    f"--save_total_limit {CONFIG['save_total_limit']} "
    f"--output_dir {str(output_dir)} "
    f"--seed {CONFIG['seed']} "
    f"--report_to none"
)

# Save command
cmd_file = output_dir / "train_command.sh"
with open(cmd_file, 'w') as f:
    f.write("#!/bin/bash\n\n")
    f.write(train_cmd + "\n")

print(f"Training command saved: {cmd_file}\n")

# Calculate expected steps
effective_batch_size = CONFIG['per_device_train_batch_size'] * CONFIG['gradient_accumulation_steps']
num_gpus = torch.cuda.device_count()
effective_batch_size *= num_gpus
steps_per_epoch = CONFIG['train_samples'] // effective_batch_size
total_steps = steps_per_epoch * CONFIG['num_train_epochs']

print(f"Training configuration:")
print(f"  Effective batch size: {effective_batch_size}")
print(f"  Steps per epoch: {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Expected time: ~30-45 minutes\n")

# Execute training with logging
import subprocess
import sys

log_file = output_dir / "train.log"
print(f"🚀 Starting training (logging to {log_file})...")
print("-" * 80)

# Write header to log
with open(log_file, 'w') as f:
    f.write("="*80 + "\n")
    f.write("MEDICO 2025 QUICK BASELINE - TRAINING LOG\n")
    f.write("="*80 + "\n")
    f.write(f"Start time: {datetime.now()}\n")
    f.write(f"Dataset: {CONFIG['dataset_name']}\n")
    f.write(f"Train samples: {CONFIG['train_samples']}\n")
    f.write(f"Eval samples: {CONFIG['eval_samples']}\n")
    f.write(f"Seed: {CONFIG['seed']}\n")
    f.write(f"Effective batch size: {effective_batch_size}\n")
    f.write(f"Total training steps: {total_steps}\n")
    f.write("="*80 + "\n\n")

# Run training
with open(log_file, 'a') as log_f:
    process = subprocess.Popen(
        train_cmd,  # No replace needed - already single line
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )
    
    for line in process.stdout:
        print(line, end='')
        sys.stdout.flush()
        log_f.write(line)
        log_f.flush()
    
    return_code = process.wait()

# Write footer
with open(log_file, 'a') as f:
    f.write("\n" + "="*80 + "\n")
    f.write(f"End time: {datetime.now()}\n")
    f.write(f"Return code: {return_code}\n")
    f.write("="*80 + "\n")

if return_code != 0:
    print(f"\n❌ Training failed with code {return_code}")
    print(f"Check log: {log_file}")
    sys.exit(1)

print(f"\n✅ Training completed successfully!")

# ============================================================================
# STEP 4: EVALUATION (Streaming Predictions)
# ============================================================================

print("\n" + "="*80)
print("Step 4: Evaluation (Streaming Predictions)")
print("-" * 80)

# Clean memory first
import gc
gc.collect()
torch.cuda.empty_cache()

# Find checkpoint
checkpoints = sorted([d for d in output_dir.iterdir() 
                     if d.is_dir() and d.name.startswith('checkpoint')])

if not checkpoints:
    print("❌ No checkpoint found!")
    sys.exit(1)

checkpoint_dir = checkpoints[-1]
print(f"✓ Loading checkpoint: {checkpoint_dir.name}")

# Load model using swift
from swift.llm import PtEngine, RequestConfig, InferRequest

try:
    engine = PtEngine(
        model_id_or_path=CONFIG['model_name'],
        adapters=str(checkpoint_dir),
        max_batch_size=CONFIG['per_device_eval_batch_size'],
        model_type=CONFIG['model_type']
    )
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

# Load eval data
print(f"\nLoading evaluation data...")
with open(eval_jsonl, 'r') as f:
    eval_data = [json.loads(line) for line in f]
print(f"✓ Loaded {len(eval_data)} evaluation samples")

# Run inference with streaming output
predictions_file = output_dir / "predictions.jsonl"
print(f"\nRunning inference (streaming to {predictions_file})...")

request_config = RequestConfig(max_tokens=64, temperature=0.0)
predictions = []
references = []

with open(predictions_file, 'w') as pred_f:
    for idx, sample in enumerate(eval_data):
        # Progress indicator
        if (idx + 1) % 20 == 0:
            print(f"  Progress: {idx+1}/{len(eval_data)}")
        
        # Prepare request
        question = sample['messages'][0]['content']
        ground_truth = sample['messages'][1]['content']
        image_path = sample['images'][0]
        
        try:
            # Run inference
            request = InferRequest(
                messages=[{'role': 'user', 'content': question}],
                images=[image_path]
            )
            result = engine.infer([request], request_config)[0]
            prediction = result.choices[0].message.content
            
        except Exception as e:
            print(f"    Warning: Failed on sample {idx}: {e}")
            prediction = "[ERROR]"
        
        # Stream to file immediately (memory efficient!)
        pred_entry = {
            "sample_id": idx,
            "question": question.replace('<image>', '').strip(),
            "ground_truth": ground_truth,
            "prediction": prediction,
            "image": os.path.basename(image_path)
        }
        pred_f.write(json.dumps(pred_entry, ensure_ascii=False) + '\n')
        pred_f.flush()  # Flush after each write
        
        # Keep for metrics computation
        predictions.append(prediction)
        references.append(ground_truth)

print(f"✓ Predictions saved: {predictions_file}")

# ============================================================================
# STEP 5: COMPUTE METRICS
# ============================================================================

print("\n" + "="*80)
print("Step 5: Computing Evaluation Metrics")
print("-" * 80)

from evaluate import load

# Load metrics
print("Loading metric evaluators...")
try:
    bleu = load("bleu")
    rouge = load("rouge")
    meteor = load("meteor")
    print("✓ Metrics loaded")
except Exception as e:
    print(f"❌ Failed to load metrics: {e}")
    sys.exit(1)

# Compute metrics
print("\nComputing metrics...")
print("  - BLEU...")
bleu_result = bleu.compute(predictions=predictions, 
                           references=[[r] for r in references])

print("  - ROUGE...")
rouge_result = rouge.compute(predictions=predictions, 
                             references=references)

print("  - METEOR...")
meteor_result = meteor.compute(predictions=predictions, 
                               references=references)

# Compile results
metrics = {
    "run_info": {
        "timestamp": CONFIG['run_timestamp'],
        "dataset": CONFIG['dataset_name'],
        "train_samples": CONFIG['train_samples'],
        "eval_samples": CONFIG['eval_samples'],
        "seed": CONFIG['seed'],
    },
    "model_config": {
        "base_model": CONFIG['model_name'],
        "lora_rank": CONFIG['lora_rank'],
        "lora_alpha": CONFIG['lora_alpha'],
        "quantization": f"{CONFIG['quantization_bit']}-bit",
        "num_epochs": CONFIG['num_train_epochs'],
    },
    "metrics": {
        "BLEU": round(bleu_result['bleu'], 4),
        "ROUGE-1": round(rouge_result['rouge1'], 4),
        "ROUGE-2": round(rouge_result['rouge2'], 4),
        "ROUGE-L": round(rouge_result['rougeL'], 4),
        "METEOR": round(meteor_result['meteor'], 4),
    }
}

# Save metrics
metrics_file = output_dir / "metrics.json"
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"✓ Metrics saved: {metrics_file}")

# ============================================================================
# STEP 6: SUMMARY
# ============================================================================

print("\n" + "="*80)
print("📊 FINAL RESULTS - EVIDENCE-BASED UPDATE")
print("="*80)

print(f"\n✅ Pipeline completed successfully!")
print(f"   Run timestamp: {CONFIG['run_timestamp']}")

print(f"\n📦 Dataset:")
print(f"   Name: {CONFIG['dataset_name']}")
print(f"   Train samples: {CONFIG['train_samples']}")
print(f"   Eval samples: {CONFIG['eval_samples']}")
print(f"   Seed: {CONFIG['seed']}")

print(f"\n🤖 Model:")
print(f"   Base: {CONFIG['model_name']}")
print(f"   LoRA: rank={CONFIG['lora_rank']}, alpha={CONFIG['lora_alpha']}")
print(f"   Quantization: {CONFIG['quantization_bit']}-bit {CONFIG['bnb_4bit_quant_type']}")
print(f"   Epochs: {CONFIG['num_train_epochs']}")

print(f"\n📈 Evaluation Metrics:")
print(f"   BLEU:      {metrics['metrics']['BLEU']:.4f}")
print(f"   ROUGE-1:   {metrics['metrics']['ROUGE-1']:.4f}")
print(f"   ROUGE-2:   {metrics['metrics']['ROUGE-2']:.4f}")
print(f"   ROUGE-L:   {metrics['metrics']['ROUGE-L']:.4f}")
print(f"   METEOR:    {metrics['metrics']['METEOR']:.4f}")

print(f"\n📁 Generated Artifacts (Evidence for Prof Lee):")
print(f"   1. config.json       → {config_path}")
print(f"   2. train.log         → {log_file}")
print(f"   3. predictions.jsonl → {predictions_file}")
print(f"   4. metrics.json      → {metrics_file}")
print(f"   5. checkpoint/       → {checkpoint_dir}")

print(f"\n📝 Sample Predictions:")
with open(predictions_file, 'r') as f:
    for i, line in enumerate(f):
        if i >= 3:
            break
        pred = json.loads(line)
        print(f"\n   Example {i+1}:")
        print(f"   Q: {pred['question'][:70]}...")
        print(f"   A: {pred['ground_truth'][:50]}...")
        print(f"   P: {pred['prediction'][:50]}...")

print("\n" + "="*80)
print("✅ QUICK RUN COMPLETE")
print("="*80)
print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("\nPipeline proven to work end-to-end with actual evaluation metrics!")
print("All artifacts generated for evidence-based update to Prof Lee.")
print("="*80)

#!/usr/bin/env python3
"""
Medico 2025 SIMPLIFIED BASELINE
================================
Minimal version with only essential ms-swift parameters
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
print("MEDICO 2025 SIMPLIFIED BASELINE RUN")
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    "seed": 42,
    "dataset_name": "SimulaMet/Kvasir-VQA-x1",
    "train_samples": 500,
    "eval_samples": 100,
    "model_name": "google/paligemma-3b-pt-224",
    "model_type": "paligemma",
    "num_train_epochs": 1,
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 2,
    "learning_rate": 2e-5,
    "max_length": 512,  # Increased from 256 to handle longer sequences
    "output_dir": "./medico_quick_run",
    "run_timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
}

# ============================================================================
# SETUP
# ============================================================================

print("Step 1: Setup")
print("-" * 80)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(CONFIG["seed"])

output_dir = Path(CONFIG["output_dir"])
output_dir.mkdir(parents=True, exist_ok=True)
data_dir = Path("./data_quick")
data_dir.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✓ GPU: {gpu_name}")
else:
    print("❌ No GPU!")
    exit(1)

config_path = output_dir / "config.json"
with open(config_path, 'w') as f:
    json.dump(CONFIG, f, indent=2)
print(f"✓ Configuration saved: {config_path}")

# ============================================================================
# DATA PREPARATION
# ============================================================================

print("\n" + "="*80)
print("Step 2: Data Preparation")
print("-" * 80)

train_jsonl = data_dir / "train.jsonl"
eval_jsonl = data_dir / "eval.jsonl"

if train_jsonl.exists() and eval_jsonl.exists():
    print(f"✓ Data already prepared!")
    print(f"  Train: {train_jsonl}")
    print(f"  Eval: {eval_jsonl}")
else:
    print("Downloading and preparing data...")
    from datasets import load_dataset
    
    dataset = load_dataset(CONFIG['dataset_name'])
    train_subset = dataset['train'].shuffle(seed=CONFIG['seed']).select(range(CONFIG['train_samples']))
    eval_subset = dataset['test'].shuffle(seed=CONFIG['seed']).select(range(CONFIG['eval_samples']))
    
    def save_dataset_swift(dataset, jsonl_path, prefix):
        from PIL import Image as PILImage
        from io import BytesIO
        
        with open(jsonl_path, 'w') as f:
            for idx, sample in enumerate(dataset):
                if (idx + 1) % 100 == 0:
                    print(f"  Processing {prefix}: {idx+1}/{len(dataset)}")
                
                if isinstance(sample['image'], str):
                    if sample['image'].startswith('http://') or sample['image'].startswith('https://'):
                        try:
                            response = requests.get(sample['image'], timeout=10)
                            response.raise_for_status()
                            img = PILImage.open(BytesIO(response.content))
                        except Exception as e:
                            print(f"    Warning: Failed {idx}: {e}")
                            continue
                    else:
                        img = PILImage.open(sample['image'])
                else:
                    img = sample['image']
                
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                img_path = data_dir / f"{prefix}_{idx}.jpg"
                img.save(img_path, 'JPEG')
                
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
    print(f"✓ Data prepared!")

# ============================================================================
# TRAINING - SIMPLIFIED COMMAND
# ============================================================================

print("\n" + "="*80)
print("Step 3: Model Training")
print("-" * 80)

# Simplified command with only essential parameters
train_cmd = (
    f"swift sft "
    f"--model_type {CONFIG['model_type']} "
    f"--model {CONFIG['model_name']} "
    f"--dataset {str(train_jsonl)} "
    f"--val_dataset {str(eval_jsonl)} "
    f"--num_train_epochs {CONFIG['num_train_epochs']} "
    f"--per_device_train_batch_size {CONFIG['per_device_train_batch_size']} "
    f"--per_device_eval_batch_size {CONFIG['per_device_eval_batch_size']} "
    f"--gradient_accumulation_steps {CONFIG['gradient_accumulation_steps']} "
    f"--learning_rate {CONFIG['learning_rate']} "
    f"--max_length {CONFIG['max_length']} "
    f"--output_dir {str(output_dir)} "
    f"--seed {CONFIG['seed']}"
)

cmd_file = output_dir / "train_command.sh"
with open(cmd_file, 'w') as f:
    f.write("#!/bin/bash\n\n")
    f.write(train_cmd + "\n")

print(f"Training command saved: {cmd_file}")
print(f"\nCommand:")
print(train_cmd)
print(f"\n🚀 Starting training...")
print("-" * 80)

# Execute training
import subprocess
import sys

log_file = output_dir / "train.log"

with open(log_file, 'w') as f:
    f.write("="*80 + "\n")
    f.write("MEDICO 2025 SIMPLIFIED BASELINE - TRAINING LOG\n")
    f.write("="*80 + "\n")
    f.write(f"Start time: {datetime.now()}\n")
    f.write(f"Configuration: {json.dumps(CONFIG, indent=2)}\n")
    f.write("="*80 + "\n\n")

with open(log_file, 'a') as log_f:
    process = subprocess.Popen(
        train_cmd,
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

with open(log_file, 'a') as f:
    f.write("\n" + "="*80 + "\n")
    f.write(f"End time: {datetime.now()}\n")
    f.write(f"Return code: {return_code}\n")
    f.write("="*80 + "\n")

if return_code != 0:
    print(f"\n❌ Training failed with code {return_code}")
    print(f"Check log: {log_file}")
    sys.exit(1)

print(f"\n✅ Training completed!")

# ============================================================================
# EVALUATION
# ============================================================================

print("\n" + "="*80)
print("Step 4: Evaluation")
print("-" * 80)

import gc
gc.collect()
torch.cuda.empty_cache()

# Find checkpoint
checkpoints = sorted([d for d in output_dir.iterdir() 
                     if d.is_dir() and (d.name.startswith('checkpoint') or d.name.startswith('v'))])

if not checkpoints:
    print("❌ No checkpoint found!")
    sys.exit(1)

checkpoint_dir = checkpoints[-1]
print(f"✓ Using checkpoint: {checkpoint_dir.name}")

# Load for evaluation
from swift.llm import PtEngine, RequestConfig, InferRequest

try:
    engine = PtEngine(
        model_id_or_path=CONFIG['model_name'],
        adapters=str(checkpoint_dir),
        max_batch_size=CONFIG['per_device_eval_batch_size'],
        model_type=CONFIG['model_type']
    )
    print("✓ Model loaded")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

# Load eval data
with open(eval_jsonl, 'r') as f:
    eval_data = [json.loads(line) for line in f]

print(f"Running inference on {len(eval_data)} samples...")

predictions_file = output_dir / "predictions.jsonl"
request_config = RequestConfig(max_tokens=64, temperature=0.0)
predictions = []
references = []

with open(predictions_file, 'w') as pred_f:
    for idx, sample in enumerate(eval_data):
        if (idx + 1) % 20 == 0:
            print(f"  Progress: {idx+1}/{len(eval_data)}")
        
        question = sample['messages'][0]['content']
        ground_truth = sample['messages'][1]['content']
        image_path = sample['images'][0]
        
        try:
            request = InferRequest(
                messages=[{'role': 'user', 'content': question}],
                images=[image_path]
            )
            result = engine.infer([request], request_config)[0]
            prediction = result.choices[0].message.content
        except Exception as e:
            print(f"    Warning: Failed on {idx}: {e}")
            prediction = "[ERROR]"
        
        pred_entry = {
            "sample_id": idx,
            "question": question.replace('<image>', '').strip(),
            "ground_truth": ground_truth,
            "prediction": prediction,
        }
        pred_f.write(json.dumps(pred_entry, ensure_ascii=False) + '\n')
        pred_f.flush()
        
        predictions.append(prediction)
        references.append(ground_truth)

print(f"✓ Predictions saved: {predictions_file}")

# ============================================================================
# METRICS
# ============================================================================

print("\n" + "="*80)
print("Step 5: Computing Metrics")
print("-" * 80)

from evaluate import load

bleu = load("bleu")
rouge = load("rouge")
meteor = load("meteor")

bleu_result = bleu.compute(predictions=predictions, references=[[r] for r in references])
rouge_result = rouge.compute(predictions=predictions, references=references)
meteor_result = meteor.compute(predictions=predictions, references=references)

metrics = {
    "run_info": {
        "timestamp": CONFIG['run_timestamp'],
        "dataset": CONFIG['dataset_name'],
        "train_samples": CONFIG['train_samples'],
        "eval_samples": CONFIG['eval_samples'],
        "seed": CONFIG['seed'],
    },
    "metrics": {
        "BLEU": round(bleu_result['bleu'], 4),
        "ROUGE-1": round(rouge_result['rouge1'], 4),
        "ROUGE-2": round(rouge_result['rouge2'], 4),
        "ROUGE-L": round(rouge_result['rougeL'], 4),
        "METEOR": round(meteor_result['meteor'], 4),
    }
}

metrics_file = output_dir / "metrics.json"
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"✓ Metrics saved: {metrics_file}")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("📊 FINAL RESULTS")
print("="*80)

print(f"\n✅ Pipeline completed successfully!")
print(f"\n📈 Evaluation Metrics:")
for metric_name, value in metrics['metrics'].items():
    print(f"   {metric_name:12s}: {value:.4f}")

print(f"\n📁 Generated Artifacts:")
print(f"   config.json:       {config_path}")
print(f"   train.log:         {log_file}")
print(f"   predictions.jsonl: {predictions_file}")
print(f"   metrics.json:      {metrics_file}")
print(f"   checkpoint:        {checkpoint_dir}")

print("\n" + "="*80)
print("✅ QUICK RUN COMPLETE")
print("="*80)
print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

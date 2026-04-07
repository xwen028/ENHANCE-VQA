#!/usr/bin/env python3
"""
Florence-2 VQA Quick Demonstration
- Subset of data for fast training
- Full evaluation with streaming predictions
- All required outputs for Prof Lee
"""

import os
import json
import time
import torch
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List
from datasets import load_dataset
from transformers import (
    AutoProcessor, 
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model
from evaluate import load
import sys

# ============================================================
# CONFIGURATION
# ============================================================

class Config:
    # Model
    MODEL_NAME = "microsoft/Florence-2-base"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # QUICK DEMO SETTINGS (adjust for speed)
    SUBSET_TRAIN = 1000      # Use 1000 training samples
    SUBSET_VAL = 200         # Use 200 validation samples
    NUM_EPOCHS = 2           # Just 2 epochs for demo
    
    # Training hyperparameters (from paper)
    LEARNING_RATE = 9.59e-5 / 4
    BATCH_SIZE_PER_DEVICE = 2
    GRADIENT_ACCUMULATION_STEPS = 8  # Smaller for demo
    WEIGHT_DECAY = 0.071
    WARMUP_STEPS = 0
    
    # LoRA configuration
    LORA_RANK = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05478
    LORA_TARGET_MODULES = ["q_proj", "v_proj"]
    
    # Data
    SEED = 42
    MAX_LENGTH = 512
    
    # Training
    FP16 = True
    DATALOADER_NUM_WORKERS = 4
    
    # Output
    OUTPUT_DIR = "./florence2_quick_demo"
    PREDICTIONS_FILE = "./florence2_quick_demo/predictions.jsonl"
    METRICS_FILE = "./florence2_quick_demo/metrics.json"
    LOG_FILE = "./florence2_quick_demo/train.log"

config = Config()

# Setup logging
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
log_file = open(config.LOG_FILE, 'w')

def log_print(msg):
    """Print and log to file"""
    print(msg)
    log_file.write(msg + '\n')
    log_file.flush()

log_print("="*60)
log_print("FLORENCE-2 VQA QUICK DEMONSTRATION")
log_print("="*60)
log_print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
log_print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
log_print(f"PyTorch version: {torch.__version__}")

# ============================================================
# HYPERPARAMETERS SUMMARY
# ============================================================

hyperparams = {
    "model": config.MODEL_NAME,
    "subset_train": config.SUBSET_TRAIN,
    "subset_val": config.SUBSET_VAL,
    "num_epochs": config.NUM_EPOCHS,
    "learning_rate": config.LEARNING_RATE,
    "batch_size_per_device": config.BATCH_SIZE_PER_DEVICE,
    "gradient_accumulation_steps": config.GRADIENT_ACCUMULATION_STEPS,
    "effective_batch_size": config.BATCH_SIZE_PER_DEVICE * config.GRADIENT_ACCUMULATION_STEPS,
    "weight_decay": config.WEIGHT_DECAY,
    "lora_rank": config.LORA_RANK,
    "lora_alpha": config.LORA_ALPHA,
    "lora_dropout": config.LORA_DROPOUT,
    "lora_target_modules": config.LORA_TARGET_MODULES,
    "seed": config.SEED,
    "fp16": config.FP16,
}

log_print("\n" + "="*60)
log_print("HYPERPARAMETERS")
log_print("="*60)
for key, value in hyperparams.items():
    log_print(f"  {key}: {value}")

# Save hyperparameters
with open(f"{config.OUTPUT_DIR}/hyperparameters.json", 'w') as f:
    json.dump(hyperparams, f, indent=2)

# ============================================================
# LOAD MODEL AND PROCESSOR
# ============================================================

log_print("\n" + "="*60)
log_print("LOADING MODEL AND PROCESSOR")
log_print("="*60)

processor = AutoProcessor.from_pretrained(
    config.MODEL_NAME,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    config.MODEL_NAME,
    trust_remote_code=True,
    torch_dtype=torch.float16 if config.FP16 else torch.float32,
    attn_implementation="eager"
).to(config.DEVICE)

log_print(f"✅ Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

# ============================================================
# APPLY LORA
# ============================================================

log_print("\n" + "="*60)
log_print("APPLYING LORA")
log_print("="*60)

lora_config = LoraConfig(
    r=config.LORA_RANK,
    lora_alpha=config.LORA_ALPHA,
    target_modules=config.LORA_TARGET_MODULES,
    lora_dropout=config.LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
log_print(f"Trainable params: {trainable_params:,}")
log_print(f"All params: {total_params:,}")
log_print(f"Trainable %: {100 * trainable_params / total_params:.4f}")

# ============================================================
# LOAD AND SUBSET DATASET
# ============================================================

log_print("\n" + "="*60)
log_print("LOADING DATASET")
log_print("="*60)

dataset = load_dataset("SimulaMet-HOST/Kvasir-VQA", split="raw")
log_print(f"Full dataset: {len(dataset):,} samples")

# Create subset
import random
random.seed(config.SEED)
train_indices = random.sample(range(len(dataset)), config.SUBSET_TRAIN + config.SUBSET_VAL)

train_dataset = dataset.select(train_indices[:config.SUBSET_TRAIN])
eval_dataset = dataset.select(train_indices[config.SUBSET_TRAIN:])

log_print(f"✅ Train samples: {len(train_dataset):,}")
log_print(f"✅ Validation samples: {len(eval_dataset):,}")

# ============================================================
# PREPROCESSING
# ============================================================

log_print("\n" + "="*60)
log_print("PREPROCESSING")
log_print("="*60)

def preprocess_function(examples):
    images = [example for example in examples['image']]
    questions = examples['question']
    answers = examples['answer']
    
    prompts = [f"<VQA>{q}" for q in questions]
    
    inputs = processor(
        text=prompts,
        images=images,
        return_tensors=None,
        padding=False,
        truncation=False
    )
    
    labels = processor.tokenizer(
        answers,
        return_tensors=None,
        padding=False,
        truncation=False
    )
    
    inputs["labels"] = labels["input_ids"]
    return inputs

train_dataset_processed = train_dataset.map(
    preprocess_function,
    batched=True,
    batch_size=32,
    remove_columns=train_dataset.column_names,
    desc="Preprocessing train"
)

eval_dataset_processed = eval_dataset.map(
    preprocess_function,
    batched=True,
    batch_size=32,
    remove_columns=eval_dataset.column_names,
    desc="Preprocessing eval"
)

log_print(f"✅ Train processed: {len(train_dataset_processed):,}")
log_print(f"✅ Val processed: {len(eval_dataset_processed):,}")

# ============================================================
# DATA COLLATOR
# ============================================================

@dataclass
class Florence2DataCollator:
    processor: Any
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        pixel_values_list = []
        for f in features:
            pv = f['pixel_values']
            
            if isinstance(pv, torch.Tensor):
                pv_tensor = pv
            elif isinstance(pv, np.ndarray):
                pv_tensor = torch.from_numpy(pv)
            elif isinstance(pv, list):
                pv_tensor = torch.tensor(pv)
            else:
                raise TypeError(f"Unexpected pixel_values type: {type(pv)}")
            
            if pv_tensor.dim() == 2:
                raise ValueError(f"pixel_values missing channel dimension")
            elif pv_tensor.dim() == 3:
                if pv_tensor.shape[0] != 3:
                    if pv_tensor.shape[2] == 3:
                        pv_tensor = pv_tensor.permute(2, 0, 1)
            elif pv_tensor.dim() == 4:
                pv_tensor = pv_tensor.squeeze(0)
            
            pixel_values_list.append(pv_tensor)
        
        max_input_length = max(len(f['input_ids']) for f in features)
        max_label_length = max(len(f['labels']) for f in features)
        
        batch = {}
        batch['input_ids'] = []
        batch['attention_mask'] = []
        for f in features:
            input_ids = f['input_ids']
            padding_length = max_input_length - len(input_ids)
            padded_input_ids = input_ids + [self.processor.tokenizer.pad_token_id] * padding_length
            attention_mask = [1] * len(input_ids) + [0] * padding_length
            
            batch['input_ids'].append(padded_input_ids)
            batch['attention_mask'].append(attention_mask)
        
        batch['labels'] = []
        for f in features:
            labels = f['labels']
            padding_length = max_label_length - len(labels)
            padded_labels = labels + [-100] * padding_length
            batch['labels'].append(padded_labels)
        
        batch['input_ids'] = torch.tensor(batch['input_ids'], dtype=torch.long)
        batch['attention_mask'] = torch.tensor(batch['attention_mask'], dtype=torch.long)
        batch['labels'] = torch.tensor(batch['labels'], dtype=torch.long)
        batch['pixel_values'] = torch.stack(pixel_values_list)
        batch['pixel_values'] = batch['pixel_values'].to(dtype=torch.float16)
        
        return batch

data_collator = Florence2DataCollator(processor=processor)

# ============================================================
# EVALUATION METRICS WITH STREAMING
# ============================================================

log_print("\n" + "="*60)
log_print("LOADING EVALUATION METRICS")
log_print("="*60)

bleu_metric = load("bleu")
rouge_metric = load("rouge")
meteor_metric = load("meteor")

# Predictions file for streaming
predictions_file_handle = None

def compute_metrics(eval_preds):
    """Compute metrics with proper handling"""
    preds, labels = eval_preds
    
    # Handle predictions
    if isinstance(preds, tuple):
        preds = preds[0]
    
    # Convert to numpy if needed
    if isinstance(preds, list):
        preds = np.array(preds)
    
    # Ensure 2D
    if preds.ndim == 3:
        preds = preds[:, 0, :]
    
    # Decode predictions
    decoded_preds = processor.tokenizer.batch_decode(preds, skip_special_tokens=True)
    
    # Handle labels
    if isinstance(labels, list):
        labels = np.array(labels)
    
    labels = np.where(labels != -100, labels, processor.tokenizer.pad_token_id)
    decoded_labels = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Clean
    decoded_preds = [p.strip() for p in decoded_preds]
    decoded_labels = [l.strip() for l in decoded_labels]
    
    # Format for BLEU
    decoded_labels_for_bleu = [[l] for l in decoded_labels]
    
    # Compute metrics
    try:
        bleu_result = bleu_metric.compute(predictions=decoded_preds, references=decoded_labels_for_bleu)
        rouge_result = rouge_metric.compute(predictions=decoded_preds, references=decoded_labels)
        meteor_result = meteor_metric.compute(predictions=decoded_preds, references=decoded_labels)
        
        return {
            "bleu": bleu_result["bleu"],
            "rouge1": rouge_result["rouge1"],
            "rouge2": rouge_result["rouge2"],
            "rougeL": rouge_result["rougeL"],
            "meteor": meteor_result["meteor"]
        }
    except Exception as e:
        log_print(f"⚠️ Metric computation error: {str(e)}")
        return {
            "bleu": 0.0,
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0,
            "meteor": 0.0
        }

log_print("✅ Metrics loaded")

# ============================================================
# CUSTOM TRAINER FOR STREAMING PREDICTIONS
# ============================================================

class StreamingPredictionTrainer(Trainer):
    def evaluation_loop(self, *args, **kwargs):
        """Override to stream predictions"""
        # Open predictions file
        global predictions_file_handle
        predictions_file_handle = open(config.PREDICTIONS_FILE, 'w')
        
        # Run normal evaluation
        output = super().evaluation_loop(*args, **kwargs)
        
        # Close file
        predictions_file_handle.close()
        predictions_file_handle = None
        
        return output
    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Override to stream each prediction"""
        # Run normal prediction
        loss, logits, labels = super().prediction_step(
            model, inputs, prediction_loss_only=False, ignore_keys=ignore_keys
        )
        
        # Stream predictions to file
        if logits is not None and predictions_file_handle is not None:
            if isinstance(logits, tuple):
                logits = logits[0]
            
            # Decode predictions
            preds = torch.argmax(logits, dim=-1)
            decoded_preds = processor.tokenizer.batch_decode(preds, skip_special_tokens=True)
            
            # Decode labels
            labels_copy = labels.clone()
            labels_copy[labels_copy == -100] = processor.tokenizer.pad_token_id
            decoded_labels = processor.tokenizer.batch_decode(labels_copy, skip_special_tokens=True)
            
            # Write to file (streaming)
            for pred, label in zip(decoded_preds, decoded_labels):
                prediction_entry = {
                    "prediction": pred.strip(),
                    "reference": label.strip()
                }
                predictions_file_handle.write(json.dumps(prediction_entry) + '\n')
                predictions_file_handle.flush()
        
        return (loss, logits, labels)

# ============================================================
# TRAINING ARGUMENTS
# ============================================================

log_print("\n" + "="*60)
log_print("CONFIGURING TRAINING")
log_print("="*60)

training_args = TrainingArguments(
    output_dir=config.OUTPUT_DIR,
    overwrite_output_dir=True,
    
    # Training schedule
    num_train_epochs=config.NUM_EPOCHS,
    per_device_train_batch_size=config.BATCH_SIZE_PER_DEVICE,
    gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
    
    # Optimizer
    learning_rate=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY,
    warmup_steps=config.WARMUP_STEPS,
    
    # Evaluation
    eval_strategy="epoch",
    per_device_eval_batch_size=1,
    eval_accumulation_steps=10,
    
    # Checkpointing
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",  # KEEP THIS - metrics enabled
    greater_is_better=True,
    
    # Logging
    logging_dir=f"{config.OUTPUT_DIR}/logs",
    logging_strategy="steps",
    logging_steps=10,
    report_to="none",
    
    # Performance
    fp16=config.FP16,
    dataloader_num_workers=config.DATALOADER_NUM_WORKERS,
    remove_unused_columns=False,
    
    # Reproducibility
    seed=config.SEED,
    push_to_hub=False,
)

effective_batch = config.BATCH_SIZE_PER_DEVICE * config.GRADIENT_ACCUMULATION_STEPS
steps_per_epoch = len(train_dataset_processed) // effective_batch
total_steps = steps_per_epoch * config.NUM_EPOCHS

log_print(f"✅ Training configured")
log_print(f"   Effective batch size: {effective_batch}")
log_print(f"   Steps per epoch: {steps_per_epoch}")
log_print(f"   Total steps: {total_steps}")
log_print(f"   Expected time: ~{total_steps * 30 / 3600:.1f} hours")

# ============================================================
# INITIALIZE TRAINER
# ============================================================

log_print("\n" + "="*60)
log_print("INITIALIZING TRAINER")
log_print("="*60)

trainer = StreamingPredictionTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset_processed,
    eval_dataset=eval_dataset_processed,
    compute_metrics=compute_metrics,  # ENABLED
    data_collator=data_collator,
)

log_print("✅ Trainer initialized with streaming predictions")

# ============================================================
# TRAINING
# ============================================================

log_print("\n" + "="*60)
log_print("STARTING TRAINING")
log_print("="*60)

start_time = time.time()

try:
    train_result = trainer.train()
    
    elapsed = time.time() - start_time
    log_print("\n" + "="*60)
    log_print("✅ TRAINING COMPLETED")
    log_print("="*60)
    log_print(f"Total time: {elapsed/3600:.2f} hours")
    log_print(f"Final train loss: {train_result.training_loss:.4f}")
    
    # Save final model
    final_path = f"{config.OUTPUT_DIR}/final_model"
    trainer.save_model(final_path)
    log_print(f"✅ Model saved to: {final_path}")
    
    # Get final metrics
    final_metrics = trainer.evaluate()
    log_print("\n" + "="*60)
    log_print("FINAL EVALUATION METRICS")
    log_print("="*60)
    for key, value in final_metrics.items():
        log_print(f"  {key}: {value:.4f}")
    
    # Save metrics
    with open(config.METRICS_FILE, 'w') as f:
        json.dump(final_metrics, f, indent=2)
    log_print(f"✅ Metrics saved to: {config.METRICS_FILE}")
    
    log_print(f"✅ Predictions saved to: {config.PREDICTIONS_FILE}")
    
except Exception as e:
    log_print("\n" + "="*60)
    log_print("❌ TRAINING FAILED")
    log_print("="*60)
    log_print(f"Error: {str(e)}")
    import traceback
    traceback.print_exc()
    traceback.print_exc(file=log_file)
    raise

finally:
    log_file.close()

log_print("\n" + "="*60)
log_print("SCRIPT COMPLETED")
log_print("="*60)
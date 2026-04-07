#!/usr/bin/env python3
"""
Florence-2 VQA Quick Demonstration - fixed
- Properly converts logits to token IDs before decoding
- Streaming predictions to avoid OOM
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

# ============================================================
# CONFIGURATION
# ============================================================

class Config:
    MODEL_NAME = "microsoft/Florence-2-base"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Quick demo settings
    SUBSET_TRAIN = 1000
    SUBSET_VAL = 200
    NUM_EPOCHS = 2
    
    # Training hyperparameters
    LEARNING_RATE = 9.59e-5 / 4
    BATCH_SIZE_PER_DEVICE = 2
    GRADIENT_ACCUMULATION_STEPS = 8
    WEIGHT_DECAY = 0.071
    WARMUP_STEPS = 0
    
    # LoRA
    LORA_RANK = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05478
    LORA_TARGET_MODULES = ["q_proj", "v_proj"]
    
    # Data
    SEED = 42
    MAX_LENGTH = 512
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
    print(msg)
    log_file.write(msg + '\n')
    log_file.flush()

log_print("="*60)
log_print("FLORENCE-2 VQA QUICK DEMONSTRATION - FIXED")
log_print("="*60)
log_print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
log_print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
log_print(f"PyTorch: {torch.__version__}")

# ============================================================
# HYPERPARAMETERS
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

with open(f"{config.OUTPUT_DIR}/hyperparameters.json", 'w') as f:
    json.dump(hyperparams, f, indent=2)

# ============================================================
# LOAD MODEL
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

log_print(f"✅ Model loaded: {sum(p.numel() for p in model.parameters()):,} params")

# ============================================================
# LORA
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
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
log_print(f"Trainable: {trainable:,} ({100*trainable/total:.4f}%)")

# ============================================================
# DATASET
# ============================================================

log_print("\n" + "="*60)
log_print("LOADING DATASET")
log_print("="*60)

dataset = load_dataset("SimulaMet-HOST/Kvasir-VQA", split="raw")
log_print(f"Full dataset: {len(dataset):,}")

import random
random.seed(config.SEED)
indices = random.sample(range(len(dataset)), config.SUBSET_TRAIN + config.SUBSET_VAL)

train_dataset = dataset.select(indices[:config.SUBSET_TRAIN])
eval_dataset = dataset.select(indices[config.SUBSET_TRAIN:])

log_print(f"✅ Train: {len(train_dataset):,}")
log_print(f"✅ Val: {len(eval_dataset):,}")

# ============================================================
# PREPROCESSING
# ============================================================

log_print("\n" + "="*60)
log_print("PREPROCESSING")
log_print("="*60)

def preprocess_function(examples):
    images = [ex for ex in examples['image']]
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
                raise TypeError(f"Unexpected type: {type(pv)}")
            
            if pv_tensor.dim() == 2:
                raise ValueError("Missing channel dim")
            elif pv_tensor.dim() == 3:
                if pv_tensor.shape[0] != 3 and pv_tensor.shape[2] == 3:
                    pv_tensor = pv_tensor.permute(2, 0, 1)
            elif pv_tensor.dim() == 4:
                pv_tensor = pv_tensor.squeeze(0)
            
            pixel_values_list.append(pv_tensor)
        
        max_input_len = max(len(f['input_ids']) for f in features)
        max_label_len = max(len(f['labels']) for f in features)
        
        batch = {}
        batch['input_ids'] = []
        batch['attention_mask'] = []
        
        for f in features:
            pad_len = max_input_len - len(f['input_ids'])
            batch['input_ids'].append(
                f['input_ids'] + [self.processor.tokenizer.pad_token_id] * pad_len
            )
            batch['attention_mask'].append(
                [1] * len(f['input_ids']) + [0] * pad_len
            )
        
        batch['labels'] = []
        for f in features:
            pad_len = max_label_len - len(f['labels'])
            batch['labels'].append(f['labels'] + [-100] * pad_len)
        
        batch['input_ids'] = torch.tensor(batch['input_ids'], dtype=torch.long)
        batch['attention_mask'] = torch.tensor(batch['attention_mask'], dtype=torch.long)
        batch['labels'] = torch.tensor(batch['labels'], dtype=torch.long)
        batch['pixel_values'] = torch.stack(pixel_values_list).to(dtype=torch.float16)
        
        return batch

data_collator = Florence2DataCollator(processor=processor)

# ============================================================
# METRICS - FIXED VERSION
# ============================================================

log_print("\n" + "="*60)
log_print("LOADING METRICS")
log_print("="*60)

bleu_metric = load("bleu")
rouge_metric = load("rouge")
meteor_metric = load("meteor")

def compute_metrics(eval_preds):
    """FIXED: Properly convert logits to token IDs"""
    preds, labels = eval_preds
    
    # Handle tuple
    if isinstance(preds, tuple):
        preds = preds[0]
    
    # Convert to numpy
    if isinstance(preds, list):
        preds = np.array(preds)
    
    # Handle 3D (beam search)
    if preds.ndim == 3:
        preds = preds[:, 0, :]
    
    # ⭐ CRITICAL FIX: Convert logits (floats) to token IDs (integers)
    preds = np.argmax(preds, axis=-1).astype(np.int64)
    
    # Now decode
    try:
        decoded_preds = processor.tokenizer.batch_decode(preds, skip_special_tokens=True)
    except Exception as e:
        log_print(f"⚠️ Decode error: {e}")
        log_print(f"   preds shape: {preds.shape}, dtype: {preds.dtype}")
        log_print(f"   preds sample: {preds[0][:10]}")
        raise
    
    # Handle labels
    if isinstance(labels, list):
        labels = np.array(labels)
    
    labels = np.where(labels != -100, labels, processor.tokenizer.pad_token_id)
    decoded_labels = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Clean
    decoded_preds = [p.strip() for p in decoded_preds]
    decoded_labels = [l.strip() for l in decoded_labels]
    
    # Compute metrics
    try:
        bleu = bleu_metric.compute(
            predictions=decoded_preds,
            references=[[l] for l in decoded_labels]
        )
        rouge = rouge_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels
        )
        meteor = meteor_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels
        )
        
        return {
            "bleu": bleu["bleu"],
            "rouge1": rouge["rouge1"],
            "rouge2": rouge["rouge2"],
            "rougeL": rouge["rougeL"],
            "meteor": meteor["meteor"]
        }
    except Exception as e:
        log_print(f"⚠️ Metrics error: {e}")
        return {
            "bleu": 0.0,
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0,
            "meteor": 0.0
        }

log_print("✅ Metrics loaded")

# ============================================================
# STREAMING TRAINER
# ============================================================

predictions_file_handle = None

class StreamingPredictionTrainer(Trainer):
    def evaluation_loop(self, *args, **kwargs):
        global predictions_file_handle
        predictions_file_handle = open(config.PREDICTIONS_FILE, 'w')
        output = super().evaluation_loop(*args, **kwargs)
        predictions_file_handle.close()
        predictions_file_handle = None
        return output
    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        loss, logits, labels = super().prediction_step(
            model, inputs, prediction_loss_only=False, ignore_keys=ignore_keys
        )
        
        # Stream predictions
        if logits is not None and predictions_file_handle is not None:
            if isinstance(logits, tuple):
                logits = logits[0]
            
            # Convert logits to IDs
            preds = torch.argmax(logits, dim=-1)
            decoded_preds = processor.tokenizer.batch_decode(preds, skip_special_tokens=True)
            
            # Decode labels
            labels_copy = labels.clone()
            labels_copy[labels_copy == -100] = processor.tokenizer.pad_token_id
            decoded_labels = processor.tokenizer.batch_decode(labels_copy, skip_special_tokens=True)
            
            # Write
            for pred, label in zip(decoded_preds, decoded_labels):
                predictions_file_handle.write(json.dumps({
                    "prediction": pred.strip(),
                    "reference": label.strip()
                }) + '\n')
                predictions_file_handle.flush()
        
        return (loss, logits, labels)

# ============================================================
# TRAINING ARGS
# ============================================================

log_print("\n" + "="*60)
log_print("TRAINING CONFIG")
log_print("="*60)

training_args = TrainingArguments(
    output_dir=config.OUTPUT_DIR,
    overwrite_output_dir=True,
    num_train_epochs=config.NUM_EPOCHS,
    per_device_train_batch_size=config.BATCH_SIZE_PER_DEVICE,
    gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
    learning_rate=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY,
    warmup_steps=config.WARMUP_STEPS,
    eval_strategy="epoch",
    per_device_eval_batch_size=1,
    eval_accumulation_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    greater_is_better=True,
    logging_dir=f"{config.OUTPUT_DIR}/logs",
    logging_strategy="steps",
    logging_steps=10,
    report_to="none",
    fp16=config.FP16,
    dataloader_num_workers=config.DATALOADER_NUM_WORKERS,
    remove_unused_columns=False,
    seed=config.SEED,
    push_to_hub=False,
)

eff_batch = config.BATCH_SIZE_PER_DEVICE * config.GRADIENT_ACCUMULATION_STEPS
steps_per_epoch = len(train_dataset_processed) // eff_batch
total_steps = steps_per_epoch * config.NUM_EPOCHS

log_print(f"✅ Configured")
log_print(f"   Effective batch: {eff_batch}")
log_print(f"   Steps/epoch: {steps_per_epoch}")
log_print(f"   Total steps: {total_steps}")

# ============================================================
# TRAINER
# ============================================================

log_print("\n" + "="*60)
log_print("INITIALIZING TRAINER")
log_print("="*60)

trainer = StreamingPredictionTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset_processed,
    eval_dataset=eval_dataset_processed,
    compute_metrics=compute_metrics,
    data_collator=data_collator,
)

log_print("✅ Trainer initialized")

# ============================================================
# TRAIN
# ============================================================

log_print("\n" + "="*60)
log_print("TRAINING")
log_print("="*60)

start_time = time.time()

try:
    train_result = trainer.train()
    
    elapsed = time.time() - start_time
    log_print("\n" + "="*60)
    log_print("✅ TRAINING COMPLETED")
    log_print("="*60)
    log_print(f"Time: {elapsed/3600:.2f} hours")
    log_print(f"Final loss: {train_result.training_loss:.4f}")
    
    # Save model
    final_path = f"{config.OUTPUT_DIR}/final_model"
    trainer.save_model(final_path)
    log_print(f"✅ Model saved: {final_path}")
    
    # Final eval
    final_metrics = trainer.evaluate()
    log_print("\n" + "="*60)
    log_print("FINAL METRICS")
    log_print("="*60)
    for key, value in final_metrics.items():
        log_print(f"  {key}: {value:.4f}")
    
    # Save metrics
    with open(config.METRICS_FILE, 'w') as f:
        json.dump(final_metrics, f, indent=2)
    log_print(f"✅ Metrics saved: {config.METRICS_FILE}")
    log_print(f"✅ Predictions saved: {config.PREDICTIONS_FILE}")
    
except Exception as e:
    log_print("\n" + "="*60)
    log_print("❌ FAILED")
    log_print("="*60)
    log_print(f"Error: {str(e)}")
    import traceback
    traceback.print_exc()
    traceback.print_exc(file=log_file)
    raise

finally:
    log_file.close()

log_print("="*60)
log_print("DONE")
log_print("="*60)
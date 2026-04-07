#!/usr/bin/env python3
"""
Florence-2 VQA Fine-tuning Script
Reproducing results from ImageCLEFmed 2025 paper
"""

import os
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
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model
from evaluate import load

print("="*60)
print("FLORENCE-2 VQA REPRODUCTION - TRAINING SCRIPT")
print("="*60)
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"PyTorch version: {torch.__version__}")

# ============================================================
# CONFIGURATION
# ============================================================

class Config:
    # Model
    MODEL_NAME = "microsoft/Florence-2-base"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Training hyperparameters
    LEARNING_RATE = 9.59e-5 / 4
    BATCH_SIZE_PER_DEVICE = 2
    GRADIENT_ACCUMULATION_STEPS = 32
    WEIGHT_DECAY = 0.071
    NUM_EPOCHS = 5
    WARMUP_STEPS = 0
    
    # LoRA configuration
    LORA_RANK = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05478
    LORA_TARGET_MODULES = ["q_proj", "v_proj"]
    
    # Data
    TRAIN_VAL_SPLIT = 0.1
    SEED = 42
    MAX_LENGTH = 512
    
    # Training
    FP16 = True
    EARLY_STOPPING_PATIENCE = 2
    DATALOADER_NUM_WORKERS = 4
    
    # Output
    OUTPUT_DIR = "./florence2_64_r16_reproduction"

config = Config()

# ============================================================
# LOAD MODEL AND PROCESSOR
# ============================================================

print("\n" + "="*60)
print("LOADING MODEL AND PROCESSOR")
print("="*60)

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

print(f"✅ Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

# ============================================================
# APPLY LORA
# ============================================================

print("\n" + "="*60)
print("APPLYING LORA")
print("="*60)

lora_config = LoraConfig(
    r=config.LORA_RANK,
    lora_alpha=config.LORA_ALPHA,
    target_modules=config.LORA_TARGET_MODULES,
    lora_dropout=config.LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ============================================================
# LOAD AND SPLIT DATASET
# ============================================================

print("\n" + "="*60)
print("LOADING DATASET")
print("="*60)

dataset = load_dataset("SimulaMet-HOST/Kvasir-VQA", split="raw")
print(f"✅ Dataset loaded: {len(dataset):,} samples")

dataset = dataset.train_test_split(
    test_size=config.TRAIN_VAL_SPLIT,
    seed=config.SEED
)
train_dataset = dataset["train"]
eval_dataset = dataset["test"]

print(f"✅ Train: {len(train_dataset):,} samples")
print(f"✅ Validation: {len(eval_dataset):,} samples")

# ============================================================
# PREPROCESSING FUNCTION
# ============================================================

print("\n" + "="*60)
print("DEFINING PREPROCESSING")
print("="*60)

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

print("✅ Preprocessing function defined")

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
                if len(pv) > 0 and isinstance(pv[0], list):
                    pv_tensor = torch.tensor(pv)
                else:
                    pv_tensor = torch.tensor(pv)
            else:
                raise TypeError(f"Unexpected pixel_values type: {type(pv)}")
            
            if pv_tensor.dim() == 2:
                raise ValueError(f"pixel_values missing channel dimension: {pv_tensor.shape}")
            elif pv_tensor.dim() == 3:
                if pv_tensor.shape[0] != 3:
                    if pv_tensor.shape[2] == 3:
                        pv_tensor = pv_tensor.permute(2, 0, 1)
            elif pv_tensor.dim() == 4:
                pv_tensor = pv_tensor.squeeze(0)
            
            if pv_tensor.dim() != 3 or pv_tensor.shape[0] != 3:
                raise ValueError(f"Invalid pixel_values shape: {pv_tensor.shape}")
            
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
print("✅ Data collator defined")

# ============================================================
# PREPROCESS DATASETS
# ============================================================

print("\n" + "="*60)
print("PREPROCESSING DATASETS")
print("="*60)
print("This may take 60-90 minutes...\n")

train_dataset_processed = train_dataset.map(
    preprocess_function,
    batched=True,
    batch_size=32,
    remove_columns=train_dataset.column_names,
    desc="Preprocessing train"
)
print(f"✅ Training set processed: {len(train_dataset_processed):,} samples")

eval_dataset_processed = eval_dataset.map(
    preprocess_function,
    batched=True,
    batch_size=32,
    remove_columns=eval_dataset.column_names,
    desc="Preprocessing eval"
)
print(f"✅ Validation set processed: {len(eval_dataset_processed):,} samples")

# ============================================================
# EVALUATION METRICS
# ============================================================

print("\n" + "="*60)
print("LOADING EVALUATION METRICS")
print("="*60)

bleu_metric = load("bleu")
rouge_metric = load("rouge")
meteor_metric = load("meteor")

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    
    # Handle predictions - they might be tuples or nested structures
    if isinstance(preds, tuple):
        preds = preds[0]
    
    # Convert to numpy array if needed
    if isinstance(preds, list):
        preds = np.array(preds)
    
    # Ensure preds is 2D: [batch_size, sequence_length]
    if preds.ndim == 3:
        # If shape is [batch, beam, seq_len], take first beam
        preds = preds[:, 0, :]
    elif preds.ndim == 1:
        # If flattened, reshape (this shouldn't happen but just in case)
        preds = preds.reshape(-1, 1)
    
    # Now decode - preds should be [batch_size, seq_len]
    try:
        decoded_preds = processor.tokenizer.batch_decode(preds, skip_special_tokens=True)
    except TypeError as e:
        print(f"Error decoding predictions. Shape: {preds.shape}, dtype: {preds.dtype}")
        print(f"First few elements: {preds[:2] if len(preds) > 0 else 'empty'}")
        raise e
    
    # Handle labels
    if isinstance(labels, list):
        labels = np.array(labels)
    
    # Mask padding tokens
    labels = np.where(labels != -100, labels, processor.tokenizer.pad_token_id)
    
    # Decode labels
    decoded_labels = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]
    
    decoded_labels_for_bleu = [[label] for label in decoded_labels]
    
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

print("✅ Metrics loaded")

# ============================================================
# TRAINING ARGUMENTS
# ============================================================

print("\n" + "="*60)
print("CONFIGURING TRAINING")
print("="*60)

training_args = TrainingArguments(
    output_dir=config.OUTPUT_DIR,
    overwrite_output_dir=True,
    num_train_epochs=config.NUM_EPOCHS,
    per_device_train_batch_size=config.BATCH_SIZE_PER_DEVICE,
    per_device_eval_batch_size=1,  # Reduced for memory
    gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
    learning_rate=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY,
    warmup_steps=config.WARMUP_STEPS,
    eval_strategy="epoch",
    eval_steps=None,
    eval_accumulation_steps=10,  # Prevent OOM during eval
    save_strategy="epoch",
    save_steps=None,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    greater_is_better=True,
    logging_dir=f"{config.OUTPUT_DIR}/logs",
    logging_strategy="steps",
    logging_steps=50,
    report_to="none",
    fp16=config.FP16,
    dataloader_num_workers=config.DATALOADER_NUM_WORKERS,
    remove_unused_columns=False,
    push_to_hub=False,
    seed=config.SEED,
)

print(f"✅ Training arguments configured")
print(f"   Effective batch size: {config.BATCH_SIZE_PER_DEVICE * config.GRADIENT_ACCUMULATION_STEPS}")
print(f"   Total steps: ~{len(train_dataset_processed) // (config.BATCH_SIZE_PER_DEVICE * config.GRADIENT_ACCUMULATION_STEPS) * config.NUM_EPOCHS:,}")

# ============================================================
# INITIALIZE TRAINER
# ============================================================

print("\n" + "="*60)
print("INITIALIZING TRAINER")
print("="*60)

early_stopping_callback = EarlyStoppingCallback(
    early_stopping_patience=config.EARLY_STOPPING_PATIENCE
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset_processed,
    eval_dataset=eval_dataset_processed,
    compute_metrics=None,
    callbacks=[early_stopping_callback],
    data_collator=data_collator,
)

print("✅ Trainer initialized")

# ============================================================
# START TRAINING
# ============================================================

print("\n" + "="*60)
print("STARTING TRAINING")
print("="*60)
print("This will take approximately 20-24 hours")
print("Monitor progress in the output below...\n")

start_time = time.time()

try:
    # Start training from beginning
    print(f"\n🚀 Starting training from scratch...")
    print(f"   All 5 epochs will be trained")
    print(f"   Metrics computation: DISABLED (for stability)")
    print(f"   Estimated time: 20-24 hours\n")
    
    train_result = trainer.train()
    
    end_time = time.time()
    training_time = end_time - start_time
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {training_time/3600:.2f} hours")
    print(f"Final train loss: {train_result.training_loss:.4f}")
    print(f"Total steps: {train_result.global_step:,}")
    
    # Save final model
    final_model_path = f"{config.OUTPUT_DIR}/final_model"
    trainer.save_model(final_model_path)
    print(f"✅ Model saved to: {final_model_path}")
    
except Exception as e:
    print("\n" + "="*60)
    print("❌ TRAINING FAILED")
    print("="*60)
    print(f"Error: {str(e)}")
    print(f"Last step: {trainer.state.global_step if hasattr(trainer.state, 'global_step') else 'Unknown'}")
    raise

print("\n" + "="*60)
print("SCRIPT COMPLETED")
print("="*60)

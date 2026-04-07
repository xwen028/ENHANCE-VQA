#!/usr/bin/env python3
"""
Standalone Evaluation Script for Medico 2025 Baseline
======================================================
Loads trained LoRA checkpoint and evaluates on test set.
"""

import os
import json
import torch
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

print("="*80)
print("MEDICO 2025 - STANDALONE EVALUATION")
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

CHECKPOINT_PATH = "/mnt/markwen/medico_quick_run/v2-20251224-060223/checkpoint-125"
OUTPUT_DIR = "./medico_quick_run/evaluation"
EVAL_SAMPLES = 100
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# LOAD MODEL AND PROCESSOR
# ============================================================================

print("Step 1: Loading Model and Processor")
print("-" * 80)

from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

# Use local cached model path (downloaded during training)
LOCAL_MODEL_PATH = "/home/xingdi/.cache/modelscope/hub/models/google/paligemma-3b-pt-224"

print(f"Loading processor from local cache: {LOCAL_MODEL_PATH}")
processor = AutoProcessor.from_pretrained(LOCAL_MODEL_PATH)

print(f"Loading trained checkpoint from: {CHECKPOINT_PATH}")
model = PaliGemmaForConditionalGeneration.from_pretrained(
    CHECKPOINT_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
)

model.eval()
print(f"✓ Model loaded successfully!")
print(f"  Model type: {type(model).__name__}")
print(f"  Device: {model.device}")

# ============================================================================
# LOAD EVALUATION DATASET
# ============================================================================

print("\nStep 2: Loading Evaluation Dataset")
print("-" * 80)

from datasets import load_dataset

dataset = load_dataset("SimulaMet/Kvasir-VQA-x1")
eval_subset = dataset['test'].shuffle(seed=SEED).select(range(EVAL_SAMPLES))
print(f"✓ Loaded {len(eval_subset)} evaluation samples")

# ============================================================================
# RUN INFERENCE
# ============================================================================

print("\nStep 3: Running Inference")
print("-" * 80)

predictions = []
references = []
errors = 0

with torch.no_grad():
    for idx, sample in enumerate(tqdm(eval_subset, desc="Evaluating")):
        try:
            # Get question and ground truth answer
            question = sample['question']
            gt_answer = sample['answer']
            image = sample['image']
            
            # Prepare input - use the same format as training
            prompt = f"{question}"
            inputs = processor(
                text=prompt,
                images=image,
                return_tensors="pt",
                padding=True,
            ).to(model.device)
            
            # Generate prediction
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
            
            # Decode prediction
            prediction = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            # Remove the prompt from the prediction if present
            if prompt in prediction:
                prediction = prediction.replace(prompt, "").strip()
            
            # Store results
            predictions.append({
                "question": question,
                "prediction": prediction,
                "ground_truth": gt_answer,
            })
            references.append(gt_answer)
            
            # Print first 5 examples
            if idx < 5:
                print(f"\nExample {idx + 1}:")
                print(f"  Q: {question}")
                print(f"  GT: {gt_answer}")
                print(f"  Pred: {prediction}")
        
        except Exception as e:
            errors += 1
            print(f"\n❌ Error on sample {idx}: {e}")
            predictions.append({
                "question": sample.get('question', 'N/A'),
                "prediction": "[ERROR]",
                "ground_truth": sample.get('answer', 'N/A'),
                "error": str(e),
            })
            references.append(sample.get('answer', 'N/A'))

print(f"\n✓ Generated {len(predictions)} predictions")
if errors > 0:
    print(f"⚠ {errors} errors encountered")

# ============================================================================
# SAVE PREDICTIONS
# ============================================================================

print("\nStep 4: Saving Predictions")
print("-" * 80)

predictions_file = Path(OUTPUT_DIR) / "predictions.jsonl"
with open(predictions_file, 'w') as f:
    for pred in predictions:
        f.write(json.dumps(pred) + '\n')
print(f"✓ Predictions saved: {predictions_file}")

# Also save as readable text
predictions_txt = Path(OUTPUT_DIR) / "predictions.txt"
with open(predictions_txt, 'w') as f:
    for idx, pred in enumerate(predictions):
        f.write(f"Sample {idx + 1}\n")
        f.write(f"Q: {pred['question']}\n")
        f.write(f"GT: {pred['ground_truth']}\n")
        f.write(f"Pred: {pred['prediction']}\n")
        f.write("-" * 80 + "\n")
print(f"✓ Readable predictions saved: {predictions_txt}")

# ============================================================================
# COMPUTE METRICS
# ============================================================================

print("\nStep 5: Computing Metrics")
print("-" * 80)

try:
    from evaluate import load
    
    # Extract predictions and references as lists of strings
    # Filter out error predictions
    valid_preds = []
    valid_refs = []
    for p, r in zip(predictions, references):
        if p['prediction'] != "[ERROR]":
            valid_preds.append(p['prediction'])
            valid_refs.append(r)
    
    print(f"Computing metrics on {len(valid_preds)}/{len(predictions)} valid predictions...")
    
    # Wrap references for BLEU (expects list of reference lists)
    ref_lists = [[r] for r in valid_refs]
    
    # Compute BLEU
    print("  Computing BLEU...")
    bleu = load("bleu")
    bleu_score = bleu.compute(predictions=valid_preds, references=ref_lists)
    
    # Compute ROUGE
    print("  Computing ROUGE...")
    rouge = load("rouge")
    rouge_scores = rouge.compute(predictions=valid_preds, references=valid_refs)
    
    # Compute METEOR (optional - may not be installed)
    meteor_score = {"meteor": 0.0}
    try:
        print("  Computing METEOR...")
        meteor = load("meteor")
        meteor_score = meteor.compute(predictions=valid_preds, references=valid_refs)
    except Exception as e:
        print(f"  ⚠ METEOR not available: {e}")
    
    # Compile metrics
    metrics = {
        "bleu": bleu_score.get("bleu", 0.0),
        "rouge1": rouge_scores.get("rouge1", 0.0),
        "rouge2": rouge_scores.get("rouge2", 0.0),
        "rougeL": rouge_scores.get("rougeL", 0.0),
        "meteor": meteor_score.get("meteor", 0.0),
        "num_total_samples": len(predictions),
        "num_valid_samples": len(valid_preds),
        "num_errors": errors,
        "checkpoint": CHECKPOINT_PATH,
        "timestamp": datetime.now().isoformat(),
    }
    
    print("\n" + "="*80)
    print("EVALUATION METRICS")
    print("="*80)
    print(f"BLEU:           {metrics['bleu']:.4f}")
    print(f"ROUGE-1:        {metrics['rouge1']:.4f}")
    print(f"ROUGE-2:        {metrics['rouge2']:.4f}")
    print(f"ROUGE-L:        {metrics['rougeL']:.4f}")
    print(f"METEOR:         {metrics['meteor']:.4f}")
    print(f"Valid Samples:  {metrics['num_valid_samples']}/{metrics['num_total_samples']}")
    print(f"Errors:         {metrics['num_errors']}")
    
    # Save metrics
    metrics_file = Path(OUTPUT_DIR) / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n✓ Metrics saved: {metrics_file}")
    
except Exception as e:
    print(f"❌ Error computing metrics: {e}")
    print("Predictions saved, but metrics computation failed.")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("EVALUATION COMPLETE!")
print("="*80)
print(f"Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"\nOutput files:")
print(f"  - {predictions_file}")
print(f"  - {predictions_txt}")
if 'metrics_file' in locals():
    print(f"  - {metrics_file}")

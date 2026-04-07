#!/usr/bin/env python3
"""
SIMPLE Evaluation Script - Loads everything from checkpoint
"""

import os
import json
import torch
import requests
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from io import BytesIO
from PIL import Image as PILImage

print("="*80)
print("SIMPLE EVALUATION (All from checkpoint)")
print("="*80)

# Paths
CHECKPOINT_PATH = "/mnt/markwen/medico_quick_run/v2-20251224-060223/checkpoint-125"
OUTPUT_DIR = "./medico_quick_run/evaluation"
EVAL_SAMPLES = 100
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# LOAD MODEL AND PROCESSOR FROM CHECKPOINT
# ============================================================================

print("Loading model and processor from checkpoint...")
print(f"Path: {CHECKPOINT_PATH}\n")

from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

# Try loading processor from checkpoint first
try:
    processor = AutoProcessor.from_pretrained(CHECKPOINT_PATH)
    print("✓ Loaded processor from checkpoint")
except:
    # Fallback to local cache
    LOCAL_CACHE = "/home/xingdi/.cache/modelscope/hub/models/google/paligemma-3b-pt-224"
    print(f"⚠ Loading processor from cache: {LOCAL_CACHE}")
    processor = AutoProcessor.from_pretrained(LOCAL_CACHE)
    print("✓ Loaded processor from cache")

# Load model
model = PaliGemmaForConditionalGeneration.from_pretrained(
    CHECKPOINT_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
)
model.eval()

print(f"✓ Model loaded: {type(model).__name__}")
print(f"  Device: {model.device}\n")

# ============================================================================
# LOAD EVALUATION DATASET
# ============================================================================

print("Loading evaluation dataset...")
from datasets import load_dataset

dataset = load_dataset("SimulaMet/Kvasir-VQA-x1")
eval_subset = dataset['test'].shuffle(seed=SEED).select(range(EVAL_SAMPLES))
print(f"✓ Loaded {len(eval_subset)} samples\n")

# ============================================================================
# RUN INFERENCE
# ============================================================================

print("Running inference...")
print("-" * 80)

predictions = []
references = []

with torch.no_grad():
    for idx, sample in enumerate(tqdm(eval_subset, desc="Evaluating")):
        try:
            question = sample['question']
            gt_answer = sample['answer']
            image = sample['image']
            
            # Handle image format - convert URL to PIL Image if needed
            if isinstance(image, str):
                if image.startswith('http'):
                    # Download image from URL
                    response = requests.get(image, timeout=10)
                    response.raise_for_status()
                    image = PILImage.open(BytesIO(response.content)).convert('RGB')
                else:
                    # Load from local path
                    image = PILImage.open(image).convert('RGB')
            elif not isinstance(image, PILImage.Image):
                # Convert other formats to PIL Image
                image = PILImage.fromarray(image).convert('RGB')
            
            # Prepare input
            inputs = processor(
                text=question,
                images=image,
                return_tensors="pt",
                padding=True,
            ).to(model.device)
            
            # Generate
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
            
            # Decode
            prediction = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            # Clean up prediction
            if question in prediction:
                prediction = prediction.replace(question, "").strip()
            
            predictions.append({
                "question": question,
                "prediction": prediction,
                "ground_truth": gt_answer,
            })
            references.append(gt_answer)
            
            # Show first 3 examples
            if idx < 3:
                print(f"\nExample {idx + 1}:")
                print(f"  Q: {question[:60]}...")
                print(f"  GT: {gt_answer}")
                print(f"  Pred: {prediction}")
        
        except Exception as e:
            print(f"\n❌ Error on sample {idx}: {e}")
            predictions.append({
                "question": sample.get('question', 'N/A'),
                "prediction": "[ERROR]",
                "ground_truth": sample.get('answer', 'N/A'),
            })
            references.append(sample.get('answer', 'N/A'))

print(f"\n✓ Completed {len(predictions)} predictions\n")

# ============================================================================
# SAVE PREDICTIONS
# ============================================================================

print("Saving predictions...")

predictions_file = Path(OUTPUT_DIR) / "predictions.jsonl"
with open(predictions_file, 'w') as f:
    for pred in predictions:
        f.write(json.dumps(pred) + '\n')
print(f"✓ Saved: {predictions_file}")

predictions_txt = Path(OUTPUT_DIR) / "predictions.txt"
with open(predictions_txt, 'w') as f:
    for idx, pred in enumerate(predictions):
        f.write(f"Sample {idx + 1}\n")
        f.write(f"Q: {pred['question']}\n")
        f.write(f"GT: {pred['ground_truth']}\n")
        f.write(f"Pred: {pred['prediction']}\n")
        f.write("-" * 80 + "\n")
print(f"✓ Saved: {predictions_txt}\n")

# ============================================================================
# COMPUTE METRICS
# ============================================================================

print("Computing metrics...")

try:
    from evaluate import load
    
    # Filter valid predictions
    valid_preds = [p['prediction'] for p in predictions if p['prediction'] != "[ERROR]"]
    valid_refs = [r for p, r in zip(predictions, references) if p['prediction'] != "[ERROR]"]
    
    print(f"Computing on {len(valid_preds)}/{len(predictions)} valid predictions...")
    
    # BLEU
    bleu = load("bleu")
    bleu_score = bleu.compute(
        predictions=valid_preds, 
        references=[[r] for r in valid_refs]
    )
    
    # ROUGE
    rouge = load("rouge")
    rouge_scores = rouge.compute(predictions=valid_preds, references=valid_refs)
    
    # METEOR (optional)
    try:
        meteor = load("meteor")
        meteor_score = meteor.compute(predictions=valid_preds, references=valid_refs)
    except:
        meteor_score = {"meteor": 0.0}
        print("⚠ METEOR not available")
    
    # Compile metrics
    metrics = {
        "bleu": bleu_score.get("bleu", 0.0),
        "rouge1": rouge_scores.get("rouge1", 0.0),
        "rouge2": rouge_scores.get("rouge2", 0.0),
        "rougeL": rouge_scores.get("rougeL", 0.0),
        "meteor": meteor_score.get("meteor", 0.0),
        "num_valid": len(valid_preds),
        "num_total": len(predictions),
        "checkpoint": CHECKPOINT_PATH,
        "timestamp": datetime.now().isoformat(),
    }
    
    print("\n" + "="*80)
    print("METRICS")
    print("="*80)
    print(f"BLEU:      {metrics['bleu']:.4f}")
    print(f"ROUGE-1:   {metrics['rouge1']:.4f}")
    print(f"ROUGE-2:   {metrics['rouge2']:.4f}")
    print(f"ROUGE-L:   {metrics['rougeL']:.4f}")
    print(f"METEOR:    {metrics['meteor']:.4f}")
    print(f"Samples:   {metrics['num_valid']}/{metrics['num_total']}")
    
    # Save metrics
    metrics_file = Path(OUTPUT_DIR) / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n✓ Saved: {metrics_file}")
    
except Exception as e:
    print(f"❌ Metrics computation failed: {e}")
    print("Predictions saved, but no metrics computed.")

print("\n" + "="*80)
print("DONE!")
print("="*80)
print(f"Check: {OUTPUT_DIR}/")

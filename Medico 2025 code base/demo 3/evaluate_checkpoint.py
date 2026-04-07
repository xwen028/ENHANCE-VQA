#!/usr/bin/env python3
"""
Standalone Evaluation Script for Medico 2025 Baseline
======================================================
Loads trained checkpoint and evaluates on test set with proper metrics.
"""

import os
import json
import torch
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from datasets import load_dataset

print("="*80)
print("MEDICO 2025 - STANDALONE EVALUATION")
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Path to your trained checkpoint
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

print("Loading processor...")
processor = AutoProcessor.from_pretrained("google/paligemma-3b-pt-224")

print("Loading base model...")
model = PaliGemmaForConditionalGeneration.from_pretrained(
    "google/paligemma-3b-pt-224",
    torch_dtype=torch.float16,
    device_map="auto",
)

print(f"Loading trained checkpoint from: {CHECKPOINT_PATH}")
# Load the trained weights
checkpoint = torch.load(f"{CHECKPOINT_PATH}/pytorch_model.bin", map_location="cpu")
model.load_state_dict(checkpoint, strict=False)

model.eval()
print(f"✓ Model loaded successfully!")
print(f"  Device: {model.device}")

# ============================================================================
# LOAD EVALUATION DATASET
# ============================================================================

print("\nStep 2: Loading Evaluation Dataset")
print("-" * 80)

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

with torch.no_grad():
    for idx, sample in enumerate(tqdm(eval_subset, desc="Evaluating")):
        try:
            # Get question and ground truth answer
            question = sample['question']
            gt_answer = sample['answer']
            image = sample['image']
            
            # Prepare input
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
            )
            
            # Decode prediction
            prediction = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            # Remove the question from the prediction (model sometimes repeats it)
            prediction = prediction.replace(prompt, "").strip()
            
            predictions.append({
                "question": question,
                "prediction": prediction,
                "ground_truth": gt_answer,
            })
            references.append(gt_answer)
            
            # Print first few examples
            if idx < 3:
                print(f"\nExample {idx + 1}:")
                print(f"  Q: {question}")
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

print(f"\n✓ Generated {len(predictions)} predictions")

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

# ============================================================================
# COMPUTE METRICS
# ============================================================================

print("\nStep 5: Computing Metrics")
print("-" * 80)

try:
    from evaluate import load
    
    # Extract predictions and references as lists of strings
    pred_texts = [p['prediction'] for p in predictions]
    ref_texts = [[r] for r in references]  # Wrap each reference in a list for BLEU
    
    # Compute BLEU
    bleu = load("bleu")
    bleu_score = bleu.compute(predictions=pred_texts, references=ref_texts)
    
    # Compute ROUGE
    rouge = load("rouge")
    rouge_scores = rouge.compute(predictions=pred_texts, references=references)
    
    # Compute METEOR
    try:
        meteor = load("meteor")
        meteor_score = meteor.compute(predictions=pred_texts, references=references)
    except:
        print("⚠ METEOR not available, skipping")
        meteor_score = {"meteor": 0.0}
    
    metrics = {
        "bleu": bleu_score.get("bleu", 0.0),
        "rouge1": rouge_scores.get("rouge1", 0.0),
        "rouge2": rouge_scores.get("rouge2", 0.0),
        "rougeL": rouge_scores.get("rougeL", 0.0),
        "meteor": meteor_score.get("meteor", 0.0),
        "num_samples": len(predictions),
        "timestamp": datetime.now().isoformat(),
    }
    
    print("\n" + "="*80)
    print("EVALUATION METRICS")
    print("="*80)
    print(f"BLEU:    {metrics['bleu']:.4f}")
    print(f"ROUGE-1: {metrics['rouge1']:.4f}")
    print(f"ROUGE-2: {metrics['rouge2']:.4f}")
    print(f"ROUGE-L: {metrics['rougeL']:.4f}")
    print(f"METEOR:  {metrics['meteor']:.4f}")
    print(f"Samples: {metrics['num_samples']}")
    
    # Save metrics
    metrics_file = Path(OUTPUT_DIR) / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n✓ Metrics saved: {metrics_file}")
    
except Exception as e:
    print(f"❌ Error computing metrics: {e}")
    print("Predictions saved, but metrics computation failed.")

print("\n" + "="*80)
print("EVALUATION COMPLETE!")
print("="*80)
print(f"Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

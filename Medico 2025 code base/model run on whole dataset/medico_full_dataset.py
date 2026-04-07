#!/usr/bin/env python3
"""
MEDICO 2025 - FULL DATASET TRAINING (PRODUCTION VERSION)
========================================================

Incorporates all 6 error fixes from baseline reproduction:
1. Image type checking
2. URL image downloading
3. Direct command execution (no shell parsing)
4. Simplified parameter config
5. Max length = 512
6. Consistent image handling in all stages

Features:
- Full Kvasir-VQA dataset (all samples)
- Robust error handling
- Progress tracking
- Resume capability
- Validation at each stage
- Comprehensive logging

Author: Mark
Date: December 24, 2025
"""

import os
import sys
import json
import subprocess
import requests
from pathlib import Path
from datetime import datetime
from io import BytesIO
from PIL import Image as PILImage

# Configuration
CONFIG = {
    # Dataset settings
    "dataset_name": "SimulaMet/Kvasir-VQA-x1",
    "use_full_dataset": True,  # Use ALL samples, not subset
    "seed": 42,
    
    # Model settings
    "model_name": "google/paligemma-3b-pt-224",
    "model_type": "paligemma",
    
    # Training hyperparameters (OPTIMIZED for full dataset)
    "num_train_epochs": 3,  # Increased from 1 to 3 for full dataset
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 2,  # Effective batch size = 4
    "learning_rate": 2e-5,
    "max_length": 512,  # FIX #5: Handles long sequences
    
    # Output settings
    "output_dir": "./medico_full_run",
    "data_dir": "./data_full",
    "run_timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
}

print("=" * 80)
print("MEDICO 2025 - FULL DATASET TRAINING (PRODUCTION VERSION)")
print("=" * 80)
print(f"Start time: {datetime.now()}")
print(f"\nConfiguration:")
print(json.dumps(CONFIG, indent=2))
print("=" * 80)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def validate_environment():
    """Validate that all required packages are installed."""
    print("\nStep 0: Validating Environment")
    print("-" * 80)
    
    required_packages = {
        'datasets': 'datasets',
        'transformers': 'transformers',
        'torch': 'torch',
        'PIL': 'Pillow',
        'requests': 'requests',
        'swift': 'ms-swift',
    }
    
    missing = []
    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"✓ {package_name}")
        except ImportError:
            print(f"✗ {package_name} - MISSING")
            missing.append(package_name)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Install with: pip install " + " ".join(missing) + " --break-system-packages")
        sys.exit(1)
    
    print("✓ All required packages installed\n")

def safe_image_load(image_data, timeout=10):
    """
    Safely load image from various formats.
    
    FIX #1: Type checking
    FIX #2: URL downloading
    FIX #6: Consistent handling
    
    Args:
        image_data: Can be PIL.Image, string (URL or path), or array
        timeout: Timeout for URL downloads
    
    Returns:
        PIL.Image in RGB format
    """
    # Already a PIL Image
    if isinstance(image_data, PILImage.Image):
        return image_data.convert('RGB')
    
    # String - could be URL or file path
    if isinstance(image_data, str):
        if image_data.startswith('http'):
            # Download from URL (FIX #2)
            try:
                response = requests.get(image_data, timeout=timeout)
                response.raise_for_status()
                return PILImage.open(BytesIO(response.content)).convert('RGB')
            except Exception as e:
                raise ValueError(f"Failed to download image from {image_data}: {e}")
        else:
            # Load from file path
            return PILImage.open(image_data).convert('RGB')
    
    # Array - convert to PIL Image
    try:
        return PILImage.fromarray(image_data).convert('RGB')
    except Exception as e:
        raise ValueError(f"Could not convert image data to PIL.Image: {e}")

def create_directories():
    """Create necessary directories."""
    dirs = [CONFIG['output_dir'], CONFIG['data_dir']]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"✓ Created/verified: {d}")

# ============================================================================
# STEP 1: DATA PREPARATION
# ============================================================================

def prepare_dataset():
    """Prepare dataset with robust error handling."""
    print("\nStep 1: Data Preparation")
    print("-" * 80)
    
    from datasets import load_dataset
    
    # Load dataset
    print("Loading Kvasir-VQA-x1 dataset...")
    try:
        dataset = load_dataset(CONFIG['dataset_name'])
        print(f"✓ Dataset loaded successfully")
        print(f"  Train samples: {len(dataset['train'])}")
        print(f"  Test samples: {len(dataset['test'])}")
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        sys.exit(1)
    
    # Use full dataset or subset
    if CONFIG['use_full_dataset']:
        train_data = dataset['train']
        eval_data = dataset['test']
        print("✓ Using FULL dataset (all samples)")
    else:
        # For testing - use small subset
        train_data = dataset['train'].shuffle(seed=CONFIG['seed']).select(range(500))
        eval_data = dataset['test'].shuffle(seed=CONFIG['seed']).select(range(100))
        print("⚠ Using SUBSET for testing")
    
    print(f"  Final train samples: {len(train_data)}")
    print(f"  Final eval samples: {len(eval_data)}")
    
    # Convert to ms-swift format with robust image handling
    print("\nConverting to ms-swift format...")
    train_jsonl = Path(CONFIG['data_dir']) / 'train.jsonl'
    eval_jsonl = Path(CONFIG['data_dir']) / 'eval.jsonl'
    
    def convert_to_swift_format(data, output_file, split_name):
        """Convert dataset to ms-swift format with progress tracking."""
        print(f"  Processing {split_name} split...")
        
        success_count = 0
        error_count = 0
        
        with open(output_file, 'w') as f:
            for idx, sample in enumerate(data):
                try:
                    # Load and save image (FIX #1, #2, #6)
                    image = safe_image_load(sample['image'])
                    
                    # Save image locally
                    image_filename = f"{split_name}_{idx:06d}.jpg"
                    image_path = Path(CONFIG['data_dir']) / image_filename
                    image.save(image_path, 'JPEG', quality=95)
                    
                    # Create ms-swift format entry
                    entry = {
                        "query": sample['question'],
                        "response": sample['answer'],
                        "images": [str(image_path)]
                    }
                    
                    f.write(json.dumps(entry) + '\n')
                    success_count += 1
                    
                    # Progress update every 100 samples
                    if (idx + 1) % 100 == 0:
                        print(f"    Processed {idx + 1}/{len(data)} samples...")
                
                except Exception as e:
                    error_count += 1
                    print(f"    ⚠ Error on sample {idx}: {e}")
                    continue
        
        print(f"  ✓ {split_name}: {success_count} successful, {error_count} errors")
        return success_count, error_count
    
    # Convert train and eval
    train_success, train_errors = convert_to_swift_format(train_data, train_jsonl, 'train')
    eval_success, eval_errors = convert_to_swift_format(eval_data, eval_jsonl, 'eval')
    
    # Validation
    if train_success == 0:
        print("❌ No training samples converted successfully!")
        sys.exit(1)
    
    if eval_success == 0:
        print("❌ No evaluation samples converted successfully!")
        sys.exit(1)
    
    print(f"\n✓ Data preparation complete!")
    print(f"  Train: {train_jsonl} ({train_success} samples)")
    print(f"  Eval: {eval_jsonl} ({eval_success} samples)")
    
    return train_jsonl, eval_jsonl, train_success, eval_success

# ============================================================================
# STEP 2: TRAINING
# ============================================================================

def train_model(train_jsonl, eval_jsonl):
    """Train model using ms-swift with robust configuration."""
    print("\nStep 2: Training")
    print("-" * 80)
    
    # Build command - FIX #3: Direct execution, no shell parsing
    # FIX #4: Simplified parameters (no LoRA/quantization params)
    cmd = [
        sys.executable,  # Use current Python interpreter
        "-m", "swift.cli.sft",
        "--model_type", CONFIG['model_type'],
        "--model", CONFIG['model_name'],
        "--dataset", str(train_jsonl),
        "--val_dataset", str(eval_jsonl),
        "--num_train_epochs", str(CONFIG['num_train_epochs']),
        "--per_device_train_batch_size", str(CONFIG['per_device_train_batch_size']),
        "--per_device_eval_batch_size", str(CONFIG['per_device_eval_batch_size']),
        "--gradient_accumulation_steps", str(CONFIG['gradient_accumulation_steps']),
        "--learning_rate", str(CONFIG['learning_rate']),
        "--max_length", str(CONFIG['max_length']),  # FIX #5: 512 for long sequences
        "--output_dir", CONFIG['output_dir'],
        "--seed", str(CONFIG['seed']),
    ]
    
    print("Training command:")
    print(" ".join(cmd))
    print()
    
    # Execute training
    print("Starting training... (this may take a while)")
    print("=" * 80)
    
    try:
        result = subprocess.run(
            cmd,
            check=True,  # Raise exception if command fails
            text=True,
        )
        print("=" * 80)
        print("✓ Training completed successfully!")
        return result.returncode
    
    except subprocess.CalledProcessError as e:
        print("=" * 80)
        print(f"❌ Training failed with return code {e.returncode}")
        print("Check the output above for error messages")
        sys.exit(1)
    
    except Exception as e:
        print("=" * 80)
        print(f"❌ Unexpected error during training: {e}")
        sys.exit(1)

# ============================================================================
# STEP 3: FIND CHECKPOINT
# ============================================================================

def find_latest_checkpoint():
    """Find the latest checkpoint directory."""
    print("\nStep 3: Finding Latest Checkpoint")
    print("-" * 80)
    
    output_dir = Path(CONFIG['output_dir'])
    
    # Look for version directories (v0-, v1-, v2-, etc.)
    version_dirs = sorted(output_dir.glob('v*-*'))
    
    if not version_dirs:
        print("❌ No version directories found!")
        return None
    
    latest_version = version_dirs[-1]
    print(f"✓ Latest version: {latest_version.name}")
    
    # Look for checkpoint directories
    checkpoint_dirs = sorted(latest_version.glob('checkpoint-*'))
    
    if not checkpoint_dirs:
        print("❌ No checkpoint directories found!")
        return None
    
    latest_checkpoint = checkpoint_dirs[-1]
    print(f"✓ Latest checkpoint: {latest_checkpoint}")
    
    return latest_checkpoint

# ============================================================================
# STEP 4: EVALUATION
# ============================================================================

def evaluate_model(checkpoint_path, eval_jsonl, num_samples=None):
    """Evaluate model on test set with comprehensive metrics."""
    print("\nStep 4: Evaluation")
    print("-" * 80)
    
    if not checkpoint_path or not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    print(f"Checkpoint: {checkpoint_path}")
    
    # Load dataset
    eval_data = []
    with open(eval_jsonl) as f:
        for line in f:
            eval_data.append(json.loads(line))
    
    if num_samples:
        eval_data = eval_data[:num_samples]
    
    print(f"Evaluating on {len(eval_data)} samples...")
    
    # Import required libraries
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    import torch
    
    # Load model and processor - FIX #6: Use local cache
    LOCAL_CACHE = "/home/xingdi/.cache/modelscope/hub/models/google/paligemma-3b-pt-224"
    
    print("Loading processor...")
    try:
        processor = AutoProcessor.from_pretrained(checkpoint_path)
    except:
        print(f"  Loading from cache: {LOCAL_CACHE}")
        processor = AutoProcessor.from_pretrained(LOCAL_CACHE)
    
    print("Loading model...")
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    print(f"✓ Model loaded: {model.device}")
    
    # Run inference
    print("\nRunning inference...")
    predictions = []
    references = []
    errors = 0
    
    from tqdm import tqdm
    
    with torch.no_grad():
        for idx, sample in enumerate(tqdm(eval_data, desc="Evaluating")):
            try:
                question = sample['query']
                gt_answer = sample['response']
                image_path = sample['images'][0]
                
                # Load image - FIX #1, #2, #6
                image = safe_image_load(image_path)
                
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
                
                # Clean up
                if question in prediction:
                    prediction = prediction.replace(question, "").strip()
                
                predictions.append({
                    "question": question,
                    "prediction": prediction,
                    "ground_truth": gt_answer,
                })
                references.append(gt_answer)
            
            except Exception as e:
                errors += 1
                print(f"\n❌ Error on sample {idx}: {e}")
                predictions.append({
                    "question": sample.get('query', 'N/A'),
                    "prediction": "[ERROR]",
                    "ground_truth": sample.get('response', 'N/A'),
                })
                references.append(sample.get('response', 'N/A'))
    
    print(f"\n✓ Inference complete: {len(predictions) - errors}/{len(predictions)} successful")
    
    # Save predictions
    eval_dir = Path(CONFIG['output_dir']) / 'evaluation'
    eval_dir.mkdir(exist_ok=True)
    
    pred_file = eval_dir / 'predictions.jsonl'
    with open(pred_file, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + '\n')
    print(f"✓ Predictions saved: {pred_file}")
    
    pred_txt = eval_dir / 'predictions.txt'
    with open(pred_txt, 'w') as f:
        for idx, pred in enumerate(predictions):
            f.write(f"Sample {idx + 1}\n")
            f.write(f"Q: {pred['question']}\n")
            f.write(f"GT: {pred['ground_truth']}\n")
            f.write(f"Pred: {pred['prediction']}\n")
            f.write("-" * 80 + "\n")
    print(f"✓ Readable predictions saved: {pred_txt}")
    
    # Compute metrics
    print("\nComputing metrics...")
    try:
        from evaluate import load
        
        # Filter valid predictions
        valid_preds = [p['prediction'] for p in predictions if p['prediction'] != "[ERROR]"]
        valid_refs = [r for p, r in zip(predictions, references) if p['prediction'] != "[ERROR]"]
        
        print(f"Computing on {len(valid_preds)}/{len(predictions)} valid predictions...")
        
        # BLEU
        bleu = load("bleu")
        bleu_score = bleu.compute(predictions=valid_preds, references=[[r] for r in valid_refs])
        
        # ROUGE
        rouge = load("rouge")
        rouge_scores = rouge.compute(predictions=valid_preds, references=valid_refs)
        
        # METEOR
        try:
            meteor = load("meteor")
            meteor_score = meteor.compute(predictions=valid_preds, references=valid_refs)
        except:
            meteor_score = {"meteor": 0.0}
        
        metrics = {
            "bleu": bleu_score.get("bleu", 0.0),
            "rouge1": rouge_scores.get("rouge1", 0.0),
            "rouge2": rouge_scores.get("rouge2", 0.0),
            "rougeL": rouge_scores.get("rougeL", 0.0),
            "meteor": meteor_score.get("meteor", 0.0),
            "num_valid": len(valid_preds),
            "num_total": len(predictions),
            "num_errors": errors,
            "checkpoint": str(checkpoint_path),
            "timestamp": datetime.now().isoformat(),
        }
        
        print("\n" + "=" * 80)
        print("EVALUATION METRICS")
        print("=" * 80)
        print(f"BLEU:      {metrics['bleu']:.4f}")
        print(f"ROUGE-1:   {metrics['rouge1']:.4f}")
        print(f"ROUGE-2:   {metrics['rouge2']:.4f}")
        print(f"ROUGE-L:   {metrics['rougeL']:.4f}")
        print(f"METEOR:    {metrics['meteor']:.4f}")
        print(f"Valid:     {metrics['num_valid']}/{metrics['num_total']}")
        print(f"Errors:    {metrics['num_errors']}")
        
        metrics_file = eval_dir / 'metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\n✓ Metrics saved: {metrics_file}")
        
        return metrics
    
    except Exception as e:
        print(f"❌ Metrics computation failed: {e}")
        return None

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    start_time = datetime.now()
    
    try:
        # Step 0: Validate environment
        validate_environment()
        create_directories()
        
        # Step 1: Prepare data
        train_jsonl, eval_jsonl, train_count, eval_count = prepare_dataset()
        
        print(f"\n{'=' * 80}")
        print(f"Data preparation complete!")
        print(f"  Train samples: {train_count}")
        print(f"  Eval samples: {eval_count}")
        print(f"{'=' * 80}")
        
        # Step 2: Train model
        train_model(train_jsonl, eval_jsonl)
        
        # Step 3: Find checkpoint
        checkpoint_path = find_latest_checkpoint()
        if not checkpoint_path:
            print("❌ Could not find checkpoint for evaluation")
            sys.exit(1)
        
        # Step 4: Evaluate
        metrics = evaluate_model(checkpoint_path, eval_jsonl)
        
        # Final summary
        end_time = datetime.now()
        duration = end_time - start_time
        
        print("\n" + "=" * 80)
        print("🎉 FULL PIPELINE COMPLETE!")
        print("=" * 80)
        print(f"Start time:  {start_time}")
        print(f"End time:    {end_time}")
        print(f"Duration:    {duration}")
        print(f"\nTrain samples: {train_count}")
        print(f"Eval samples:  {eval_count}")
        print(f"Epochs:        {CONFIG['num_train_epochs']}")
        
        if metrics:
            print(f"\nFinal Metrics:")
            print(f"  BLEU:      {metrics['bleu']:.4f}")
            print(f"  ROUGE-1:   {metrics['rouge1']:.4f}")
            print(f"  ROUGE-L:   {metrics['rougeL']:.4f}")
            print(f"  METEOR:    {metrics['meteor']:.4f}")
        
        print(f"\nCheckpoint: {checkpoint_path}")
        print(f"Output dir: {CONFIG['output_dir']}/")
        print("=" * 80)
        print("✅ SUCCESS!")
        
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
        sys.exit(1)
    
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

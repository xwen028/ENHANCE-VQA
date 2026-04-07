"""
SeViLA Training Script with Semantic Metrics
============================================

Comprehensive training script that addresses Prof Lam's concerns about
exact string matching by tracking METEOR, ROUGE, and BLEU during training.

Features:
- Forward chain training (train Answerer with frozen Localizer)
- Semantic similarity metrics (METEOR, ROUGE-L, BLEU)
- Per-attribute performance tracking
- GPU memory optimization for 24GB GPUs
- Comprehensive logging and checkpointing

Author: Mark
Date: January 2026
Server: SMU-GPU-24 (2x NVIDIA RTX A5000, 24GB each)
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import numpy as np
from tqdm import tqdm
from datetime import datetime
import json
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.dataset import DukeDataModule
from evaluation.semantic_metrics import SemanticMetrics

# Import BLIP-2 components
from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    get_linear_schedule_with_warmup
)


class SeViLATrainer:
    """
    SeViLA trainer with semantic metrics tracking
    
    Implements forward chain training where:
    1. Localizer is FROZEN (random selection of k=4 frames)
    2. Answerer Q-Former is TRAINED to generate correct answers
    3. Track METEOR, ROUGE, BLEU alongside exact match
    """
    
    def __init__(self, config_path: str):
        """
        Args:
            config_path: Path to YAML configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set device
        self.device = torch.device(self.config['hardware']['device'])
        print(f"\nUsing device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Set random seeds for reproducibility
        self._set_seed(self.config['reproducibility']['seed'])
        
        # Initialize semantic metrics
        self.metrics_calculator = SemanticMetrics()
        
        # Setup directories
        self.checkpoint_dir = Path(self.config['training']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data
        self._setup_data()
        
        # Load model
        self._setup_model()
        
        # Setup optimizer
        self._setup_optimizer()
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = 0.0
        self.best_metric_name = self.config['training']['best_metric']
        
        print(f"\n✅ Trainer initialized successfully!")
    
    def _set_seed(self, seed: int):
        """Set random seeds for reproducibility"""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        if self.config['reproducibility']['deterministic']:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    def _setup_data(self):
        """Setup train/val/test datasets and dataloaders"""
        print("\nSetting up data...")
        
        self.data_module = DukeDataModule(
            data_root=self.config['data']['data_root'],
            qa_json_path=self.config['data']['qa_json_path'],
            labels_csv_path=self.config['data']['labels_csv_path'],
            frame_strategy=self.config['data']['frame_strategy'],
            num_frames=self.config['data']['num_frames'],
            batch_size=self.config['training']['batch_size'],
            num_workers=self.config['hardware']['num_workers'],
            train_ratio=self.config['data']['train_ratio'],
            val_ratio=self.config['data']['val_ratio'],
            test_ratio=self.config['data']['test_ratio'],
            random_seed=self.config['data']['random_seed']
        )
        
        self.data_module.setup()
        self.data_module.print_statistics()
        
        self.train_loader = self.data_module.train_dataloader()
        self.val_loader = self.data_module.val_dataloader()
        self.test_loader = self.data_module.test_dataloader()
    
    def _setup_model(self):
        """Setup SeViLA model (BLIP-2 based)"""
        print("\nLoading BLIP-2 model...")
        
        # Load BLIP-2 model and processor
        model_name = self.config['model']['blip2_model']
        self.model = Blip2ForConditionalGeneration.from_pretrained(model_name)
        self.processor = Blip2Processor.from_pretrained(model_name)
        
        # Freeze components as specified in config
        if self.config['model']['freeze_vision']:
            print("  ❄️  Freezing vision encoder (ViT-g, 1B params)")
            for param in self.model.vision_model.parameters():
                param.requires_grad = False
        
        if self.config['model']['freeze_llm']:
            print("  ❄️  Freezing language model (FlanT5-xl, 2.7B params)")
            for param in self.model.language_model.parameters():
                param.requires_grad = False
        
        # Q-Former is trainable
        print("  🔥 Training Q-Former (106M params)")
        for param in self.model.qformer.parameters():
            param.requires_grad = True
        
        # Move to device
        self.model = self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\nModel Parameters:")
        print(f"  Total:     {total_params / 1e6:.1f}M")
        print(f"  Trainable: {trainable_params / 1e6:.1f}M ({trainable_params/total_params*100:.1f}%)")
    
    def _setup_optimizer(self):
        """Setup optimizer and learning rate scheduler"""
        # Only optimize trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        
        # Learning rate scheduler
        num_training_steps = len(self.train_loader) * self.config['training']['num_epochs']
        num_training_steps //= self.config['training']['gradient_accumulation_steps']
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config['training']['warmup_steps'],
            num_training_steps=num_training_steps
        )
        
        # Gradient scaler for mixed precision
        if self.config['training']['use_amp']:
            self.scaler = GradScaler()
            print("\n✅ Using Automatic Mixed Precision (AMP) for memory efficiency")
    
    def train_epoch(self, epoch: int):
        """Train for one epoch"""
        self.model.train()
        epoch_metrics = defaultdict(list)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            frames = batch['frames'].to(self.device)  # (B, T, H, W, 3)
            questions = batch['question']
            answers = batch['answer']
            
            B, T, H, W, C = frames.shape
            
            # Randomly select k=4 keyframes (Localizer is frozen in forward chain)
            k = self.config['model']['num_keyframes']
            selected_indices = torch.randint(0, T, (B, k), device=self.device)
            
            # Extract selected keyframes
            selected_frames = torch.stack([
                frames[i, selected_indices[i]] for i in range(B)
            ])  # (B, k, H, W, 3)
            
            # Reshape for BLIP-2: (B*k, H, W, 3)
            selected_frames = selected_frames.view(B * k, H, W, C)
            
            # Process inputs
            with autocast(enabled=self.config['training']['use_amp']):
                # Prepare inputs for BLIP-2
                # Note: BLIP-2 processor expects PIL images or tensors in [0, 1]
                # Our frames are already in [0, 1] as float32 tensors
                
                # Convert frames to format BLIP-2 expects: (B*k, 3, H, W) in [0, 1]
                frames_input = selected_frames.permute(0, 3, 1, 2)  # (B*k, 3, H, W)
                
                # Process with BLIP-2 processor
                # Repeat questions k times for each keyframe
                questions_repeated = [q for q in questions for _ in range(k)]
                answers_repeated = [a for a in answers for _ in range(k)]
                
                # Encode inputs
                inputs = self.processor(
                    images=[frames_input[i].cpu().numpy().transpose(1, 2, 0) 
                           for i in range(frames_input.shape[0])],
                    text=questions_repeated,
                    return_tensors="pt",
                    padding=True
                ).to(self.device)
                
                # Encode target answers
                labels = self.processor.tokenizer(
                    answers_repeated,
                    return_tensors="pt",
                    padding=True,
                    max_length=32
                ).input_ids.to(self.device)
                
                # Forward pass
                outputs = self.model(**inputs, labels=labels)
                loss = outputs.loss
            
            # Backward pass with gradient accumulation
            if self.config['training']['use_amp']:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights
            if (batch_idx + 1) % self.config['training']['gradient_accumulation_steps'] == 0:
                if self.config['training']['use_amp']:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['training']['max_grad_norm']
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['training']['max_grad_norm']
                    )
                    self.optimizer.step()
                
                self.scheduler.step()
                self.optimizer.zero_grad()
            
            # Track metrics
            epoch_metrics['loss'].append(loss.item())
            
            # Update progress bar
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
            self.global_step += 1
            
            # Periodic GPU cache clearing
            if self.global_step % self.config['hardware']['empty_cache_every_n_steps'] == 0:
                torch.cuda.empty_cache()
        
        # Average metrics
        avg_metrics = {k: np.mean(v) for k, v in epoch_metrics.items()}
        return avg_metrics
    
    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader, split_name: str = "val"):
        """
        Evaluate model with semantic metrics
        
        Args:
            dataloader: DataLoader to evaluate on
            split_name: Name of split for logging
            
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        self.model.eval()
        
        all_predictions = []
        all_ground_truths = []
        all_attributes = []
        
        print(f"\nEvaluating on {split_name} set...")
        
        for batch in tqdm(dataloader, desc=f"Eval {split_name}"):
            # Move batch to device
            frames = batch['frames'].to(self.device)
            questions = batch['question']
            answers = batch['answer']
            attributes = batch['attribute']
            
            B, T, H, W, C = frames.shape
            
            # Randomly select k=4 keyframes (same as training)
            k = self.config['model']['num_keyframes']
            selected_indices = torch.randint(0, T, (B, k), device=self.device)
            
            # Extract selected keyframes
            selected_frames = torch.stack([
                frames[i, selected_indices[i]] for i in range(B)
            ])
            
            selected_frames = selected_frames.view(B * k, H, W, C)
            frames_input = selected_frames.permute(0, 3, 1, 2)
            
            # Process inputs
            questions_repeated = [q for q in questions for _ in range(k)]
            
            inputs = self.processor(
                images=[frames_input[i].cpu().numpy().transpose(1, 2, 0) 
                       for i in range(frames_input.shape[0])],
                text=questions_repeated,
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            # Generate answers
            generated_ids = self.model.generate(**inputs, max_length=32)
            predictions = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
            
            # Take first prediction for each sample (from first keyframe)
            predictions = [predictions[i * k] for i in range(B)]
            
            # Store results
            all_predictions.extend(predictions)
            all_ground_truths.extend(answers)
            all_attributes.extend(attributes)
        
        # Compute semantic metrics
        metrics = self.metrics_calculator.compute_batch_metrics(
            all_predictions,
            all_ground_truths,
            all_attributes
        )
        
        # Print results
        print(f"\n{split_name.upper()} Results:")
        print(f"  Exact Match: {metrics['exact_match']:.1%}")
        print(f"  METEOR:      {metrics['meteor']:.1%} (semantic similarity)")
        print(f"  ROUGE-L:     {metrics['rouge_l']:.1%}")
        print(f"  BLEU:        {metrics['bleu']:.1%}")
        
        return metrics
    
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        # Save latest checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        print(f"\n💾 Saved checkpoint: {checkpoint_path}")
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"⭐ New best model saved! {self.best_metric_name}: {metrics[self.best_metric_name]:.1%}")
    
    def train(self):
        """Main training loop"""
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        
        for epoch in range(1, self.config['training']['num_epochs'] + 1):
            print(f"\n{'='*80}")
            print(f"Epoch {epoch}/{self.config['training']['num_epochs']}")
            print(f"{'='*80}")
            
            # Train
            train_metrics = self.train_epoch(epoch)
            print(f"\nTrain Loss: {train_metrics['loss']:.4f}")
            
            # Evaluate
            val_metrics = self.evaluate(self.val_loader, "val")
            
            # Check if best model
            current_metric = val_metrics[self.best_metric_name]
            is_best = current_metric > self.best_metric
            if is_best:
                self.best_metric = current_metric
            
            # Save checkpoint
            if epoch % self.config['training']['save_every_n_epochs'] == 0:
                self.save_checkpoint(epoch, val_metrics, is_best)
        
        print("\n" + "=" * 80)
        print("TRAINING COMPLETED!")
        print("=" * 80)
        
        # Final test evaluation
        print("\nRunning final test set evaluation...")
        test_metrics = self.evaluate(self.test_loader, "test")
        
        # Save test results
        results_path = self.checkpoint_dir / "test_results.json"
        with open(results_path, 'w') as f:
            json.dump(test_metrics, f, indent=2)
        
        print(f"\n✅ Test results saved: {results_path}")


def main():
    """Main training script"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train SeViLA on Duke dataset")
    parser.add_argument(
        '--config',
        type=str,
        default='/home/claude/sevila_comprehensive/configs/training_config.yaml',
        help='Path to configuration file'
    )
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print("SeViLA Training with Semantic Metrics")
    print("=" * 80)
    print(f"Config: {args.config}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create trainer
    trainer = SeViLATrainer(args.config)
    
    # Start training
    trainer.train()
    
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()

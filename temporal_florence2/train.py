#!/usr/bin/env python3
"""
Training Script for Temporal Florence-2 Video-Level VQA
Includes W&B logging, evaluation, and checkpoint management.
"""

import os
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoProcessor, get_linear_schedule_with_warmup
from tqdm import tqdm
import wandb

# Import custom modules
import sys
sys.path.append(str(Path(__file__).parent))
from dataset import create_dataloaders
from model import TemporalFlorence2


class Trainer:
    """Trainer for Temporal Florence-2 model."""
    
    def __init__(
        self,
        model: TemporalFlorence2,
        train_loader: DataLoader,
        val_loader: DataLoader,
        processor,
        config: Dict,
        device: str = "cuda"
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.processor = processor
        self.config = config
        self.device = device
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler
        num_training_steps = len(train_loader) * config['num_epochs']
        num_warmup_steps = int(0.1 * num_training_steps)  # 10% warmup
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
        
        # Tracking
        self.best_val_loss = float('inf')
        self.global_step = 0
        
        print(f"\nTrainer initialized:")
        print(f"  Training samples: {len(train_loader.dataset)}")
        print(f"  Validation samples: {len(val_loader.dataset)}")
        print(f"  Training steps per epoch: {len(train_loader)}")
        print(f"  Total training steps: {num_training_steps}")
        print(f"  Warmup steps: {num_warmup_steps}\n")
    
    def train_epoch(self, epoch: int) -> Dict:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{self.config['num_epochs']} [Train]"
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs['loss']
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['max_grad_norm']
            )
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Logging
            total_loss += loss.item()
            self.global_step += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
            
            # Log to W&B
            if self.global_step % self.config['log_interval'] == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/learning_rate': self.scheduler.get_last_lr()[0],
                    'train/epoch': epoch,
                    'train/step': self.global_step
                })
        
        avg_loss = total_loss / num_batches
        return {'loss': avg_loss}
    
    @torch.no_grad()
    def evaluate(self, epoch: int) -> Dict:
        """Evaluate on validation set."""
        self.model.eval()
        
        total_loss = 0
        all_predictions = []
        all_ground_truths = []
        all_metadata = []
        
        progress_bar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch + 1}/{self.config['num_epochs']} [Val]"
        )
        
        for batch in progress_bar:
            # Move to device
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs['loss']
            total_loss += loss.item()
            
            # NOTE: Generation during validation is temporarily disabled due to 
            # Florence-2 input formatting complexities. Training loss is still valid!
            # For now, we use argmax predictions from logits as a proxy
            
            # Get predictions from logits (greedy decoding)
            predicted_ids = outputs['logits'].argmax(dim=-1)
            
            # Replace -100 in labels with pad_token_id for decoding
            # (-100 is used to mask padding during training but can't be decoded)
            labels_for_decode = labels.clone()
            labels_for_decode[labels_for_decode == -100] = self.processor.tokenizer.pad_token_id
            
            # Decode predictions and labels
            predictions = self.processor.tokenizer.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )
            
            ground_truths = self.processor.tokenizer.batch_decode(
                labels_for_decode,
                skip_special_tokens=True
            )
            
            all_predictions.extend(predictions)
            all_ground_truths.extend(ground_truths)
            all_metadata.extend(batch['metadata'])
            
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        # Calculate metrics
        avg_loss = total_loss / len(self.val_loader)
        
        # Exact match accuracy (from greedy decoding of logits)
        exact_matches = sum(
            pred.strip().lower() == gt.strip().lower()
            for pred, gt in zip(all_predictions, all_ground_truths)
        )
        exact_match_accuracy = 100 * exact_matches / len(all_predictions)
        
        # Per-category accuracy (temporal questions)
        category_accuracies = {}
        for pred, gt, meta in zip(all_predictions, all_ground_truths, all_metadata):
            category = meta.get('temporal_category', 'unknown')
            
            if category not in category_accuracies:
                category_accuracies[category] = {'correct': 0, 'total': 0}
            
            category_accuracies[category]['total'] += 1
            if pred.strip().lower() == gt.strip().lower():
                category_accuracies[category]['correct'] += 1
        
        # Compute per-category accuracy
        for category in category_accuracies:
            total = category_accuracies[category]['total']
            correct = category_accuracies[category]['correct']
            category_accuracies[category]['accuracy'] = 100 * correct / total if total > 0 else 0
        
        metrics = {
            'loss': avg_loss,
            'exact_match_accuracy': exact_match_accuracy,
            'category_accuracies': category_accuracies
        }
        
        return metrics, all_predictions, all_ground_truths, all_metadata
    
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.config['output_dir']) / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save latest
        latest_path = checkpoint_dir / 'latest'
        self.model.save_pretrained(str(latest_path))
        
        print(f"✓ Checkpoint saved: {latest_path}")
        
        # Save best
        if is_best:
            best_path = checkpoint_dir / 'best'
            self.model.save_pretrained(str(best_path))
            print(f"✓ Best checkpoint saved: {best_path}")
        
        # Save periodic
        if (epoch + 1) % self.config['save_interval'] == 0:
            epoch_path = checkpoint_dir / f'epoch_{epoch + 1}'
            self.model.save_pretrained(str(epoch_path))
            print(f"✓ Epoch checkpoint saved: {epoch_path}")
    
    def train(self):
        """Main training loop."""
        print(f"\n{'='*70}")
        print(f"STARTING TRAINING")
        print(f"{'='*70}\n")
        
        for epoch in range(self.config['num_epochs']):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics, predictions, ground_truths, metadata = self.evaluate(epoch)
            
            # Log to W&B
            log_dict = {
                'epoch': epoch + 1,
                'train/epoch_loss': train_metrics['loss'],
                'val/loss': val_metrics['loss'],
                'val/exact_match_accuracy': val_metrics['exact_match_accuracy']
            }
            
            # Add per-category accuracies
            for category, cat_metrics in val_metrics['category_accuracies'].items():
                if category != 'unknown':
                    log_dict[f'val/{category}_accuracy'] = cat_metrics['accuracy']
            
            wandb.log(log_dict)
            
            # Print epoch summary
            print(f"\n{'='*70}")
            print(f"Epoch {epoch + 1}/{self.config['num_epochs']} Summary:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Exact Match Accuracy: {val_metrics['exact_match_accuracy']:.2f}%")
            print(f"\n  Per-Category Accuracy:")
            for category, cat_metrics in val_metrics['category_accuracies'].items():
                if category != 'unknown':
                    print(f"    {category:25s}: {cat_metrics['accuracy']:.2f}% ({cat_metrics['correct']}/{cat_metrics['total']})")
            print(f"{'='*70}\n")
            
            # Save checkpoint
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
            
            self.save_checkpoint(epoch, val_metrics, is_best)
            
            # Log examples to W&B
            if (epoch + 1) % self.config['log_examples_interval'] == 0:
                example_table = wandb.Table(
                    columns=['Video ID', 'Question', 'Prediction', 'Ground Truth', 'Correct']
                )
                
                for i in range(min(10, len(predictions))):
                    example_table.add_data(
                        metadata[i]['video_id'],
                        metadata[i]['question'],
                        predictions[i],
                        ground_truths[i],
                        predictions[i].strip().lower() == ground_truths[i].strip().lower()
                    )
                
                wandb.log({"val/examples": example_table})
        
        print(f"\n{'='*70}")
        print(f"TRAINING COMPLETE")
        print(f"  Best validation loss: {self.best_val_loss:.4f}")
        print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description='Train Temporal Florence-2')
    
    # Data arguments
    parser.add_argument('--qa_json', type=str, required=True,
                       help='Path to Q&A pairs JSON')
    parser.add_argument('--iframes_dir', type=str, required=True,
                       help='Directory containing extracted I-frames')
    
    # Model arguments
    parser.add_argument('--model_name', type=str, default='microsoft/Florence-2-base',
                       help='Hugging Face model identifier')
    parser.add_argument('--aggregation', type=str, default='mean',
                       choices=['mean', 'attention'],
                       help='Temporal aggregation method')
    parser.add_argument('--lora_rank', type=int, default=16,
                       help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=32,
                       help='LoRA alpha')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=2,
                       help='Batch size')
    parser.add_argument('--num_frames', type=int, default=16,
                       help='Number of frames to sample per video')
    parser.add_argument('--num_epochs', type=int, default=5,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                       help='Max gradient norm for clipping')
    
    # Logging and checkpointing
    parser.add_argument('--output_dir', type=str, default='./outputs',
                       help='Output directory for checkpoints')
    parser.add_argument('--wandb_project', type=str, default='temporal-florence2',
                       help='W&B project name')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                       help='W&B run name')
    parser.add_argument('--log_interval', type=int, default=10,
                       help='Steps between logging')
    parser.add_argument('--log_examples_interval', type=int, default=1,
                       help='Epochs between logging examples')
    parser.add_argument('--save_interval', type=int, default=1,
                       help='Epochs between saving checkpoints')
    
    # System
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of dataloader workers')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Create config dict
    config = vars(args)
    
    # Initialize W&B
    run_name = args.wandb_run_name or f"temporal-florence2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=config
    )
    
    print(f"\n{'='*70}")
    print(f"Temporal Florence-2 Training")
    print(f"Run: {run_name}")
    print(f"{'='*70}\n")
    
    # Load processor
    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        qa_json_path=args.qa_json,
        iframes_dir=args.iframes_dir,
        processor=processor,
        batch_size=args.batch_size,
        num_frames=args.num_frames,
        num_workers=args.num_workers,
        random_seed=args.seed
    )
    
    # Create model
    print("Creating model...")
    model = TemporalFlorence2(
        model_name=args.model_name,
        aggregation_method=args.aggregation,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        device=args.device
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        processor=processor,
        config=config,
        device=args.device
    )
    
    # Train
    trainer.train()
    
    wandb.finish()


if __name__ == "__main__":
    main()

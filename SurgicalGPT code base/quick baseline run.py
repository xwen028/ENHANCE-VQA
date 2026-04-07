#!/usr/bin/env python3
"""
Quick Baseline Training + Evaluation Script for Prof Lee
=========================================================
Runs a short training (5 epochs) on EndoVis18-VQA subset
Produces all required artifacts:
- Hyperparameters + seed
- train.log with dataset sizes, steps, loss
- predictions.jsonl (streamed, memory-efficient)
- metrics/results

Usage: python quick_baseline_run.py
"""

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from transformers import GPT2Tokenizer, GPT2Model
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
import logging
from datetime import datetime

# ============================================================================
# CONFIGURATION - ALL HYPERPARAMETERS
# ============================================================================

CONFIG = {
    # Paths
    "data_root": "/mnt/markwen/SurgicalGPT/dataset/EndoVis-18-VQA",
    "output_dir": "/mnt/markwen/quick_baseline_output",
    
    # Subset size (for quick testing)
    "max_train_samples": 500,  # Use only 500 training samples (from 8800)
    "max_val_samples": 200,    # Use only 200 validation samples (from 2983)
    
    # Training
    "num_epochs": 5,           # Quick run: 5 epochs only
    "batch_size": 16,          # Smaller batch to avoid OOM
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "seed": 42,
    
    # Model
    "vision_dim": 768,         # Swin-tiny output dimension
    "gpt2_model": "gpt2",      # 124M parameters
    "max_question_length": 25,
    "num_classes": 18,         # EndoVis18 has 18 classes
    
    # Image preprocessing
    "image_size": 224,
    
    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ============================================================================
# SETUP LOGGING
# ============================================================================

def setup_logging(output_dir):
    """Setup logging to both file and console"""
    os.makedirs(output_dir, exist_ok=True)
    
    log_file = os.path.join(output_dir, "train.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

# ============================================================================
# SET RANDOM SEED
# ============================================================================

def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================================================
# DATASET
# ============================================================================

class EndoVis18VQADataset(Dataset):
    """EndoVis18-VQA Dataset"""
    
    def __init__(self, data_root, sequences, transform=None, max_samples=None):
        self.data_root = data_root
        self.transform = transform
        self.samples = []
        
        # Collect all Q&A pairs from specified sequences
        for seq in sequences:
            seq_dir = os.path.join(data_root, f"seq_{seq}")
            qa_dir = os.path.join(seq_dir, "vqa", "Classification")
            img_dir = os.path.join(seq_dir, "left_frames")
            
            if not os.path.exists(qa_dir):
                continue
            
            # Get all QA files
            qa_files = sorted([f for f in os.listdir(qa_dir) if f.endswith('.txt')])
            
            for qa_file in qa_files:
                # Parse filename: frameXXX_QA.txt
                frame_id = qa_file.split('_')[0]  # e.g., "frame000"
                img_path = os.path.join(img_dir, f"{frame_id}.png")
                
                if not os.path.exists(img_path):
                    continue
                
                # Read Q&A pairs
                qa_path = os.path.join(qa_dir, qa_file)
                with open(qa_path, 'r') as f:
                    lines = f.readlines()
                
                for line in lines:
                    line = line.strip()
                    if '|' not in line:
                        continue
                    
                    question, answer = line.split('|', 1)
                    self.samples.append({
                        'image_path': img_path,
                        'question': question.strip(),
                        'answer': answer.strip(),
                    })
        
        # Limit samples if requested
        if max_samples and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]
        
        # Build answer vocabulary
        self.answer_to_idx = {}
        for sample in self.samples:
            answer = sample['answer']
            if answer not in self.answer_to_idx:
                self.answer_to_idx[answer] = len(self.answer_to_idx)
        
        self.idx_to_answer = {v: k for k, v in self.answer_to_idx.items()}
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        # Get label
        label = self.answer_to_idx[sample['answer']]
        
        return {
            'image': image,
            'question': sample['question'],
            'answer': sample['answer'],
            'label': label,
        }

# ============================================================================
# SIMPLE VISION ENCODER (CNN-based for speed)
# ============================================================================

class SimpleVisionEncoder(nn.Module):
    """Simple CNN vision encoder - faster than Swin for testing"""
    def __init__(self, output_dim=768):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7)),
        )
        self.projection = nn.Linear(256 * 7 * 7, output_dim)
    
    def forward(self, x):
        # x: [batch, 3, 224, 224]
        features = self.conv_layers(x)  # [batch, 256, 7, 7]
        features = features.view(features.size(0), -1)  # [batch, 256*7*7]
        features = self.projection(features)  # [batch, 768]
        return features.unsqueeze(1)  # [batch, 1, 768] - single vision token

# ============================================================================
# MODEL
# ============================================================================

class SimpleVQAModel(nn.Module):
    """Simplified VQA model: Vision Encoder + GPT2 + Classifier"""
    
    def __init__(self, num_classes, vision_dim=768, gpt2_model="gpt2"):
        super().__init__()
        
        # Vision encoder
        self.vision_encoder = SimpleVisionEncoder(output_dim=vision_dim)
        
        # GPT2 for text processing
        self.gpt2 = GPT2Model.from_pretrained(gpt2_model)
        
        # Token type embeddings (0 for text, 1 for vision)
        self.token_type_embeddings = nn.Embedding(2, vision_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(vision_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, images, input_ids, attention_mask):
        # Get vision features
        vision_features = self.vision_encoder(images)  # [batch, 1, 768]
        
        # Get text embeddings
        text_embeds = self.gpt2.wte(input_ids)  # [batch, seq_len, 768]
        
        # Add token type embeddings
        text_type = torch.zeros_like(input_ids)
        vision_type = torch.ones(vision_features.size(0), 1, device=images.device)
        
        text_embeds = text_embeds + self.token_type_embeddings(text_type)
        vision_features = vision_features + self.token_type_embeddings(vision_type.long())
        
        # Concatenate: question-first ordering
        combined_embeds = torch.cat([text_embeds, vision_features], dim=1)
        
        # Extend attention mask for vision token
        vision_mask = torch.ones(vision_features.size(0), 1, device=images.device)
        extended_attention_mask = torch.cat([attention_mask, vision_mask], dim=1)
        
        # Pass through GPT2
        outputs = self.gpt2(
            inputs_embeds=combined_embeds,
            attention_mask=extended_attention_mask,
        )
        
        # Get pooled representation (mean pooling)
        pooled = outputs.last_hidden_state.mean(dim=1)  # [batch, 768]
        
        # Classify
        logits = self.classifier(pooled)  # [batch, num_classes]
        
        return logits

# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device, logger):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch_idx, batch in enumerate(progress_bar):
        images = batch['image'].to(device)
        questions = batch['question']
        labels = batch['label'].to(device)
        
        # Tokenize questions
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
        
        encoded = tokenizer(
            questions,
            padding=True,
            truncation=True,
            max_length=CONFIG['max_question_length'],
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(images, input_ids, attention_mask)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': loss.item()})
    
    # Calculate metrics
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    logger.info(f"Train Loss: {avg_loss:.4f}, Train Accuracy: {accuracy:.4f}")
    
    return avg_loss, accuracy

# ============================================================================
# EVALUATION (Memory-efficient with streaming predictions)
# ============================================================================

def evaluate(model, dataloader, criterion, device, output_dir, logger, epoch):
    """Evaluate model and save predictions to JSONL (streaming)"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_answers = []
    
    # Open predictions file for streaming writes
    predictions_file = os.path.join(output_dir, f"predictions_epoch{epoch}.jsonl")
    
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    with torch.no_grad(), open(predictions_file, 'w') as f:
        progress_bar = tqdm(dataloader, desc="Evaluating")
        
        for batch_idx, batch in enumerate(progress_bar):
            images = batch['image'].to(device)
            questions = batch['question']
            labels = batch['label'].to(device)
            answers = batch['answer']
            
            # Tokenize
            encoded = tokenizer(
                questions,
                padding=True,
                truncation=True,
                max_length=CONFIG['max_question_length'],
                return_tensors='pt'
            )
            
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            
            # Forward pass
            logits = model(images, input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            # Track metrics
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_answers.extend(answers)
            
            # Stream predictions to file (memory-efficient!)
            for i in range(len(questions)):
                pred_obj = {
                    'question': questions[i],
                    'true_answer': answers[i],
                    'predicted_idx': int(preds[i].cpu().numpy()),
                    'true_idx': int(labels[i].cpu().numpy()),
                    'correct': int(preds[i].cpu().numpy()) == int(labels[i].cpu().numpy()),
                }
                f.write(json.dumps(pred_obj) + '\n')
    
    # Calculate metrics
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    
    logger.info(f"Val Loss: {avg_loss:.4f}, Val Accuracy: {accuracy:.4f}")
    logger.info(f"Val Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    
    return avg_loss, accuracy, precision, recall, f1

# ============================================================================
# MAIN
# ============================================================================

def main():
    # Setup
    logger = setup_logging(CONFIG['output_dir'])
    set_seed(CONFIG['seed'])
    
    logger.info("=" * 80)
    logger.info("QUICK BASELINE RUN - FOR PROF LEE")
    logger.info("=" * 80)
    logger.info(f"Start time: {datetime.now()}")
    logger.info("")
    
    # Log all hyperparameters
    logger.info("HYPERPARAMETERS:")
    for key, value in CONFIG.items():
        logger.info(f"  {key}: {value}")
    logger.info("")
    
    # Check device
    logger.info(f"Device: {CONFIG['device']}")
    if CONFIG['device'] == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    logger.info("")
    
    # Prepare data transforms
    transform = transforms.Compose([
        transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Training sequences: 2,3,4,6,7,9,10,11,12,14,15
    train_sequences = [2, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15]
    # Validation sequences: 1,5,16
    val_sequences = [1, 5, 16]
    
    logger.info("Loading datasets...")
    train_dataset = EndoVis18VQADataset(
        CONFIG['data_root'],
        train_sequences,
        transform=transform,
        max_samples=CONFIG['max_train_samples']
    )
    
    val_dataset = EndoVis18VQADataset(
        CONFIG['data_root'],
        val_sequences,
        transform=transform,
        max_samples=CONFIG['max_val_samples']
    )
    
    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Val dataset size: {len(val_dataset)}")
    logger.info(f"Number of classes: {len(train_dataset.answer_to_idx)}")
    logger.info("")
    
    # Save answer vocabulary
    vocab_file = os.path.join(CONFIG['output_dir'], 'answer_vocab.json')
    with open(vocab_file, 'w') as f:
        json.dump(train_dataset.answer_to_idx, f, indent=2)
    logger.info(f"Saved answer vocabulary to {vocab_file}")
    logger.info("")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info("")
    
    # Initialize model
    logger.info("Initializing model...")
    model = SimpleVQAModel(
        num_classes=len(train_dataset.answer_to_idx),
        vision_dim=CONFIG['vision_dim'],
        gpt2_model=CONFIG['gpt2_model']
    ).to(CONFIG['device'])
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info("")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    # Training loop
    logger.info("=" * 80)
    logger.info("TRAINING START")
    logger.info("=" * 80)
    logger.info("")
    
    best_val_acc = 0.0
    results = []
    
    for epoch in range(CONFIG['num_epochs']):
        logger.info(f"Epoch {epoch + 1}/{CONFIG['num_epochs']}")
        logger.info("-" * 80)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, CONFIG['device'], logger
        )
        
        # Evaluate
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(
            model, val_loader, criterion, CONFIG['device'], 
            CONFIG['output_dir'], logger, epoch + 1
        )
        
        # Save results
        epoch_result = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_precision': val_prec,
            'val_recall': val_rec,
            'val_f1': val_f1,
        }
        results.append(epoch_result)
        
        # Save checkpoint if best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = os.path.join(CONFIG['output_dir'], 'best_model.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, checkpoint_path)
            logger.info(f"Saved best model (val_acc: {val_acc:.4f})")
        
        logger.info("")
    
    # Save final results
    logger.info("=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Best validation accuracy: {best_val_acc:.4f}")
    logger.info("")
    
    results_file = os.path.join(CONFIG['output_dir'], 'results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'config': CONFIG,
            'best_val_acc': best_val_acc,
            'epoch_results': results,
        }, f, indent=2)
    
    logger.info(f"Saved results to {results_file}")
    logger.info(f"End time: {datetime.now()}")
    logger.info("")
    logger.info("All artifacts saved:")
    logger.info(f"  - train.log: {os.path.join(CONFIG['output_dir'], 'train.log')}")
    logger.info(f"  - predictions_epoch*.jsonl: {CONFIG['output_dir']}")
    logger.info(f"  - results.json: {results_file}")
    logger.info(f"  - best_model.pth: {os.path.join(CONFIG['output_dir'], 'best_model.pth')}")
    logger.info(f"  - answer_vocab.json: {vocab_file}")

if __name__ == '__main__':
    main()

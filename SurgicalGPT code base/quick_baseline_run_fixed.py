#!/usr/bin/env python3
"""
Quick Baseline Training + Evaluation Script - FIXED VERSION
===========================================================
Runs a short training (5 epochs) on EndoVis18-VQA subset
WITH EXTENSIVE DEBUGGING AND PATH CHECKING

Usage: python quick_baseline_run_FIXED.py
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
# CONFIGURATION
# ============================================================================

CONFIG = {
    # Paths - UPDATE THIS if your path is different
    "data_root": "/mnt/markwen/EndoVis-18-VQA",
    "output_dir": "/mnt/markwen/quick_baseline_output",
    
    # Subset size
    "max_train_samples": 500,
    "max_val_samples": 200,
    
    # Training
    "num_epochs": 5,
    "batch_size": 16,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "seed": 42,
    
    # Model
    "vision_dim": 768,
    "gpt2_model": "gpt2",
    "max_question_length": 25,
    "num_classes": 18,
    
    # Image
    "image_size": 224,
    
    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ============================================================================
# SETUP
# ============================================================================

def setup_logging(output_dir):
    """Setup logging"""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "train.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def set_seed(seed):
    """Set random seed"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ============================================================================
# DATASET WITH EXTENSIVE DEBUGGING
# ============================================================================

class EndoVis18VQADataset(Dataset):
    """EndoVis18-VQA Dataset with debugging"""
    
    def __init__(self, data_root, sequences, transform=None, max_samples=None, logger=None):
        self.data_root = data_root
        self.transform = transform
        self.samples = []
        self.logger = logger or logging.getLogger(__name__)
        
        self.logger.info(f"Loading dataset from: {data_root}")
        self.logger.info(f"Sequences to load: {sequences}")
        
        # Check if root exists
        if not os.path.exists(data_root):
            self.logger.error(f"❌ Data root does not exist: {data_root}")
            self.logger.error("Please check your path!")
            return
        
        self.logger.info(f"✅ Data root exists: {data_root}")
        self.logger.info(f"Contents: {os.listdir(data_root)[:20]}")  # Show first 20 items
        
        # Collect samples
        for seq in sequences:
            seq_dir = os.path.join(data_root, f"seq_{seq}")
            
            if not os.path.exists(seq_dir):
                self.logger.warning(f"⚠️  Sequence directory not found: {seq_dir}")
                continue
            
            self.logger.info(f"Processing seq_{seq}...")
            
            # Try to find QA files - check multiple possible locations
            possible_qa_paths = [
                os.path.join(seq_dir, "vqa", "Classification"),
                os.path.join(seq_dir, "vqa", "classification"),
                os.path.join(seq_dir, "VQA", "Classification"),
                os.path.join(seq_dir, "Classification"),
            ]
            
            qa_dir = None
            for path in possible_qa_paths:
                if os.path.exists(path):
                    qa_dir = path
                    break
            
            if qa_dir is None:
                self.logger.warning(f"⚠️  No QA directory found for seq_{seq}")
                self.logger.warning(f"   Tried: {possible_qa_paths}")
                continue
            
            self.logger.info(f"  ✅ Found QA dir: {qa_dir}")
            
            # Try to find images directory
            possible_img_paths = [
                os.path.join(seq_dir, "left_frames"),
                os.path.join(seq_dir, "left"),
                os.path.join(seq_dir, "frames"),
                os.path.join(seq_dir, "images"),
            ]
            
            img_dir = None
            for path in possible_img_paths:
                if os.path.exists(path):
                    img_dir = path
                    break
            
            if img_dir is None:
                self.logger.warning(f"⚠️  No image directory found for seq_{seq}")
                continue
            
            self.logger.info(f"  ✅ Found image dir: {img_dir}")
            
            # Get QA files
            qa_files = sorted([f for f in os.listdir(qa_dir) if f.endswith('.txt')])
            self.logger.info(f"  Found {len(qa_files)} QA files")
            
            if len(qa_files) > 0:
                self.logger.info(f"  Sample files: {qa_files[:3]}")
            
            # Process each QA file
            samples_before = len(self.samples)
            
            for qa_file in qa_files:
                # Parse filename - try multiple patterns
                # Pattern 1: frameXXX_QA.txt -> frame000, frame001, etc.
                # Pattern 2: frameXXXXXX_QA.txt -> frame000000, frame000001, etc.
                
                if qa_file.startswith('frame') and '_QA.txt' in qa_file:
                    frame_id = qa_file.replace('_QA.txt', '')  # e.g., "frame000"
                else:
                    continue
                
                # Try multiple image extensions and naming patterns
                img_found = False
                img_path = None
                
                for ext in ['.png', '.jpg', '.jpeg']:
                    test_path = os.path.join(img_dir, f"{frame_id}{ext}")
                    if os.path.exists(test_path):
                        img_path = test_path
                        img_found = True
                        break
                
                if not img_found:
                    continue
                
                # Read Q&A pairs
                qa_path = os.path.join(qa_dir, qa_file)
                try:
                    with open(qa_path, 'r', encoding='utf-8') as f:
                        lines = f.readlines()
                except:
                    self.logger.warning(f"  ⚠️  Could not read {qa_file}")
                    continue
                
                for line in lines:
                    line = line.strip()
                    if not line or '|' not in line:
                        continue
                    
                    parts = line.split('|')
                    if len(parts) != 2:
                        continue
                    
                    question, answer = parts[0].strip(), parts[1].strip()
                    
                    if question and answer:
                        self.samples.append({
                            'image_path': img_path,
                            'question': question,
                            'answer': answer,
                        })
            
            samples_added = len(self.samples) - samples_before
            self.logger.info(f"  Added {samples_added} Q&A pairs from seq_{seq}")
        
        # Limit samples
        if max_samples and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]
            self.logger.info(f"Limited to {max_samples} samples")
        
        # Build vocabulary
        self.answer_to_idx = {}
        for sample in self.samples:
            answer = sample['answer']
            if answer not in self.answer_to_idx:
                self.answer_to_idx[answer] = len(self.answer_to_idx)
        
        self.idx_to_answer = {v: k for k, v in self.answer_to_idx.items()}
        
        self.logger.info(f"Total samples loaded: {len(self.samples)}")
        self.logger.info(f"Total unique answers: {len(self.answer_to_idx)}")
        
        if len(self.samples) == 0:
            self.logger.error("❌ NO SAMPLES LOADED!")
            self.logger.error("Please check:")
            self.logger.error(f"1. Data root path: {data_root}")
            self.logger.error(f"2. Sequence folders exist: seq_1, seq_2, etc.")
            self.logger.error(f"3. Each sequence has vqa/Classification/*.txt files")
            self.logger.error(f"4. Each sequence has left_frames/*.png files")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        label = self.answer_to_idx[sample['answer']]
        
        return {
            'image': image,
            'question': sample['question'],
            'answer': sample['answer'],
            'label': label,
        }

# ============================================================================
# MODEL (same as before)
# ============================================================================

class SimpleVisionEncoder(nn.Module):
    """Simple CNN vision encoder"""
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
        features = self.conv_layers(x)
        features = features.view(features.size(0), -1)
        features = self.projection(features)
        return features.unsqueeze(1)

class SimpleVQAModel(nn.Module):
    """Simple VQA model"""
    def __init__(self, num_classes, vision_dim=768, gpt2_model="gpt2"):
        super().__init__()
        self.vision_encoder = SimpleVisionEncoder(output_dim=vision_dim)
        self.gpt2 = GPT2Model.from_pretrained(gpt2_model)
        self.token_type_embeddings = nn.Embedding(2, vision_dim)
        self.classifier = nn.Sequential(
            nn.Linear(vision_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, images, input_ids, attention_mask):
        vision_features = self.vision_encoder(images)
        text_embeds = self.gpt2.wte(input_ids)
        
        text_type = torch.zeros_like(input_ids)
        vision_type = torch.ones(vision_features.size(0), 1, device=images.device)
        
        text_embeds = text_embeds + self.token_type_embeddings(text_type)
        vision_features = vision_features + self.token_type_embeddings(vision_type.long())
        
        combined_embeds = torch.cat([text_embeds, vision_features], dim=1)
        vision_mask = torch.ones(vision_features.size(0), 1, device=images.device)
        extended_attention_mask = torch.cat([attention_mask, vision_mask], dim=1)
        
        outputs = self.gpt2(
            inputs_embeds=combined_embeds,
            attention_mask=extended_attention_mask,
        )
        
        pooled = outputs.last_hidden_state.mean(dim=1)
        logits = self.classifier(pooled)
        
        return logits

# ============================================================================
# TRAINING & EVALUATION (same as before, omitted for brevity)
# ============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device, logger):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        images = batch['image'].to(device)
        questions = batch['question']
        labels = batch['label'].to(device)
        
        encoded = tokenizer(
            questions,
            padding=True,
            truncation=True,
            max_length=CONFIG['max_question_length'],
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        optimizer.zero_grad()
        logits = model(images, input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    logger.info(f"Train Loss: {avg_loss:.4f}, Train Accuracy: {accuracy:.4f}")
    return avg_loss, accuracy

def evaluate(model, dataloader, criterion, device, output_dir, logger, epoch):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    predictions_file = os.path.join(output_dir, f"predictions_epoch{epoch}.jsonl")
    
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    with torch.no_grad(), open(predictions_file, 'w') as f:
        progress_bar = tqdm(dataloader, desc="Evaluating")
        
        for batch in progress_bar:
            images = batch['image'].to(device)
            questions = batch['question']
            labels = batch['label'].to(device)
            answers = batch['answer']
            
            encoded = tokenizer(
                questions,
                padding=True,
                truncation=True,
                max_length=CONFIG['max_question_length'],
                return_tensors='pt'
            )
            
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            
            logits = model(images, input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            for i in range(len(questions)):
                pred_obj = {
                    'question': questions[i],
                    'true_answer': answers[i],
                    'predicted_idx': int(preds[i].cpu().numpy()),
                    'true_idx': int(labels[i].cpu().numpy()),
                    'correct': int(preds[i].cpu().numpy()) == int(labels[i].cpu().numpy()),
                }
                f.write(json.dumps(pred_obj) + '\n')
    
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
    logger = setup_logging(CONFIG['output_dir'])
    set_seed(CONFIG['seed'])
    
    logger.info("=" * 80)
    logger.info("QUICK BASELINE RUN")
    logger.info("=" * 80)
    logger.info(f"Start time: {datetime.now()}")
    logger.info("")
    
    # Log hyperparameters
    logger.info("HYPERPARAMETERS:")
    for key, value in CONFIG.items():
        logger.info(f"  {key}: {value}")
    logger.info("")
    
    logger.info(f"Device: {CONFIG['device']}")
    if CONFIG['device'] == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    logger.info("")
    
    # Transforms
    transform = transforms.Compose([
        transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Sequences
    train_sequences = [2, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15]
    val_sequences = [1, 5, 16]
    
    # Load datasets with debugging
    logger.info("Loading datasets...")
    logger.info("=" * 80)
    
    train_dataset = EndoVis18VQADataset(
        CONFIG['data_root'],
        train_sequences,
        transform=transform,
        max_samples=CONFIG['max_train_samples'],
        logger=logger
    )
    
    logger.info("")
    logger.info("=" * 80)
    
    val_dataset = EndoVis18VQADataset(
        CONFIG['data_root'],
        val_sequences,
        transform=transform,
        max_samples=CONFIG['max_val_samples'],
        logger=logger
    )
    
    logger.info("")
    logger.info("=" * 80)
    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Val dataset size: {len(val_dataset)}")
    logger.info(f"Number of classes: {len(train_dataset.answer_to_idx)}")
    logger.info("")
    
    # Check if datasets are empty
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        logger.error("=" * 80)
        logger.error("FATAL ERROR: Dataset is empty!")
        logger.error("=" * 80)
        logger.error("")
        logger.error("Troubleshooting steps:")
        logger.error("1. Check if data_root path is correct:")
        logger.error(f"   Current: {CONFIG['data_root']}")
        logger.error("")
        logger.error("2. Verify directory structure:")
        logger.error("   EndoVis-18-VQA/")
        logger.error("   ├── seq_1/")
        logger.error("   │   ├── vqa/Classification/*.txt")
        logger.error("   │   └── left_frames/*.png")
        logger.error("   ├── seq_2/")
        logger.error("   └── ...")
        logger.error("")
        logger.error("3. Update CONFIG['data_root'] at line 37 in the script")
        logger.error("")
        return
    
    # Save vocabulary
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
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info("")
    
    # Training setup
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
        
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, CONFIG['device'], logger
        )
        
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(
            model, val_loader, criterion, CONFIG['device'],
            CONFIG['output_dir'], logger, epoch + 1
        )
        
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
    
    # Save results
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

if __name__ == '__main__':
    main()

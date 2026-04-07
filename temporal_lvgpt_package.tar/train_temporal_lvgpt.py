#!/usr/bin/env python3
"""
Temporal LV-GPT for Video-Level VQA on Duke Laryngoscopy Data

This script extends the original LV-GPT model by:
1. Replacing SimpleCNN with a pretrained vision encoder (timm ResNet-50)
2. Implementing temporal aggregation across video frames
3. Maintaining the GPT-2 based Q&A processing architecture
4. Using the 73-class classification structure

Author: Mark
Date: January 2026
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Model, GPT2Tokenizer
import timm
from PIL import Image
import numpy as np
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================

class Config:
    # Auto-detect base data path
    possible_base_paths = [
        "/home/xingdi/temporal_florence2",
        "/home/XINGDI/temporal_florence2",
        os.path.expanduser("~/temporal_florence2"),
        "/home/xingdi/LV-GPT_training",
        "/home/XINGDI/LV-GPT_training"
    ]
    
    data_root = None
    for path in possible_base_paths:
        if os.path.exists(path):
            data_root = path
            break
    
    if data_root is None:
        raise FileNotFoundError(
            "Could not find data directory! Tried:\n" + 
            "\n".join(f"  - {p}" for p in possible_base_paths) +
            "\n\nPlease create a symlink or update Config.data_root manually."
        )
    
    # Paths
    iframes_dir = os.path.join(data_root, "data/iframes")
    metadata_file = os.path.join(data_root, "data/metadata/duke_labels_full.csv")
    
    # Auto-detect QA pairs file
    possible_qa_files = [
        os.path.join(data_root, "data/qa_pairs/temporal_qa.json"),
        os.path.join(data_root, "data/qa_pairs/duke_qa_pairs.json"),
        os.path.join(data_root, "temporal_qa.json")
    ]
    
    qa_pairs_file = None
    for path in possible_qa_files:
        if os.path.exists(path):
            qa_pairs_file = path
            break
    
    if qa_pairs_file is None:
        raise FileNotFoundError(
            "Could not find QA pairs file! Tried:\n" +
            "\n".join(f"  - {p}" for p in possible_qa_files)
        )
    
    # Output paths
    output_dir = os.path.expanduser("~/temporal_lvgpt")
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    results_dir = os.path.join(output_dir, "results")
    
    # Model parameters
    vision_model = "resnet50"  # timm model name
    vision_embed_dim = 2048  # ResNet-50 output dimension
    gpt2_model = "gpt2"  # GPT-2 base model
    gpt2_embed_dim = 768
    num_classes = 73  # From original LV-GPT paper
    max_frames = 16  # Maximum number of I-frames to use per video
    
    # Training parameters
    batch_size = 8
    num_epochs = 5
    learning_rate = 1e-4
    weight_decay = 0.01
    warmup_epochs = 3
    gradient_clip = 1.0
    
    # Data parameters
    img_size = 224
    max_question_length = 50
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Random seed
    seed = 42

# ============================================================================
# Dataset
# ============================================================================

class DukeTemporalVQADataset(Dataset):
    """Dataset for Duke laryngoscopy video-level VQA"""
    
    def __init__(self, qa_pairs, iframes_dir, tokenizer, config, split='train'):
        self.qa_pairs = [item for item in qa_pairs if item['split'] == split]
        self.iframes_dir = iframes_dir
        self.tokenizer = tokenizer
        self.config = config
        self.split = split
        self.missing_videos = []  # Track videos with no frames
        
        # Create answer to index mapping
        all_answers = set([item['answer'] for item in qa_pairs])
        self.answer_to_idx = {ans: idx for idx, ans in enumerate(sorted(all_answers))}
        self.idx_to_answer = {idx: ans for ans, idx in self.answer_to_idx.items()}
        
        print(f"Loaded {len(self.qa_pairs)} {split} samples")
        print(f"Number of classes: {len(self.answer_to_idx)}")
    
    def __len__(self):
        return len(self.qa_pairs)
    
    def load_video_frames(self, video_id):
        """Load I-frames for a video"""
        video_dir = os.path.join(self.iframes_dir, video_id)
        
        if not os.path.exists(video_dir):
            # Track missing video
            if video_id not in self.missing_videos:
                self.missing_videos.append(video_id)
            return torch.zeros(1, 3, self.config.img_size, self.config.img_size)
        
        # Get all frame files (support multiple extensions)
        frame_files = sorted([f for f in os.listdir(video_dir) 
                            if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        if not frame_files:
            # Track video with no frames
            if video_id not in self.missing_videos:
                self.missing_videos.append(video_id)
            return torch.zeros(1, 3, self.config.img_size, self.config.img_size)
        
        # Sample frames uniformly if there are too many
        if len(frame_files) > self.config.max_frames:
            indices = np.linspace(0, len(frame_files)-1, self.config.max_frames, dtype=int)
            frame_files = [frame_files[i] for i in indices]
        
        # Load frames
        frames = []
        for frame_file in frame_files:
            frame_path = os.path.join(video_dir, frame_file)
            try:
                img = Image.open(frame_path).convert('RGB')
                img = img.resize((self.config.img_size, self.config.img_size))
                img_array = np.array(img).astype(np.float32) / 255.0
                img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                frames.append(img_tensor)
            except Exception as e:
                print(f"Error loading frame {frame_path}: {e}")
                continue
        
        if not frames:
            return torch.zeros(1, 3, self.config.img_size, self.config.img_size)
        
        # Stack frames: (num_frames, 3, H, W)
        frames_tensor = torch.stack(frames)
        return frames_tensor
    
    def __getitem__(self, idx):
        item = self.qa_pairs[idx]
        
        video_id = item['video_id']
        question = item['question']
        answer = item['answer']
        
        # Load video frames
        frames = self.load_video_frames(video_id)
        
        # Check if frames were actually loaded (not dummy zeros)
        if frames.shape[0] == 1 and torch.all(frames == 0):
            # Video has no frames - this is a data quality issue
            # Return None to signal this should be skipped
            return None
        
        # Tokenize question
        question_encoded = self.tokenizer(
            question,
            max_length=self.config.max_question_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        question_input_ids = question_encoded['input_ids'].squeeze(0)
        question_attention_mask = question_encoded['attention_mask'].squeeze(0)
        
        # Get answer label
        answer_label = self.answer_to_idx[answer]
        
        return {
            'frames': frames,  # (num_frames, 3, H, W)
            'question_input_ids': question_input_ids,  # (max_len,)
            'question_attention_mask': question_attention_mask,  # (max_len,)
            'label': torch.tensor(answer_label, dtype=torch.long),
            'video_id': video_id,
            'question': question,
            'answer': answer
        }

def collate_fn(batch):
    """Custom collate function to handle variable-length frame sequences"""
    # Filter out None samples (videos with no frames)
    batch = [item for item in batch if item is not None]
    
    if len(batch) == 0:
        # All samples in this batch were invalid
        return None
    
    # Find max number of frames in this batch
    max_frames = max([item['frames'].shape[0] for item in batch])
    
    # Pad frames to max_frames
    padded_frames = []
    frame_masks = []
    
    for item in batch:
        frames = item['frames']  # (num_frames, 3, H, W)
        num_frames = frames.shape[0]
        
        if num_frames < max_frames:
            # Pad with zeros
            padding = torch.zeros(max_frames - num_frames, *frames.shape[1:])
            padded = torch.cat([frames, padding], dim=0)
        else:
            padded = frames
        
        padded_frames.append(padded)
        
        # Create frame mask (1 for real frames, 0 for padding)
        mask = torch.zeros(max_frames)
        mask[:num_frames] = 1
        frame_masks.append(mask)
    
    return {
        'frames': torch.stack(padded_frames),  # (batch, max_frames, 3, H, W)
        'frame_masks': torch.stack(frame_masks),  # (batch, max_frames)
        'question_input_ids': torch.stack([item['question_input_ids'] for item in batch]),
        'question_attention_mask': torch.stack([item['question_attention_mask'] for item in batch]),
        'labels': torch.stack([item['label'] for item in batch]),
        'video_ids': [item['video_id'] for item in batch],
        'questions': [item['question'] for item in batch],
        'answers': [item['answer'] for item in batch]
    }

# ============================================================================
# Model Architecture
# ============================================================================

class TemporalLVGPT(nn.Module):
    """
    Temporal LV-GPT model for video-level VQA
    
    Architecture:
    1. Vision Encoder: Pretrained ResNet-50 (frozen) extracts features from each frame
    2. Temporal Aggregation: Mean pooling across frames with masking
    3. Visual Projection: Linear layer projects vision features to GPT-2 dimension
    4. Question Encoding: GPT-2 processes concatenated [visual_features; question_tokens]
    5. Classification Head: Linear layer outputs logits for 73 classes
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 1. Vision Encoder (frozen pretrained model)
        self.vision_encoder = timm.create_model(
            config.vision_model,
            pretrained=True,
            num_classes=0,  # Remove classification head
            global_pool='avg'  # Global average pooling
        )
        # Freeze vision encoder
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        self.vision_encoder.eval()
        
        # 2. Visual projection layer (trainable)
        self.visual_projection = nn.Linear(config.vision_embed_dim, config.gpt2_embed_dim)
        
        # 3. GPT-2 for question + visual feature processing
        self.gpt2 = GPT2Model.from_pretrained(config.gpt2_model)
        
        # Freeze GPT-2 initially, only train projection and classification head
        for param in self.gpt2.parameters():
            param.requires_grad = False
        
        # 4. Classification head
        self.classifier = nn.Linear(config.gpt2_embed_dim, config.num_classes)
        
        print(f"Model initialized:")
        print(f"  Vision encoder: {config.vision_model} (frozen)")
        print(f"  Visual projection: {config.vision_embed_dim} -> {config.gpt2_embed_dim}")
        print(f"  GPT-2: {config.gpt2_model} (frozen)")
        print(f"  Classifier: {config.gpt2_embed_dim} -> {config.num_classes}")
        print(f"  Trainable parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")
        print(f"  Total parameters: {sum(p.numel() for p in self.parameters()):,}")
    
    def encode_frames(self, frames, frame_masks):
        """
        Encode video frames and aggregate temporally
        
        Args:
            frames: (batch, num_frames, 3, H, W)
            frame_masks: (batch, num_frames) - 1 for real frames, 0 for padding
        
        Returns:
            video_features: (batch, gpt2_embed_dim)
        """
        batch_size, num_frames, C, H, W = frames.shape
        
        # Reshape for batch processing: (batch * num_frames, 3, H, W)
        frames_flat = frames.view(-1, C, H, W)
        
        # Extract features with frozen vision encoder
        with torch.no_grad():
            frame_features = self.vision_encoder(frames_flat)  # (batch * num_frames, vision_embed_dim)
        
        # Reshape back: (batch, num_frames, vision_embed_dim)
        frame_features = frame_features.view(batch_size, num_frames, -1)
        
        # Apply frame masks for mean pooling
        # Expand masks to match feature dimension
        frame_masks_expanded = frame_masks.unsqueeze(-1)  # (batch, num_frames, 1)
        
        # Masked mean pooling
        masked_features = frame_features * frame_masks_expanded
        sum_features = masked_features.sum(dim=1)  # (batch, vision_embed_dim)
        num_valid_frames = frame_masks.sum(dim=1, keepdim=True)  # (batch, 1)
        video_features = sum_features / (num_valid_frames + 1e-8)  # (batch, vision_embed_dim)
        
        # Project to GPT-2 dimension
        video_features = self.visual_projection(video_features)  # (batch, gpt2_embed_dim)
        
        return video_features
    
    def forward(self, frames, frame_masks, question_input_ids, question_attention_mask):
        """
        Forward pass
        
        Args:
            frames: (batch, num_frames, 3, H, W)
            frame_masks: (batch, num_frames)
            question_input_ids: (batch, max_len)
            question_attention_mask: (batch, max_len)
        
        Returns:
            logits: (batch, num_classes)
        """
        batch_size = frames.shape[0]
        
        # 1. Encode video frames
        video_features = self.encode_frames(frames, frame_masks)  # (batch, gpt2_embed_dim)
        
        # 2. Get question embeddings from GPT-2
        question_outputs = self.gpt2(
            input_ids=question_input_ids,
            attention_mask=question_attention_mask,
            output_hidden_states=True
        )
        # Use last hidden state of the last token (similar to LV-GPT)
        question_features = question_outputs.last_hidden_state[:, -1, :]  # (batch, gpt2_embed_dim)
        
        # 3. Combine visual and question features
        # Simple addition (can also try concatenation + linear layer)
        combined_features = video_features + question_features  # (batch, gpt2_embed_dim)
        
        # 4. Classification
        logits = self.classifier(combined_features)  # (batch, num_classes)
        
        return logits

# ============================================================================
# Training and Evaluation
# ============================================================================

def train_epoch(model, dataloader, optimizer, scheduler, config):
    """Train for one epoch"""
    model.train()
    # Keep vision encoder in eval mode (frozen)
    model.vision_encoder.eval()
    
    total_loss = 0
    all_preds = []
    all_labels = []
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        # Skip if batch is None (all samples were invalid)
        if batch is None:
            continue
        
        # Move to device
        frames = batch['frames'].to(config.device)
        frame_masks = batch['frame_masks'].to(config.device)
        question_input_ids = batch['question_input_ids'].to(config.device)
        question_attention_mask = batch['question_attention_mask'].to(config.device)
        labels = batch['labels'].to(config.device)
        
        # Forward pass
        logits = model(frames, frame_masks, question_input_ids, question_attention_mask)
        
        # Compute loss
        loss = F.cross_entropy(logits, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        
        optimizer.step()
        scheduler.step()
        
        # Track metrics
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    # Compute epoch metrics
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return avg_loss, accuracy

@torch.no_grad()
def evaluate(model, dataloader, config, dataset):
    """Evaluate the model"""
    model.eval()
    
    total_loss = 0
    all_preds = []
    all_labels = []
    all_video_ids = []
    all_questions = []
    all_pred_answers = []
    all_true_answers = []
    
    progress_bar = tqdm(dataloader, desc="Evaluating")
    
    for batch in progress_bar:
        # Skip if batch is None (all samples were invalid)
        if batch is None:
            continue
        
        # Move to device
        frames = batch['frames'].to(config.device)
        frame_masks = batch['frame_masks'].to(config.device)
        question_input_ids = batch['question_input_ids'].to(config.device)
        question_attention_mask = batch['question_attention_mask'].to(config.device)
        labels = batch['labels'].to(config.device)
        
        # Forward pass
        logits = model(frames, frame_masks, question_input_ids, question_attention_mask)
        
        # Compute loss
        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item()
        
        # Get predictions
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Store additional info
        all_video_ids.extend(batch['video_ids'])
        all_questions.extend(batch['questions'])
        all_true_answers.extend(batch['answers'])
        
        # Convert predictions to answer strings
        pred_answers = [dataset.idx_to_answer[idx] for idx in preds.cpu().numpy()]
        all_pred_answers.extend(pred_answers)
    
    # Compute metrics
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    cm = confusion_matrix(all_labels, all_preds)
    
    # Create detailed results
    results = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist(),
        'predictions': [
            {
                'video_id': vid,
                'question': q,
                'true_answer': true_ans,
                'pred_answer': pred_ans,
                'correct': true_ans == pred_ans
            }
            for vid, q, true_ans, pred_ans in zip(
                all_video_ids, all_questions, all_true_answers, all_pred_answers
            )
        ]
    }
    
    return results

# ============================================================================
# Main Training Loop
# ============================================================================

def main():
    # Set random seed
    torch.manual_seed(Config.seed)
    np.random.seed(Config.seed)
    
    # Create output directories
    os.makedirs(Config.output_dir, exist_ok=True)
    os.makedirs(Config.checkpoint_dir, exist_ok=True)
    os.makedirs(Config.results_dir, exist_ok=True)
    
    print("=" * 80)
    print("Temporal LV-GPT Training")
    print("=" * 80)
    print(f"Device: {Config.device}")
    print(f"Output directory: {Config.output_dir}")
    
    # Load data
    print("\nLoading data...")
    with open(Config.qa_pairs_file, 'r') as f:
        qa_data = json.load(f)
    
    # Handle different JSON structures
    if isinstance(qa_data, dict):
        # Check if it's a wrapper with 'qa_pairs' key
        if 'qa_pairs' in qa_data:
            print("Detected nested structure with 'qa_pairs' key")
            qa_pairs = qa_data['qa_pairs']
            if not isinstance(qa_pairs, list):
                print(f"Error: 'qa_pairs' should be a list, got {type(qa_pairs)}")
                return
        # Check if it's split-based structure: {"train": [...], "val": [...], "test": [...]}
        elif 'train' in qa_data or 'test' in qa_data or 'val' in qa_data:
            print("Detected split-based dictionary structure")
            qa_pairs = []
            for split in ['train', 'val', 'test']:
                if split in qa_data:
                    for item in qa_data[split]:
                        if isinstance(item, dict):
                            item['split'] = split  # Ensure split field exists
                            qa_pairs.append(item)
                        else:
                            print(f"Warning: Skipping non-dict item in {split}: {item}")
        else:
            print(f"Error: Unexpected dictionary structure with keys: {list(qa_data.keys())}")
            print("Expected either:")
            print("  - A list of QA pairs")
            print("  - A dict with 'qa_pairs' key")
            print("  - A dict with 'train'/'val'/'test' keys")
            return
    elif isinstance(qa_data, list):
        print("Detected list structure")
        qa_pairs = qa_data
    else:
        print(f"Error: Unexpected JSON type: {type(qa_data)}")
        return
    
    print(f"Total QA pairs: {len(qa_pairs)}")
    
    # Verify structure
    if len(qa_pairs) == 0:
        print("Error: No QA pairs found!")
        return
    
    sample = qa_pairs[0]
    if not isinstance(sample, dict):
        print(f"Error: First item is not a dictionary: {sample}")
        return
    
    required_fields = ['video_id', 'question', 'answer']
    missing_fields = [f for f in required_fields if f not in sample]
    if missing_fields:
        print(f"Error: QA pairs missing required fields: {missing_fields}")
        print(f"Available fields: {list(sample.keys())}")
        print(f"Sample item: {json.dumps(sample, indent=2)}")
        return
    
    # Check for split field
    if 'split' not in sample:
        print("Warning: Items don't have 'split' field. Adding automatic splits (70/15/15)...")
        # Add default splits if missing (70/15/15)
        np.random.seed(Config.seed)
        np.random.shuffle(qa_pairs)
        n = len(qa_pairs)
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)
        for i, item in enumerate(qa_pairs):
            if i < train_end:
                item['split'] = 'train'
            elif i < val_end:
                item['split'] = 'val'
            else:
                item['split'] = 'test'
        print(f"Added splits: {train_end} train, {val_end-train_end} val, {n-val_end} test")
    
    # Initialize tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(Config.gpt2_model)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create datasets
    train_dataset = DukeTemporalVQADataset(qa_pairs, Config.iframes_dir, tokenizer, Config, split='train')
    val_dataset = DukeTemporalVQADataset(qa_pairs, Config.iframes_dir, tokenizer, Config, split='val')
    test_dataset = DukeTemporalVQADataset(qa_pairs, Config.iframes_dir, tokenizer, Config, split='test')
    
    # Print summary of missing videos
    total_missing = len(set(train_dataset.missing_videos + val_dataset.missing_videos + test_dataset.missing_videos))
    if total_missing > 0:
        print(f"\n⚠️  Warning: {total_missing} videos have no frames or are missing")
        print(f"   Train: {len(train_dataset.missing_videos)} videos")
        print(f"   Val: {len(val_dataset.missing_videos)} videos")
        print(f"   Test: {len(test_dataset.missing_videos)} videos")
        print(f"   These samples will be skipped during training/evaluation")
    
    # Update num_classes based on actual data
    Config.num_classes = len(train_dataset.answer_to_idx)
    print(f"\nNumber of classes: {Config.num_classes}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Initialize model
    print("\nInitializing model...")
    model = TemporalLVGPT(Config).to(Config.device)
    
    # Setup optimizer and scheduler
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=Config.learning_rate,
        weight_decay=Config.weight_decay
    )
    
    # Cosine learning rate schedule with warmup
    num_training_steps = len(train_loader) * Config.num_epochs
    num_warmup_steps = len(train_loader) * Config.warmup_epochs
    
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Training loop
    print("\n" + "=" * 80)
    print("Starting Training")
    print("=" * 80)
    
    best_val_accuracy = 0
    training_history = []
    
    for epoch in range(Config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{Config.num_epochs}")
        print("-" * 80)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, Config)
        print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}")
        
        # Validate
        val_results = evaluate(model, val_loader, Config, val_dataset)
        print(f"Val Loss: {val_results['loss']:.4f}, Val Accuracy: {val_results['accuracy']:.4f}")
        print(f"Val Precision: {val_results['precision']:.4f}, Val Recall: {val_results['recall']:.4f}, Val F1: {val_results['f1']:.4f}")
        
        # Save training history
        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'val_loss': val_results['loss'],
            'val_accuracy': val_results['accuracy'],
            'val_precision': val_results['precision'],
            'val_recall': val_results['recall'],
            'val_f1': val_results['f1']
        })
        
        # Save best model
        if val_results['accuracy'] > best_val_accuracy:
            best_val_accuracy = val_results['accuracy']
            checkpoint_path = os.path.join(Config.checkpoint_dir, 'best_model.pt')
            
            # Create a picklable config dict (only save hyperparameters)
            config_dict = {
                'vision_model': Config.vision_model,
                'vision_embed_dim': Config.vision_embed_dim,
                'gpt2_model': Config.gpt2_model,
                'gpt2_embed_dim': Config.gpt2_embed_dim,
                'num_classes': Config.num_classes,
                'max_frames': Config.max_frames,
                'batch_size': Config.batch_size,
                'num_epochs': Config.num_epochs,
                'learning_rate': Config.learning_rate,
                'img_size': Config.img_size,
                'max_question_length': Config.max_question_length
            }
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_results['accuracy'],
                'config': config_dict
            }, checkpoint_path)
            print(f"Saved best model (Val Acc: {best_val_accuracy:.4f})")
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(Config.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pt')
            
            # Create a picklable config dict (only save hyperparameters)
            config_dict = {
                'vision_model': Config.vision_model,
                'vision_embed_dim': Config.vision_embed_dim,
                'gpt2_model': Config.gpt2_model,
                'gpt2_embed_dim': Config.gpt2_embed_dim,
                'num_classes': Config.num_classes,
                'max_frames': Config.max_frames,
                'batch_size': Config.batch_size,
                'num_epochs': Config.num_epochs,
                'learning_rate': Config.learning_rate,
                'img_size': Config.img_size,
                'max_question_length': Config.max_question_length
            }
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_results['accuracy'],
                'config': config_dict
            }, checkpoint_path)
    
    # Save training history
    history_path = os.path.join(Config.results_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    
    # Final evaluation on test set
    print("\n" + "=" * 80)
    print("Final Evaluation on Test Set")
    print("=" * 80)
    
    # Load best model
    checkpoint = torch.load(os.path.join(Config.checkpoint_dir, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_results = evaluate(model, test_loader, Config, test_dataset)
    print(f"\nTest Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test Precision: {test_results['precision']:.4f}")
    print(f"Test Recall: {test_results['recall']:.4f}")
    print(f"Test F1: {test_results['f1']:.4f}")
    
    # Save test results
    test_results_path = os.path.join(Config.results_dir, 'test_results.json')
    with open(test_results_path, 'w') as f:
        json.dump({
            'accuracy': test_results['accuracy'],
            'precision': test_results['precision'],
            'recall': test_results['recall'],
            'f1': test_results['f1'],
            'predictions': test_results['predictions']
        }, f, indent=2)
    
    # Save per-sample predictions
    predictions_path = os.path.join(Config.results_dir, 'predictions.csv')
    pd.DataFrame(test_results['predictions']).to_csv(predictions_path, index=False)
    
    print(f"\nResults saved to {Config.results_dir}")
    print("Training complete!")

if __name__ == "__main__":
    main()

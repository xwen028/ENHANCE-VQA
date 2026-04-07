#!/usr/bin/env python3
"""
Bangladesh Laryngoscopy VQA Training - Quick Run
=================================================
Trains a VQA model on Bangladesh NICRH laryngoscopy dataset
Using binary anatomical findings as classification targets
"""

import os
import json
import random
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    # Paths (UPDATE THESE!)
    "data_root": "/mnt/markwen/Bangladesh1",  # Folder containing 1701, 1753, etc.
    "csv_path": "/mnt/markwen/bangladesh_data_description.csv",
    "output_dir": "/mnt/markwen/bangladesh_baseline_output",
    
    # Dataset
    "max_train_samples": 50,   # Use 50 for training (quick run)
    "max_val_samples": 20,     # Use 20 for validation
    "val_patient_ids": [  # Reserve these for validation
        "3053", "3045", "2493", "2240", "2221",  # Last 5 from your screenshots
    ],
    
    # Training
    "num_epochs": 5,
    "batch_size": 8,  # Smaller batch for varied image sizes
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "seed": 42,
    
    # Model
    "vision_dim": 768,
    "gpt2_model": "gpt2",
    "max_question_length": 30,  # Longer questions for anatomy
    "image_size": 224,
    
    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# Binary columns to use for Q&A generation
BINARY_COLUMNS = [
    "Nasopharynx_Binary",
    "Base_of_the_Tongue_Binary", 
    "Valleculae_Binary",
    "Pharynx_Binary",
    "Pyriform_Fossa_Binary",
    "Larynx_Binary",
    "Epiglottis_Binary",
    "AE_Fold_Binary",
    "Arytenoid_region_Binary",
    "Vestibule_Binary",
    "Vocal_Cords_Binary",
    "Vocal_Cord_Movement_Binary",
    "Subglottis_Binary",
]

# Question templates for each anatomical region
QUESTION_TEMPLATES = {
    "Nasopharynx_Binary": "Is the nasopharynx normal?",
    "Base_of_the_Tongue_Binary": "Is the base of tongue normal?",
    "Valleculae_Binary": "Are the valleculae normal?",
    "Pharynx_Binary": "Is the pharynx normal?",
    "Pyriform_Fossa_Binary": "Are the pyriform fossae normal?",
    "Larynx_Binary": "Is the larynx normal?",
    "Epiglottis_Binary": "Is the epiglottis normal?",
    "AE_Fold_Binary": "Are the aryepiglottic folds normal?",
    "Arytenoid_region_Binary": "Is the arytenoid region normal?",
    "Vestibule_Binary": "Is the vestibule normal?",
    "Vocal_Cords_Binary": "Are the vocal cords normal?",
    "Vocal_Cord_Movement_Binary": "Is vocal cord movement normal?",
    "Subglottis_Binary": "Is the subglottis normal?",
}

# ============================================================================
# LOGGING SETUP
# ============================================================================

os.makedirs(CONFIG["output_dir"], exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(CONFIG["output_dir"], "train.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# SET SEED FOR REPRODUCIBILITY
# ============================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(CONFIG["seed"])

# ============================================================================
# DATASET CLASS
# ============================================================================

class BangladeshVQADataset(Dataset):
    """
    Bangladesh Laryngoscopy VQA Dataset
    Generates Q&A pairs from binary anatomical findings
    """
    
    def __init__(self, csv_path, data_root, patient_ids, transform=None, logger=None):
        self.data_root = data_root
        self.transform = transform
        self.logger = logger or logging.getLogger(__name__)
        
        # Load CSV
        self.df = pd.read_csv(csv_path)
        self.df['Patient_ID'] = self.df['Patient_ID'].astype(str)
        
        # Filter to specified patient IDs
        self.df = self.df[self.df['Patient_ID'].isin(patient_ids)]
        
        self.logger.info(f"Loaded {len(self.df)} patients from CSV")
        
        # Generate Q&A pairs
        self.samples = []
        self.answer_set = set()
        
        for idx, row in self.df.iterrows():
            patient_id = row['Patient_ID']
            patient_folder = os.path.join(data_root, patient_id)
            
            if not os.path.exists(patient_folder):
                self.logger.warning(f"  ⚠️  Folder not found: {patient_folder}")
                continue
            
            # Get all .bmp images in this patient folder
            image_files = sorted([f for f in os.listdir(patient_folder) 
                                if f.endswith('.bmp')])
            
            if not image_files:
                self.logger.warning(f"  ⚠️  No .bmp images in {patient_id}")
                continue
            
            # Generate Q&A pairs for each binary column
            for col in BINARY_COLUMNS:
                if col not in row or pd.isna(row[col]):
                    continue
                
                question = QUESTION_TEMPLATES.get(col, f"Is {col.replace('_Binary', '')} normal?")
                
                # Answer: "normal" if 0, "abnormal" if 1
                answer = "normal" if row[col] == 0 else "abnormal"
                self.answer_set.add(answer)
                
                # Use first image for this Q&A pair
                # (In full version, could use all images)
                image_path = os.path.join(patient_folder, image_files[0])
                
                self.samples.append({
                    'patient_id': patient_id,
                    'image_path': image_path,
                    'question': question,
                    'answer': answer,
                })
        
        self.logger.info(f"Generated {len(self.samples)} Q&A pairs")
        self.logger.info(f"Unique answers: {sorted(self.answer_set)}")
        
        # Build answer vocabulary
        self.answer_vocab = {ans: idx for idx, ans in enumerate(sorted(self.answer_set))}
        self.idx_to_answer = {idx: ans for ans, idx in self.answer_vocab.items()}
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(sample['image_path']).convert('RGB')
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            self.logger.error(f"Error loading {sample['image_path']}: {e}")
            # Return black image as fallback
            image = torch.zeros(3, CONFIG["image_size"], CONFIG["image_size"])
        
        question = sample['question']
        answer_idx = self.answer_vocab[sample['answer']]
        
        return {
            'image': image,
            'question': question,
            'answer': sample['answer'],
            'answer_idx': answer_idx,
        }

# ============================================================================
# MODEL ARCHITECTURE (Same as EndoVis baseline)
# ============================================================================

class SimpleCNNEncoder(nn.Module):
    """Simple CNN to encode images to vision_dim"""
    def __init__(self, vision_dim=768):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(512, vision_dim)
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class SimpleVQAModel(nn.Module):
    """Simple VQA model: Vision + GPT2 + Classifier"""
    def __init__(self, vision_dim, num_classes):
        super().__init__()
        from transformers import GPT2Model, GPT2Tokenizer
        
        self.vision_encoder = SimpleCNNEncoder(vision_dim)
        self.gpt2 = GPT2Model.from_pretrained(CONFIG["gpt2_model"])
        self.tokenizer = GPT2Tokenizer.from_pretrained(CONFIG["gpt2_model"])
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Match vision_dim to GPT2 hidden size
        gpt2_dim = self.gpt2.config.hidden_size
        if vision_dim != gpt2_dim:
            self.vision_projection = nn.Linear(vision_dim, gpt2_dim)
        else:
            self.vision_projection = nn.Identity()
        
        # Token type embeddings
        self.token_type_embeddings = nn.Embedding(2, gpt2_dim)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(gpt2_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, images, questions):
        batch_size = images.size(0)
        
        # Encode images
        vision_features = self.vision_encoder(images)  # [batch, vision_dim]
        vision_features = self.vision_projection(vision_features)  # [batch, gpt2_dim]
        vision_features = vision_features.unsqueeze(1)  # [batch, 1, gpt2_dim]
        
        # Tokenize questions
        encoded = self.tokenizer(
            questions,
            padding=True,
            truncation=True,
            max_length=CONFIG["max_question_length"],
            return_tensors="pt"
        )
        input_ids = encoded['input_ids'].to(images.device)
        attention_mask = encoded['attention_mask'].to(images.device)
        
        # Get text embeddings
        text_embeds = self.gpt2.wte(input_ids)  # [batch, seq_len, gpt2_dim]
        
        # Concatenate: text first, then vision
        combined_embeds = torch.cat([text_embeds, vision_features], dim=1)
        
        # Create token type IDs
        text_type = torch.zeros(text_embeds.size(0), text_embeds.size(1), 
                                dtype=torch.long, device=images.device)
        vision_type = torch.ones(vision_features.size(0), vision_features.size(1),
                                 dtype=torch.long, device=images.device)
        token_type_ids = torch.cat([text_type, vision_type], dim=1)
        
        # Add token type embeddings
        type_embeds = self.token_type_embeddings(token_type_ids)
        combined_embeds = combined_embeds + type_embeds
        
        # Create attention mask for combined sequence
        vision_mask = torch.ones(batch_size, 1, dtype=torch.long, device=images.device)
        combined_mask = torch.cat([attention_mask, vision_mask], dim=1)
        
        # Pass through GPT2
        outputs = self.gpt2(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask
        )
        
        # Use the last token's representation for classification
        last_hidden = outputs.last_hidden_state[:, -1, :]  # [batch, gpt2_dim]
        
        # Classify
        logits = self.classifier(last_hidden)  # [batch, num_classes]
        
        return logits

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        images = batch['image'].to(device)
        questions = batch['question']
        labels = batch['answer_idx'].to(device)
        
        optimizer.zero_grad()
        
        logits = model(images, questions)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return avg_loss, accuracy

def evaluate(model, dataloader, criterion, device, output_file=None):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    predictions = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            questions = batch['question']
            labels = batch['answer_idx'].to(device)
            answers = batch['answer']
            
            logits = model(images, questions)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Store predictions
            for i in range(len(questions)):
                pred_idx = preds[i].item()
                true_idx = labels[i].item()
                pred_answer = dataloader.dataset.idx_to_answer[pred_idx]
                
                predictions.append({
                    'question': questions[i],
                    'true_answer': answers[i],
                    'predicted_answer': pred_answer,
                    'predicted_idx': pred_idx,
                    'true_idx': true_idx,
                    'correct': pred_idx == true_idx
                })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )
    
    # Save predictions
    if output_file:
        with open(output_file, 'w') as f:
            for pred in predictions:
                f.write(json.dumps(pred) + '\n')
    
    return avg_loss, accuracy, precision, recall, f1

# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def main():
    logger.info("=" * 80)
    logger.info("BANGLADESH LARYNGOSCOPY VQA - QUICK BASELINE")
    logger.info("=" * 80)
    logger.info(f"Start time: {datetime.now()}")
    logger.info("")
    
    # Log configuration
    logger.info("HYPERPARAMETERS:")
    for key, value in CONFIG.items():
        logger.info(f"  {key}: {value}")
    logger.info("")
    
    # Check device
    logger.info(f"Device: {CONFIG['device']}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    logger.info("")
    
    # Prepare data transforms
    transform = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Get all patient IDs from CSV
    df = pd.read_csv(CONFIG["csv_path"])
    df['Patient_ID'] = df['Patient_ID'].astype(str)
    all_patient_ids = df['Patient_ID'].tolist()
    
    # Split train/val
    val_ids = CONFIG["val_patient_ids"]
    train_ids = [pid for pid in all_patient_ids if pid not in val_ids]
    
    logger.info(f"Total patients: {len(all_patient_ids)}")
    logger.info(f"Train patients: {len(train_ids)}")
    logger.info(f"Val patients: {len(val_ids)}")
    logger.info("")
    
    # Create datasets
    logger.info("Creating training dataset...")
    train_dataset = BangladeshVQADataset(
        CONFIG["csv_path"],
        CONFIG["data_root"],
        train_ids,
        transform=transform,
        logger=logger
    )
    
    logger.info("Creating validation dataset...")
    val_dataset = BangladeshVQADataset(
        CONFIG["csv_path"],
        CONFIG["data_root"],
        val_ids,
        transform=transform,
        logger=logger
    )
    
    # Limit samples if requested
    if CONFIG["max_train_samples"] and len(train_dataset) > CONFIG["max_train_samples"]:
        indices = random.sample(range(len(train_dataset)), CONFIG["max_train_samples"])
        train_dataset.samples = [train_dataset.samples[i] for i in indices]
        logger.info(f"Limited train to {len(train_dataset)} samples")
    
    if CONFIG["max_val_samples"] and len(val_dataset) > CONFIG["max_val_samples"]:
        indices = random.sample(range(len(val_dataset)), CONFIG["max_val_samples"])
        val_dataset.samples = [val_dataset.samples[i] for i in indices]
        logger.info(f"Limited val to {len(val_dataset)} samples")
    
    logger.info("")
    logger.info(f"Final train size: {len(train_dataset)}")
    logger.info(f"Final val size: {len(val_dataset)}")
    logger.info(f"Number of classes: {len(train_dataset.answer_vocab)}")
    logger.info(f"Answer vocabulary: {train_dataset.answer_vocab}")
    logger.info("")
    
    # Save answer vocabulary
    vocab_path = os.path.join(CONFIG["output_dir"], "answer_vocab.json")
    with open(vocab_path, 'w') as f:
        json.dump(train_dataset.answer_vocab, f, indent=2)
    logger.info(f"Saved answer vocabulary to {vocab_path}")
    logger.info("")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info("")
    
    # Initialize model
    logger.info("Initializing model...")
    model = SimpleVQAModel(
        vision_dim=CONFIG["vision_dim"],
        num_classes=len(train_dataset.answer_vocab)
    ).to(CONFIG["device"])
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info("")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"]
    )
    
    # Training loop
    logger.info("=" * 80)
    logger.info("TRAINING START")
    logger.info("=" * 80)
    logger.info("")
    
    best_val_acc = 0.0
    epoch_results = []
    
    for epoch in range(1, CONFIG["num_epochs"] + 1):
        logger.info(f"Epoch {epoch}/{CONFIG['num_epochs']}")
        logger.info("-" * 80)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, CONFIG["device"])
        logger.info(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}")
        
        # Evaluate
        pred_file = os.path.join(CONFIG["output_dir"], f"predictions_epoch{epoch}.jsonl")
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(
            model, val_loader, criterion, CONFIG["device"], pred_file
        )
        logger.info(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")
        logger.info(f"Val Precision: {val_prec:.4f}, Recall: {val_rec:.4f}, F1: {val_f1:.4f}")
        
        # Save results
        epoch_results.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_precision': val_prec,
            'val_recall': val_rec,
            'val_f1': val_f1,
        })
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = os.path.join(CONFIG["output_dir"], "best_model.pth")
            torch.save({
                'epoch': epoch,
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
    
    results = {
        'config': CONFIG,
        'best_val_acc': best_val_acc,
        'epoch_results': epoch_results,
    }
    
    results_path = os.path.join(CONFIG["output_dir"], "results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")
    logger.info(f"End time: {datetime.now()}")

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Bangladesh Laryngoscopy VQA Training - ENHANCED VERSION
========================================================
Generates sophisticated Q&A pairs from narrative clinical reports
Uses 6 Q&A types: Presence, Localization, Pathology, Extent, Functional, Context
"""

import os
import json
import random
import logging
import re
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
    "data_root": "/mnt/markwen/Bangladesh1",
    "csv_path": "/mnt/markwen/bangladesh_data_description.csv",
    "output_dir": "/mnt/markwen/bangladesh_enhanced_output",
    
    # Dataset
    "max_train_samples": None,  # Use all available (not limited)
    "max_val_samples": None,
    "val_patient_ids": [  # Reserve these for validation
        "3053", "3045", "2493", "2240", "2221",
    ],
    
    # Training
    "num_epochs": 10,  # More epochs for better learning
    "batch_size": 8,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "seed": 42,
    
    # Model
    "vision_dim": 768,
    "gpt2_model": "gpt2",
    "max_question_length": 50,  # Longer for complex questions
    "image_size": 224,
    
    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ============================================================================
# ANATOMICAL REGIONS & METADATA
# ============================================================================

ANATOMICAL_REGIONS = {
    "Nasopharynx": {"binary": "Nasopharynx_Binary", "text": "Nasopharynx_Text"},
    "Base of Tongue": {"binary": "Base_of_the_Tongue_Binary", "text": "Base_of_the_Tongue_Text"},
    "Valleculae": {"binary": "Valleculae_Binary", "text": "Valleculae_Text"},
    "Pharynx": {"binary": "Pharynx_Binary", "text": "Pharynx_Text"},
    "Pyriform Fossa": {"binary": "Pyriform_Fossa_Binary", "text": "Pyriform_Fossa_Text"},
    "Larynx": {"binary": "Larynx_Binary", "text": "Larynx_Text"},
    "Epiglottis": {"binary": "Epiglottis_Binary", "text": "Epiglottis_Text"},
    "AE Fold": {"binary": "AE_Fold_Binary", "text": "AE_Fold_Text"},
    "Arytenoid Region": {"binary": "Arytenoid_region_Binary", "text": "Arytenoid_region_Text"},
    "Vestibule": {"binary": "Vestibule_Binary", "text": "Vestibule_Text"},
    "Vocal Cords": {"binary": "Vocal_Cords_Binary", "text": "Vocal_Cords_Text"},
    "Vocal Cord Movement": {"binary": "Vocal_Cord_Movement_Binary", "text": "Vocal_Cord_Movement_Text"},
    "Subglottis": {"binary": "Subglottis_Binary", "text": "Subglottis_Text"},
}

# Pathology keywords for extraction
PATHOLOGY_KEYWORDS = {
    r'\bgrowth\b': "growth",
    r'\bmass\b': "mass",
    r'\btumor\b': "tumor",
    r'\bulcer(ative)?\b': "ulcerative lesion",
    r'\bpalsy\b': "palsy",
    r'\bfixed\b': "fixed",
    r'\bimmobile\b': "immobile",
    r'\bparalysis\b': "paralysis",
    r'\bedema\b': "edema",
    r'\bswelling\b': "swelling",
    r'\bstenosis\b': "stenosis",
    r'\bnarrowing\b': "narrowing",
    r'\bgranulation\b': "granulation tissue",
    r'\bleukoplakia\b': "leukoplakia",
    r'\binvolve(d|ment)?\b': "involvement",
    r'\bexophytic\b': "exophytic",
    r'\binfiltrativ(e)?\b': "infiltrative",
}

# ============================================================================
# Q&A GENERATION CLASS
# ============================================================================

class ClinicalQAGenerator:
    """
    Generates clinical Q&A pairs from Bangladesh laryngoscopy reports
    Implements 6 Q&A types: Presence, Localization, Pathology, Extent, Functional, Context
    """
    
    def __init__(self):
        self.qa_pairs = []
        self.answer_vocab = set()
    
    def extract_laterality(self, text):
        """Extract left/right/bilateral from text"""
        text_lower = text.lower()
        
        if "bilateral" in text_lower or ("left" in text_lower and "right" in text_lower):
            return "bilateral"
        elif "left" in text_lower or "lt." in text_lower or "lt " in text_lower:
            return "left"
        elif "right" in text_lower or "rt." in text_lower or "rt " in text_lower:
            return "right"
        return None
    
    def extract_pathology_type(self, text):
        """Extract pathology type using keyword matching"""
        text_lower = text.lower()
        found_pathologies = []
        
        for pattern, pathology in PATHOLOGY_KEYWORDS.items():
            if re.search(pattern, text_lower):
                found_pathologies.append(pathology)
        
        # Return most specific pathology
        if found_pathologies:
            # Prioritize more specific terms
            priority = ["ulcerative lesion", "exophytic", "infiltrative", 
                       "growth", "mass", "palsy", "fixed"]
            for p in priority:
                if p in found_pathologies:
                    return p
            return found_pathologies[0]
        
        return None
    
    def extract_anatomical_subsite(self, text):
        """Extract anatomical subsite (supraglottic, glottic, subglottic, etc.)"""
        subsites = [
            "supraglottic", "glottic", "subglottic", "pyriform fossa",
            "aryepiglottic fold", "AEF", "vestibule", "arytenoid",
            "vocal cord", "epiglottis", "base of tongue", "valleculae"
        ]
        
        text_lower = text.lower()
        found_subsites = []
        
        for subsite in subsites:
            if subsite in text_lower:
                found_subsites.append(subsite)
        
        return found_subsites if found_subsites else None
    
    def generate_qa_for_region(self, region_name, binary_value, text_value, image_path, patient_id):
        """
        Generate multiple Q&A pairs for one anatomical region
        Implements the 6 Q&A types
        """
        qa_list = []
        
        # Skip if no data
        if pd.isna(binary_value) and (pd.isna(text_value) or text_value == ""):
            return qa_list
        
        text = str(text_value) if not pd.isna(text_value) else ""
        is_normal = (binary_value == 0) or ("normal" in text.lower() and text.lower().strip() == "normal")
        
        # ====================================================================
        # TYPE 1: PRESENCE QUESTIONS (Binary-based)
        # ====================================================================
        
        # Q: "Is there abnormality in the [region]?"
        qa_list.append({
            'patient_id': patient_id,
            'image_path': image_path,
            'question': f"Is there abnormality in the {region_name.lower()}?",
            'answer': "no" if is_normal else "yes",
            'qa_type': 'presence',
        })
        
        # Only generate more questions if abnormal
        if is_normal or not text or text.strip().lower() == "normal":
            return qa_list
        
        # ====================================================================
        # TYPE 2: LOCALIZATION QUESTIONS
        # ====================================================================
        
        laterality = self.extract_laterality(text)
        if laterality:
            qa_list.append({
                'patient_id': patient_id,
                'image_path': image_path,
                'question': f"Which side is affected in the {region_name.lower()}?",
                'answer': laterality,
                'qa_type': 'localization',
            })
        
        subsites = self.extract_anatomical_subsite(text)
        if subsites:
            # Take the most specific subsite
            subsite = subsites[0]
            qa_list.append({
                'patient_id': patient_id,
                'image_path': image_path,
                'question': f"What is the specific location of the abnormality?",
                'answer': subsite,
                'qa_type': 'localization',
            })
        
        # ====================================================================
        # TYPE 3: PATHOLOGY DESCRIPTION QUESTIONS
        # ====================================================================
        
        pathology = self.extract_pathology_type(text)
        if pathology:
            qa_list.append({
                'patient_id': patient_id,
                'image_path': image_path,
                'question': f"What type of lesion is present in the {region_name.lower()}?",
                'answer': pathology,
                'qa_type': 'pathology',
            })
        
        # ====================================================================
        # TYPE 4: EXTENT/SEVERITY QUESTIONS
        # ====================================================================
        
        # Check for extension/involvement
        if "extending to" in text.lower() or "involving" in text.lower():
            # Extract what it's extending to
            match = re.search(r'extending to (the )?([^,.]+)', text.lower())
            if match:
                extension_site = match.group(2).strip()
                qa_list.append({
                    'patient_id': patient_id,
                    'image_path': image_path,
                    'question': f"Does the lesion extend beyond the {region_name.lower()}?",
                    'answer': "yes",
                    'qa_type': 'extent',
                })
        
        # ====================================================================
        # TYPE 5: FUNCTIONAL ASSESSMENT QUESTIONS
        # ====================================================================
        
        # For vocal cord movement specifically
        if "vocal cord" in region_name.lower():
            if "fixed" in text.lower() or "immobile" in text.lower():
                qa_list.append({
                    'patient_id': patient_id,
                    'image_path': image_path,
                    'question': "What is the vocal cord mobility status?",
                    'answer': "fixed" if "fixed" in text.lower() else "immobile",
                    'qa_type': 'functional',
                })
            elif "palsy" in text.lower() or "paralysis" in text.lower():
                side = self.extract_laterality(text)
                answer = f"{side} palsy" if side else "palsy"
                qa_list.append({
                    'patient_id': patient_id,
                    'image_path': image_path,
                    'question': "Is there any vocal cord paralysis?",
                    'answer': answer,
                    'qa_type': 'functional',
                })
        
        return qa_list
    
    def generate_context_qa(self, row, image_path, patient_id):
        """
        Generate TYPE 6: CLINICAL CONTEXT QUESTIONS
        From metadata fields (Indication, Medication, Procedure, etc.)
        """
        qa_list = []
        
        # Indication
        if 'Indication' in row and not pd.isna(row['Indication']):
            indication = str(row['Indication']).strip()
            if indication and indication.lower() != 'nan':
                qa_list.append({
                    'patient_id': patient_id,
                    'image_path': image_path,
                    'question': "What was the indication for the procedure?",
                    'answer': indication.lower(),
                    'qa_type': 'context',
                })
        
        # Medication
        if 'Medication' in row and not pd.isna(row['Medication']):
            medication = str(row['Medication']).strip()
            if medication and medication.lower() != 'nan' and medication.lower() != 'n/a':
                qa_list.append({
                    'patient_id': patient_id,
                    'image_path': image_path,
                    'question': "What medication was used during the procedure?",
                    'answer': medication.lower(),
                    'qa_type': 'context',
                })
        
        # Procedure type
        if 'Procedure' in row and not pd.isna(row['Procedure']):
            procedure = str(row['Procedure']).strip()
            if procedure and procedure.lower() != 'nan':
                qa_list.append({
                    'patient_id': patient_id,
                    'image_path': image_path,
                    'question': "What type of procedure was performed?",
                    'answer': procedure.upper(),  # FOL, etc. are typically uppercase
                    'qa_type': 'context',
                })
        
        return qa_list
    
    def generate_all_qa(self, df, data_root, patient_ids, logger):
        """Generate all Q&A pairs for given patients"""
        all_qa_pairs = []
        
        for patient_id in patient_ids:
            # Get patient data
            patient_data = df[df['Patient_ID'] == patient_id]
            if len(patient_data) == 0:
                continue
            
            row = patient_data.iloc[0]
            
            # Get images
            patient_folder = os.path.join(data_root, patient_id)
            if not os.path.exists(patient_folder):
                logger.warning(f"  ⚠️  Folder not found: {patient_folder}")
                continue
            
            image_files = sorted([f for f in os.listdir(patient_folder) 
                                if f.endswith(('.bmp', '.jpg', '.jpeg', '.png'))])
            
            if not image_files:
                logger.warning(f"  ⚠️  No images in {patient_id}")
                continue
            
            # Use first image for all Q&A pairs from this patient
            image_path = os.path.join(patient_folder, image_files[0])
            
            # Generate Q&A for each anatomical region
            for region_name, columns in ANATOMICAL_REGIONS.items():
                binary_col = columns['binary']
                text_col = columns['text']
                
                binary_value = row[binary_col] if binary_col in row else None
                text_value = row[text_col] if text_col in row else ""
                
                region_qa = self.generate_qa_for_region(
                    region_name, binary_value, text_value, 
                    image_path, patient_id
                )
                all_qa_pairs.extend(region_qa)
            
            # Generate context Q&A
            context_qa = self.generate_context_qa(row, image_path, patient_id)
            all_qa_pairs.extend(context_qa)
        
        # Build answer vocabulary
        for qa in all_qa_pairs:
            self.answer_vocab.add(qa['answer'])
        
        logger.info(f"Generated {len(all_qa_pairs)} Q&A pairs")
        logger.info(f"Unique answers: {len(self.answer_vocab)}")
        
        # Show Q&A type distribution
        qa_type_counts = {}
        for qa in all_qa_pairs:
            qa_type = qa['qa_type']
            qa_type_counts[qa_type] = qa_type_counts.get(qa_type, 0) + 1
        
        logger.info("Q&A Type Distribution:")
        for qa_type, count in sorted(qa_type_counts.items()):
            logger.info(f"  {qa_type}: {count}")
        
        return all_qa_pairs

# ============================================================================
# DATASET CLASS
# ============================================================================

class BangladeshEnhancedVQADataset(Dataset):
    """Enhanced Bangladesh VQA Dataset with clinical Q&A"""
    
    def __init__(self, qa_pairs, answer_vocab, transform=None):
        self.qa_pairs = qa_pairs
        self.answer_vocab = answer_vocab
        self.idx_to_answer = {idx: ans for ans, idx in answer_vocab.items()}
        self.transform = transform
    
    def __len__(self):
        return len(self.qa_pairs)
    
    def __getitem__(self, idx):
        qa = self.qa_pairs[idx]
        
        # Load image
        try:
            image = Image.open(qa['image_path']).convert('RGB')
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            # Fallback to black image
            image = torch.zeros(3, CONFIG["image_size"], CONFIG["image_size"])
        
        answer_idx = self.answer_vocab[qa['answer']]
        
        return {
            'image': image,
            'question': qa['question'],
            'answer': qa['answer'],
            'answer_idx': answer_idx,
            'qa_type': qa['qa_type'],
        }

# ============================================================================
# MODEL (Same as before)
# ============================================================================

class SimpleCNNEncoder(nn.Module):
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
    def __init__(self, vision_dim, num_classes):
        super().__init__()
        from transformers import GPT2Model, GPT2Tokenizer
        
        self.vision_encoder = SimpleCNNEncoder(vision_dim)
        self.gpt2 = GPT2Model.from_pretrained(CONFIG["gpt2_model"])
        self.tokenizer = GPT2Tokenizer.from_pretrained(CONFIG["gpt2_model"])
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        gpt2_dim = self.gpt2.config.hidden_size
        if vision_dim != gpt2_dim:
            self.vision_projection = nn.Linear(vision_dim, gpt2_dim)
        else:
            self.vision_projection = nn.Identity()
        
        self.token_type_embeddings = nn.Embedding(2, gpt2_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(gpt2_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, images, questions):
        batch_size = images.size(0)
        vision_features = self.vision_encoder(images)
        vision_features = self.vision_projection(vision_features)
        vision_features = vision_features.unsqueeze(1)
        
        encoded = self.tokenizer(
            questions, padding=True, truncation=True,
            max_length=CONFIG["max_question_length"], return_tensors="pt"
        )
        input_ids = encoded['input_ids'].to(images.device)
        attention_mask = encoded['attention_mask'].to(images.device)
        
        text_embeds = self.gpt2.wte(input_ids)
        combined_embeds = torch.cat([text_embeds, vision_features], dim=1)
        
        text_type = torch.zeros(text_embeds.size(0), text_embeds.size(1), 
                                dtype=torch.long, device=images.device)
        vision_type = torch.ones(vision_features.size(0), vision_features.size(1),
                                 dtype=torch.long, device=images.device)
        token_type_ids = torch.cat([text_type, vision_type], dim=1)
        
        type_embeds = self.token_type_embeddings(token_type_ids)
        combined_embeds = combined_embeds + type_embeds
        
        vision_mask = torch.ones(batch_size, 1, dtype=torch.long, device=images.device)
        combined_mask = torch.cat([attention_mask, vision_mask], dim=1)
        
        outputs = self.gpt2(inputs_embeds=combined_embeds, attention_mask=combined_mask)
        last_hidden = outputs.last_hidden_state[:, -1, :]
        logits = self.classifier(last_hidden)
        
        return logits

# ============================================================================
# TRAINING FUNCTIONS (Same as before but with qa_type tracking)
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(dataloader, desc="Training"):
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
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy

def evaluate(model, dataloader, criterion, device, output_file=None):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    predictions = []
    
    # Track per-type accuracy
    type_stats = {}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            questions = batch['question']
            labels = batch['answer_idx'].to(device)
            answers = batch['answer']
            qa_types = batch['qa_type']
            
            logits = model(images, questions)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            for i in range(len(questions)):
                pred_idx = preds[i].item()
                true_idx = labels[i].item()
                pred_answer = dataloader.dataset.idx_to_answer[pred_idx]
                qa_type = qa_types[i]
                correct = (pred_idx == true_idx)
                
                # Track by type
                if qa_type not in type_stats:
                    type_stats[qa_type] = {'correct': 0, 'total': 0}
                type_stats[qa_type]['total'] += 1
                if correct:
                    type_stats[qa_type]['correct'] += 1
                
                predictions.append({
                    'question': questions[i],
                    'true_answer': answers[i],
                    'predicted_answer': pred_answer,
                    'qa_type': qa_type,
                    'correct': correct
                })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )
    
    # Calculate per-type accuracy
    type_accuracies = {}
    for qa_type, stats in type_stats.items():
        type_accuracies[qa_type] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
    
    if output_file:
        with open(output_file, 'w') as f:
            for pred in predictions:
                f.write(json.dumps(pred) + '\n')
    
    return avg_loss, accuracy, precision, recall, f1, type_accuracies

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

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

set_seed(CONFIG["seed"])

# ============================================================================
# MAIN
# ============================================================================

def main():
    logger.info("=" * 80)
    logger.info("BANGLADESH LARYNGOSCOPY VQA - ENHANCED VERSION")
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
    
    # Load CSV
    logger.info("Loading CSV...")
    df = pd.read_csv(CONFIG["csv_path"])
    df['Patient_ID'] = df['Patient_ID'].astype(str)
    logger.info(f"Loaded {len(df)} patients")
    logger.info("")
    
    # Split train/val
    val_ids = CONFIG["val_patient_ids"]
    all_ids = df['Patient_ID'].tolist()
    train_ids = [pid for pid in all_ids if pid not in val_ids]
    
    logger.info(f"Train patients: {len(train_ids)}")
    logger.info(f"Val patients: {len(val_ids)}")
    logger.info("")
    
    # Generate Q&A pairs
    logger.info("=" * 80)
    logger.info("GENERATING CLINICAL Q&A PAIRS")
    logger.info("=" * 80)
    logger.info("")
    
    qa_generator = ClinicalQAGenerator()
    
    logger.info("Generating training Q&A...")
    train_qa = qa_generator.generate_all_qa(df, CONFIG["data_root"], train_ids, logger)
    logger.info("")
    
    logger.info("Generating validation Q&A...")
    val_qa = qa_generator.generate_all_qa(df, CONFIG["data_root"], val_ids, logger)
    logger.info("")
    
    # Build vocabulary from all Q&A
    answer_vocab = {ans: idx for idx, ans in enumerate(sorted(qa_generator.answer_vocab))}
    logger.info(f"Total unique answers: {len(answer_vocab)}")
    logger.info(f"Answer vocabulary: {list(answer_vocab.keys())[:20]}...")  # Show first 20
    logger.info("")
    
    # Save answer vocabulary
    vocab_path = os.path.join(CONFIG["output_dir"], "answer_vocab.json")
    with open(vocab_path, 'w') as f:
        json.dump(answer_vocab, f, indent=2)
    logger.info(f"Saved answer vocabulary to {vocab_path}")
    logger.info("")
    
    # Create datasets
    transform = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = BangladeshEnhancedVQADataset(train_qa, answer_vocab, transform)
    val_dataset = BangladeshEnhancedVQADataset(val_qa, answer_vocab, transform)
    
    logger.info(f"Final train size: {len(train_dataset)}")
    logger.info(f"Final val size: {len(val_dataset)}")
    logger.info("")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"],
        shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=2, pin_memory=True
    )
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info("")
    
    # Initialize model
    logger.info("Initializing model...")
    model = SimpleVQAModel(
        vision_dim=CONFIG["vision_dim"],
        num_classes=len(answer_vocab)
    ).to(CONFIG["device"])
    
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total parameters: {total_params:,}")
    logger.info("")
    
    # Training setup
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
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, CONFIG["device"])
        logger.info(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}")
        
        pred_file = os.path.join(CONFIG["output_dir"], f"predictions_epoch{epoch}.jsonl")
        val_loss, val_acc, val_prec, val_rec, val_f1, type_accs = evaluate(
            model, val_loader, criterion, CONFIG["device"], pred_file
        )
        logger.info(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")
        logger.info(f"Val Precision: {val_prec:.4f}, Recall: {val_rec:.4f}, F1: {val_f1:.4f}")
        
        logger.info("Per-Type Accuracy:")
        for qa_type, acc in sorted(type_accs.items()):
            logger.info(f"  {qa_type}: {acc:.4f}")
        
        epoch_results.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_precision': val_prec,
            'val_recall': val_rec,
            'val_f1': val_f1,
            'type_accuracies': type_accs,
        })
        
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
    
    # Save results
    logger.info("=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Best validation accuracy: {best_val_acc:.4f}")
    logger.info("")
    
    results = {
        'config': CONFIG,
        'best_val_acc': best_val_acc,
        'epoch_results': epoch_results,
        'answer_vocab_size': len(answer_vocab),
        'train_qa_count': len(train_qa),
        'val_qa_count': len(val_qa),
    }
    
    results_path = os.path.join(CONFIG["output_dir"], "results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Saved results to {results_path}")
    logger.info(f"End time: {datetime.now()}")

if __name__ == '__main__':
    main()

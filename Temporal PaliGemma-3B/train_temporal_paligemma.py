#!/usr/bin/env python3
"""
Standalone Temporal PaliGemma Training Script
All-in-one script for training on Duke dataset with temporal_florence2 data

Usage:
    screen -S paligemma
    python3 train_temporal_paligemma.py
    # Detach: Ctrl+A, D
    # Reattach: screen -r paligemma
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    PaliGemmaForConditionalGeneration,
    PaliGemmaProcessor,
    get_linear_schedule_with_warmup
)
from peft import LoraConfig, get_peft_model, TaskType
import json
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple
import math


# =============================================================================
# CONFIGURATION - MODIFY THESE PATHS IF NEEDED
# =============================================================================

# Data paths (using temporal_florence2 data)
QA_JSON = Path.home() / "temporal_florence2/data/qa_pairs/temporal_qa.json"
IFRAMES_DIR = Path.home() / "temporal_florence2/data/iframes"

# Training hyperparameters
NUM_FRAMES = 16          # Sample 16 I-frames per video
NUM_QUERIES = 64         # Compress each frame to 64 tokens
LORA_RANK = 8           # LoRA rank
LORA_ALPHA = 16         # LoRA alpha
BATCH_SIZE = 2          # Batch size (adjust based on GPU memory)
NUM_EPOCHS = 5          # Number of training epochs (5 is optimal for small dataset)
LEARNING_RATE = 2e-4    # Learning rate
WARMUP_RATIO = 0.1      # Warmup ratio
NUM_WORKERS = 0         # DataLoader workers (0 to avoid multiprocessing issues)

# Output directory
OUTPUT_DIR = Path.home() / f"temporal_paligemma/outputs/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# Model name
MODEL_NAME = "google/paligemma-3b-pt-224"


# =============================================================================
# TEMPORAL MODULES
# =============================================================================

class TemporalPositionEmbedding(nn.Module):
    """Sinusoidal temporal position embeddings for frame sequence."""
    
    def __init__(self, d_model: int = 2048, max_frames: int = 32):
        super().__init__()
        self.d_model = d_model
        self.max_frames = max_frames
        
        # Create sinusoidal position embeddings
        position = torch.arange(max_frames).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_frames, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add temporal position embeddings to frame tokens."""
        batch_size, num_frames, num_tokens, d_model = x.shape
        pos_emb = self.pe[:num_frames, :].unsqueeze(0).unsqueeze(2)
        pos_emb = pos_emb.expand(batch_size, num_frames, num_tokens, d_model)
        return x + pos_emb


class CrossAttentionPooling(nn.Module):
    """Cross-attention pooling to compress visual tokens per frame."""
    
    def __init__(
        self, 
        input_dim: int = 768,
        output_dim: int = 2048, 
        num_queries: int = 64,
        num_heads: int = 8
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_queries = num_queries
        self.num_heads = num_heads
        
        # Learnable query tokens
        self.queries = nn.Parameter(torch.randn(1, num_queries, output_dim))
        
        # Cross-attention layers
        self.q_proj = nn.Linear(output_dim, output_dim)
        self.k_proj = nn.Linear(input_dim, output_dim)
        self.v_proj = nn.Linear(input_dim, output_dim)
        self.out_proj = nn.Linear(output_dim, output_dim)
        
        # Layer normalization
        self.ln = nn.LayerNorm(output_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.queries, mean=0.0, std=0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply cross-attention pooling to compress visual tokens."""
        batch_frames, num_tokens, input_dim = x.shape
        
        # Expand queries to batch
        queries = self.queries.expand(batch_frames, -1, -1)
        
        # Project queries, keys, values
        Q = self.q_proj(queries)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Multi-head attention
        head_dim = self.output_dim // self.num_heads
        Q = Q.view(batch_frames, self.num_queries, self.num_heads, head_dim).transpose(1, 2)
        K = K.view(batch_frames, num_tokens, self.num_heads, head_dim).transpose(1, 2)
        V = V.view(batch_frames, num_tokens, self.num_heads, head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_frames, self.num_queries, self.output_dim)
        
        # Output projection and residual
        output = self.out_proj(attn_output)
        output = self.ln(output + queries)
        
        return output


class TemporalTokenProcessor(nn.Module):
    """Complete temporal processing pipeline."""
    
    def __init__(
        self,
        siglip_dim: int = 768,
        gemma_dim: int = 2048,
        num_queries: int = 64,
        num_heads: int = 8,
        max_frames: int = 32
    ):
        super().__init__()
        self.siglip_dim = siglip_dim
        self.gemma_dim = gemma_dim
        self.num_queries = num_queries
        
        self.pooling = CrossAttentionPooling(
            input_dim=siglip_dim,
            output_dim=gemma_dim,
            num_queries=num_queries,
            num_heads=num_heads
        )
        
        self.temporal_pos_emb = TemporalPositionEmbedding(
            d_model=gemma_dim,
            max_frames=max_frames
        )
    
    def forward(self, visual_tokens: torch.Tensor, num_frames: int) -> torch.Tensor:
        """Process visual tokens with temporal information."""
        batch_frames, num_tokens, _ = visual_tokens.shape
        batch_size = batch_frames // num_frames
        
        # Apply cross-attention pooling
        pooled_tokens = self.pooling(visual_tokens)
        
        # Reshape to separate batch and frames
        pooled_tokens = pooled_tokens.view(batch_size, num_frames, self.num_queries, self.gemma_dim)
        
        # Add temporal position embeddings
        temporal_tokens = self.temporal_pos_emb(pooled_tokens)
        
        # Flatten frames and tokens for Gemma input
        output_tokens = temporal_tokens.view(batch_size, num_frames * self.num_queries, self.gemma_dim)
        
        return output_tokens


# =============================================================================
# DATASET
# =============================================================================

class DukeTemporalVQADataset(Dataset):
    """Dataset for Duke temporal video VQA with pre-extracted I-frames."""
    
    def __init__(
        self,
        qa_json_path: Path,
        iframes_dir: Path,
        processor,
        num_frames: int = 16,
        split: str = 'train',
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42
    ):
        self.qa_json_path = qa_json_path
        self.iframes_dir = iframes_dir
        self.processor = processor
        self.num_frames = num_frames
        self.split = split
        
        # Load Q&A pairs
        with open(self.qa_json_path, 'r') as f:
            data = json.load(f)
        
        self.qa_pairs = data['qa_pairs']
        
        # Filter by split
        self.qa_pairs = self._create_split(
            self.qa_pairs, split, train_ratio, val_ratio, seed
        )
        
        print(f"Loaded {len(self.qa_pairs)} {split} Q&A pairs")
    
    def _create_split(
        self, 
        qa_pairs: List[Dict], 
        split: str, 
        train_ratio: float, 
        val_ratio: float,
        seed: int
    ) -> List[Dict]:
        """Split dataset by video IDs."""
        video_ids = sorted(set(qa['video_id'] for qa in qa_pairs))
        
        rng = np.random.RandomState(seed)
        rng.shuffle(video_ids)
        
        n_videos = len(video_ids)
        n_train = int(n_videos * train_ratio)
        n_val = int(n_videos * val_ratio)
        
        if split == 'train':
            selected_videos = set(video_ids[:n_train])
        elif split == 'val':
            selected_videos = set(video_ids[n_train:n_train + n_val])
        elif split == 'test':
            selected_videos = set(video_ids[n_train + n_val:])
        else:
            raise ValueError(f"Invalid split: {split}")
        
        return [qa for qa in qa_pairs if qa['video_id'] in selected_videos]
    
    def __len__(self) -> int:
        return len(self.qa_pairs)
    
    def _load_iframes(self, video_id: str) -> List[Image.Image]:
        """Load I-frames for a video and sample uniformly."""
        video_iframe_dir = self.iframes_dir / video_id
        
        if not video_iframe_dir.exists():
            raise FileNotFoundError(f"I-frames directory not found: {video_iframe_dir}")
        
        iframe_files = sorted(
            video_iframe_dir.glob('iframe_*.png'),
            key=lambda x: int(x.stem.split('_')[1])
        )
        
        if len(iframe_files) == 0:
            raise FileNotFoundError(f"No I-frames found in {video_iframe_dir}")
        
        # Sample frames uniformly
        if len(iframe_files) <= self.num_frames:
            selected_files = iframe_files
            while len(selected_files) < self.num_frames:
                selected_files.append(iframe_files[-1])
        else:
            indices = np.linspace(0, len(iframe_files) - 1, self.num_frames).astype(int)
            selected_files = [iframe_files[i] for i in indices]
        
        images = [Image.open(f).convert('RGB') for f in selected_files]
        return images
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single Q&A sample with video frames."""
        qa = self.qa_pairs[idx]
        
        # Load video frames
        video_id = qa['video_id']
        frames = self._load_iframes(video_id)
        
        question = qa['question']
        answer = qa['answer']
        
        # Process all frames with question to get pixel values
        # Don't use truncation/max_length with images to avoid token mismatch
        processed_frames = []
        for frame in frames:
            processed = self.processor(
                images=frame,
                text=question,
                return_tensors="pt"
            )
            processed_frames.append(processed['pixel_values'].squeeze(0))
        
        pixel_values = torch.stack(processed_frames, dim=0)
        
        # Get text tokens from first frame processing (all frames produce same tokens)
        first_processed = self.processor(
            images=frames[0],
            text=question,
            return_tensors="pt"
        )
        input_ids = first_processed['input_ids'].squeeze(0)
        attention_mask = first_processed['attention_mask'].squeeze(0)
        
        # Tokenize answer using tokenizer directly (no image needed for labels)
        answer_tokens = self.processor.tokenizer(
            answer,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=64  # Shorter for answers
        )
        labels = answer_tokens['input_ids'].squeeze(0)
        
        return {
            'video_id': video_id,
            'question': question,
            'answer': answer,
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'question_type': qa['question_type'],
            'temporal_category': qa.get('temporal_category', None),
            'ground_truth_value': qa['ground_truth_value']
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for temporal video VQA with dynamic padding."""
    # Stack pixel values (all same size)
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    
    # Pad input_ids and attention_mask to max length in batch
    max_input_len = max(item['input_ids'].size(0) for item in batch)
    max_label_len = max(item['labels'].size(0) for item in batch)
    
    # Pad input sequences
    input_ids_list = []
    attention_mask_list = []
    for item in batch:
        input_len = item['input_ids'].size(0)
        padding_len = max_input_len - input_len
        
        # Pad with 0 for input_ids (pad token)
        padded_input_ids = torch.nn.functional.pad(
            item['input_ids'], (0, padding_len), value=0
        )
        input_ids_list.append(padded_input_ids)
        
        # Pad with 0 for attention_mask
        padded_attention = torch.nn.functional.pad(
            item['attention_mask'], (0, padding_len), value=0
        )
        attention_mask_list.append(padded_attention)
    
    input_ids = torch.stack(input_ids_list)
    attention_mask = torch.stack(attention_mask_list)
    
    # Pad labels (pad with -100 for loss calculation)
    labels_list = []
    for item in batch:
        label_len = item['labels'].size(0)
        padding_len = max_label_len - label_len
        padded_labels = torch.nn.functional.pad(
            item['labels'], (0, padding_len), value=-100
        )
        labels_list.append(padded_labels)
    
    labels = torch.stack(labels_list)
    
    return {
        'video_ids': [item['video_id'] for item in batch],
        'questions': [item['question'] for item in batch],
        'answers': [item['answer'] for item in batch],
        'pixel_values': pixel_values,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'question_types': [item['question_type'] for item in batch],
        'temporal_categories': [item['temporal_category'] for item in batch],
        'ground_truth_values': [item['ground_truth_value'] for item in batch]
    }


# =============================================================================
# MODEL
# =============================================================================

class TemporalPaliGemma(nn.Module):
    """Temporal PaliGemma for video VQA."""
    
    def __init__(
        self,
        model_name: str = "google/paligemma-3b-pt-224",
        num_frames: int = 16,
        num_queries: int = 64,
        lora_rank: int = 8,
        lora_alpha: int = 16
    ):
        super().__init__()
        
        self.num_frames = num_frames
        self.num_queries = num_queries
        
        print(f"Loading {model_name}...")
        self.base_model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        
        # Freeze vision encoder
        print("Freezing SigLIP vision encoder...")
        for param in self.base_model.vision_tower.parameters():
            param.requires_grad = False
        
        # Get dimensions
        self.siglip_dim = self.base_model.config.vision_config.hidden_size
        self.gemma_dim = self.base_model.config.text_config.hidden_size
        
        # Initialize temporal processor
        print("Initializing temporal token processor...")
        self.temporal_processor = TemporalTokenProcessor(
            siglip_dim=self.siglip_dim,
            gemma_dim=self.gemma_dim,
            num_queries=num_queries,
            num_heads=8,
            max_frames=32
        )
        
        # Move temporal processor to same device and dtype as base model
        # This is critical to avoid dtype mismatches
        self.temporal_processor = self.temporal_processor.to(
            device=self.base_model.device,
            dtype=torch.bfloat16
        )
        
        # LoRA configuration
        # Use regex pattern to match all q_proj and v_proj in the language model
        # This is more robust and works with PaliGemma's architecture
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],  # Apply to all attention layers
            task_type=TaskType.CAUSAL_LM
        )
        
        # Apply LoRA configuration
        print("Applying LoRA adapters...")
        self.base_model = get_peft_model(self.base_model, lora_config)
        
        # After PEFT wrapping, we need to access the original model
        # Store a reference to the actual language model for easier access
        if hasattr(self.base_model, 'base_model'):
            # PEFT wraps the model, access through base_model.model
            self.language_model = self.base_model.base_model.model.language_model
        else:
            # Fallback
            self.language_model = self.base_model.language_model
        
        self._print_parameter_summary()
    
    def _print_parameter_summary(self):
        """Print parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print("\n" + "=" * 70)
        print("MODEL PARAMETER SUMMARY")
        print("=" * 70)
        print(f"Total parameters:     {total_params / 1e6:>8.2f}M")
        print(f"Trainable parameters: {trainable_params / 1e6:>8.2f}M")
        print(f"Trainable ratio:      {trainable_params / total_params * 100:>8.2f}%")
        print("=" * 70 + "\n")
    
    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None
    ) -> Dict:
        """Forward pass for temporal video VQA."""
        batch_size, num_frames, c, h, w = pixel_values.shape
        
        # Process all frames through SigLIP
        frames_flat = pixel_values.view(batch_size * num_frames, c, h, w)
        vision_outputs = self.base_model.vision_tower(frames_flat)
        visual_tokens = vision_outputs.last_hidden_state
        
        # Apply temporal processing
        temporal_tokens = self.temporal_processor(visual_tokens, num_frames)
        
        # Prepare inputs for Gemma
        text_embeds = self.language_model.get_input_embeddings()(input_ids)
        inputs_embeds = torch.cat([temporal_tokens, text_embeds], dim=1)
        
        # Extend attention mask
        visual_attention_mask = torch.ones(
            batch_size, temporal_tokens.shape[1],
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )
        extended_attention_mask = torch.cat([visual_attention_mask, attention_mask], dim=1)
        
        # Prepare labels
        if labels is not None:
            visual_labels = torch.full(
                (batch_size, temporal_tokens.shape[1]),
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device
            )
            extended_labels = torch.cat([visual_labels, labels], dim=1)
        else:
            extended_labels = None
        
        # Forward through Gemma base model (without LM head)
        model_outputs = self.language_model.model(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_attention_mask,
            return_dict=True
        )
        
        # Get hidden states and compute logits
        hidden_states = model_outputs.last_hidden_state
        logits = self.language_model.lm_head(hidden_states)
        
        # Manually compute loss if labels are provided
        loss = None
        if labels is not None:
            # Shift logits and labels for causal language modeling
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = extended_labels[..., 1:].contiguous()
            
            # Compute cross entropy loss
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        
        return {'loss': loss, 'logits': logits}
    
    def generate(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 50
    ) -> torch.Tensor:
        """Generate answers for video questions."""
        batch_size, num_frames, c, h, w = pixel_values.shape
        
        frames_flat = pixel_values.view(batch_size * num_frames, c, h, w)
        vision_outputs = self.base_model.vision_tower(frames_flat)
        visual_tokens = vision_outputs.last_hidden_state
        
        temporal_tokens = self.temporal_processor(visual_tokens, num_frames)
        
        text_embeds = self.language_model.get_input_embeddings()(input_ids)
        inputs_embeds = torch.cat([temporal_tokens, text_embeds], dim=1)
        
        visual_attention_mask = torch.ones(
            batch_size, temporal_tokens.shape[1],
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )
        extended_attention_mask = torch.cat([visual_attention_mask, attention_mask], dim=1)
        
        outputs = self.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
        
        return outputs


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_epoch(
    model: TemporalPaliGemma,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(progress_bar):
        pixel_values = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs['loss']
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        avg_loss = total_loss / (batch_idx + 1)
        
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{avg_loss:.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}'
        })
    
    return total_loss / len(dataloader)


def evaluate(
    model: TemporalPaliGemma,
    dataloader: DataLoader,
    processor,
    device: torch.device
) -> Dict:
    """Evaluate model and compute metrics."""
    model.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    temporal_correct = 0
    temporal_total = 0
    static_correct = 0
    static_total = 0
    category_stats = {}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            total_loss += outputs['loss'].item()
            
            generated_ids = model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=50
            )
            
            # Decode using tokenizer directly
            predictions = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            ground_truth = batch['answers']
            
            for pred, gt, q_type, category in zip(
                predictions, ground_truth, 
                batch['question_types'],
                batch['temporal_categories']
            ):
                is_correct = pred.strip().lower() == gt.strip().lower()
                
                if is_correct:
                    correct += 1
                total += 1
                
                if q_type == 'temporal':
                    if is_correct:
                        temporal_correct += 1
                    temporal_total += 1
                    
                    if category not in category_stats:
                        category_stats[category] = {'correct': 0, 'total': 0}
                    category_stats[category]['total'] += 1
                    if is_correct:
                        category_stats[category]['correct'] += 1
                
                elif q_type == 'static':
                    if is_correct:
                        static_correct += 1
                    static_total += 1
    
    results = {
        'loss': total_loss / len(dataloader),
        'accuracy': correct / total if total > 0 else 0.0,
        'temporal_accuracy': temporal_correct / temporal_total if temporal_total > 0 else 0.0,
        'static_accuracy': static_correct / static_total if static_total > 0 else 0.0,
        'per_category': {
            cat: stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
            for cat, stats in category_stats.items()
        }
    }
    
    return results


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def main():
    """Main training function."""
    
    print("=" * 70)
    print("TEMPORAL PALIGEMMA TRAINING")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  QA JSON: {QA_JSON}")
    print(f"  I-frames: {IFRAMES_DIR}")
    print(f"  Num frames: {NUM_FRAMES}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 70 + "\n")
    
    # Check data exists
    if not QA_JSON.exists():
        raise FileNotFoundError(f"QA JSON not found: {QA_JSON}")
    if not IFRAMES_DIR.exists():
        raise FileNotFoundError(f"I-frames directory not found: {IFRAMES_DIR}")
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB\n")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load processor
    print("Loading processor...")
    processor = PaliGemmaProcessor.from_pretrained(MODEL_NAME)
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = DukeTemporalVQADataset(
        qa_json_path=QA_JSON,
        iframes_dir=IFRAMES_DIR,
        processor=processor,
        num_frames=NUM_FRAMES,
        split='train'
    )
    
    val_dataset = DukeTemporalVQADataset(
        qa_json_path=QA_JSON,
        iframes_dir=IFRAMES_DIR,
        processor=processor,
        num_frames=NUM_FRAMES,
        split='val'
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )
    
    # Initialize model
    print("\nInitializing model...")
    model = TemporalPaliGemma(
        model_name=MODEL_NAME,
        num_frames=NUM_FRAMES,
        num_queries=NUM_QUERIES,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA
    )
    # Model already on correct device from device_map="auto"
    # Just ensure temporal processor is on the right device and dtype
    if hasattr(model, 'temporal_processor'):
        model.temporal_processor = model.temporal_processor.to(
            device=device,
            dtype=torch.bfloat16
        )
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE
    )
    
    # Setup scheduler
    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Training loop
    print("\nStarting training...")
    print("=" * 70)
    
    best_val_acc = 0.0
    training_history = []
    
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        print("-" * 70)
        
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, device, epoch
        )
        
        print("\nValidation...")
        val_results = evaluate(model, val_loader, processor, device)
        
        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_results['loss']:.4f}")
        print(f"  Val Accuracy: {val_results['accuracy']:.2%}")
        print(f"  Val Temporal Accuracy: {val_results['temporal_accuracy']:.2%}")
        if val_results['static_accuracy'] > 0:
            print(f"  Val Static Accuracy: {val_results['static_accuracy']:.2%}")
        
        print(f"\n  Per-category accuracies:")
        for category, acc in val_results['per_category'].items():
            print(f"    {category}: {acc:.2%}")
        
        if val_results['accuracy'] > best_val_acc:
            best_val_acc = val_results['accuracy']
            checkpoint_path = OUTPUT_DIR / 'best_model.pt'
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_results['accuracy'],
                'val_results': val_results
            }, checkpoint_path)
            
            print(f"\n✅ Saved best model (accuracy: {best_val_acc:.2%})")
        
        training_history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_results['loss'],
            'val_accuracy': val_results['accuracy'],
            'val_temporal_accuracy': val_results['temporal_accuracy'],
            'val_static_accuracy': val_results['static_accuracy'],
            'per_category': val_results['per_category']
        })
    
    # Save training history
    history_path = OUTPUT_DIR / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print(f"Best validation accuracy: {best_val_acc:.2%}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()

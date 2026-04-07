#!/usr/bin/env python3
"""
PyTorch Dataset for Temporal Florence-2 Video-Level VQA
Loads I-frames and Q&A pairs for training/validation.
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class TemporalFlorence2Dataset(Dataset):
    """
    Dataset for temporal video-level VQA using Florence-2.
    
    Loads extracted I-frames and performs uniform sampling for temporal modeling.
    """
    
    def __init__(
        self,
        qa_json_path: str,
        iframes_dir: str,
        processor,
        num_frames: int = 16,
        split: str = 'train',
        train_ratio: float = 0.8,
        random_seed: int = 42,
        question_types: Optional[List[str]] = None
    ):
        """
        Args:
            qa_json_path: Path to JSON file containing Q&A pairs
            iframes_dir: Directory containing extracted I-frames (organized by video_id)
            processor: Florence-2 processor for image preprocessing
            num_frames: Number of frames to sample per video
            split: 'train' or 'val'
            train_ratio: Ratio of videos for training (rest for validation)
            random_seed: Random seed for train/val split
            question_types: Optional list to filter questions by type (e.g., ['temporal'])
        """
        self.iframes_dir = Path(iframes_dir)
        self.processor = processor
        self.num_frames = num_frames
        self.split = split
        
        # Load Q&A pairs
        with open(qa_json_path, 'r') as f:
            data = json.load(f)
        
        all_qa_pairs = data['qa_pairs']
        
        # Filter by question type if specified
        if question_types:
            all_qa_pairs = [
                qa for qa in all_qa_pairs 
                if qa['question_type'] in question_types
            ]
        
        # Split into train/val by video_id
        video_ids = sorted(list(set([qa['video_id'] for qa in all_qa_pairs])))
        random.seed(random_seed)
        random.shuffle(video_ids)
        
        split_idx = int(len(video_ids) * train_ratio)
        train_video_ids = set(video_ids[:split_idx])
        val_video_ids = set(video_ids[split_idx:])
        
        if split == 'train':
            self.qa_pairs = [qa for qa in all_qa_pairs if qa['video_id'] in train_video_ids]
        else:
            self.qa_pairs = [qa for qa in all_qa_pairs if qa['video_id'] in val_video_ids]
        
        print(f"{split.upper()} split: {len(self.qa_pairs)} Q&A pairs from {len(train_video_ids if split == 'train' else val_video_ids)} videos")
    
    def __len__(self) -> int:
        return len(self.qa_pairs)
    
    def load_video_frames(self, video_id: str) -> List[Image.Image]:
        """
        Load all I-frames for a video.
        
        Args:
            video_id: Video identifier (e.g., '0104')
        
        Returns:
            List of PIL Images
        """
        video_dir = self.iframes_dir / video_id
        
        if not video_dir.exists():
            raise FileNotFoundError(f"Video directory not found: {video_dir}")
        
        # Get all iframe files sorted by number
        iframe_files = sorted(
            video_dir.glob('iframe_*.png'),
            key=lambda x: int(x.stem.split('_')[1])
        )
        
        if len(iframe_files) == 0:
            raise ValueError(f"No I-frames found for video {video_id}")
        
        # Load images
        frames = []
        for iframe_path in iframe_files:
            try:
                img = Image.open(iframe_path).convert('RGB')
                frames.append(img)
            except Exception as e:
                print(f"Warning: Failed to load {iframe_path}: {e}")
                continue
        
        return frames
    
    def sample_frames_uniform(self, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Uniformly sample N frames from the video.
        
        Strategy: Divide video into N equal segments, sample one frame from each.
        
        Args:
            frames: List of all frames in video
        
        Returns:
            List of N uniformly sampled frames
        """
        num_available = len(frames)
        
        if num_available <= self.num_frames:
            # If fewer frames than needed, repeat last frame
            sampled = frames + [frames[-1]] * (self.num_frames - num_available)
        else:
            # Uniform sampling
            indices = np.linspace(0, num_available - 1, self.num_frames, dtype=int)
            sampled = [frames[i] for i in indices]
        
        return sampled
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single Q&A sample with corresponding video frames.
        
        Returns:
            Dictionary containing:
                - pixel_values: Tensor of shape (num_frames, 3, H, W)
                - input_ids: Tokenized question
                - labels: Tokenized answer
                - metadata: Original Q&A information
        """
        qa_pair = self.qa_pairs[idx]
        
        video_id = qa_pair['video_id']
        question = qa_pair['question']
        answer = qa_pair['answer']
        
        # Load and sample frames
        try:
            all_frames = self.load_video_frames(video_id)
            sampled_frames = self.sample_frames_uniform(all_frames)
        except Exception as e:
            print(f"Error loading frames for {video_id}: {e}")
            # Return a dummy sample to avoid crashing training
            sampled_frames = [Image.new('RGB', (480, 480), (0, 0, 0))] * self.num_frames
        
        # Process frames with Florence-2 processor
        # Note: We'll process each frame independently, then aggregate later
        pixel_values_list = []
        
        for frame in sampled_frames:
            # Florence-2 expects task prefix + question
            prompt = f"<VQA>{question}"
            
            # Process single frame
            inputs = self.processor(
                images=frame,
                text=prompt,
                return_tensors="pt"
            )
            
            pixel_values_list.append(inputs['pixel_values'].squeeze(0))
        
        # Stack frames: (num_frames, 3, H, W)
        pixel_values = torch.stack(pixel_values_list, dim=0)
        
        # Tokenize question (input)
        question_text = f"<VQA>{question}"
        question_inputs = self.processor.tokenizer(
            question_text,
            return_tensors="pt",
            padding="max_length",
            max_length=128,
            truncation=True
        )
        
        # Tokenize answer (target)
        answer_inputs = self.processor.tokenizer(
            answer,
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True
        )
        
        return {
            'pixel_values': pixel_values,  # (num_frames, 3, H, W)
            'input_ids': question_inputs['input_ids'].squeeze(0),
            'attention_mask': question_inputs['attention_mask'].squeeze(0),
            'labels': answer_inputs['input_ids'].squeeze(0),
            'metadata': {
                'video_id': video_id,
                'question': question,
                'answer': answer,
                'question_type': qa_pair['question_type'],
                'temporal_category': qa_pair.get('temporal_category', None),
                'num_frames_available': len(all_frames) if 'all_frames' in locals() else 0
            }
        }


class TemporalFlorence2Collator:
    """
    Custom collator for batching temporal video data.
    """
    
    def __init__(self, processor):
        self.processor = processor
    
    def __call__(self, batch: List[Dict]) -> Dict:
        """
        Collate batch of samples.
        
        Args:
            batch: List of samples from dataset
        
        Returns:
            Batched tensors
        """
        pixel_values = torch.stack([item['pixel_values'] for item in batch])
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        labels = torch.stack([item['labels'] for item in batch])
        
        # Replace padding token id with -100 for labels (ignore in loss)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        return {
            'pixel_values': pixel_values,  # (batch, num_frames, 3, H, W)
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'metadata': [item['metadata'] for item in batch]
        }


def create_dataloaders(
    qa_json_path: str,
    iframes_dir: str,
    processor,
    batch_size: int = 2,
    num_frames: int = 16,
    num_workers: int = 4,
    train_ratio: float = 0.8,
    random_seed: int = 42
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train and validation dataloaders.
    
    Returns:
        Tuple of (train_dataloader, val_dataloader)
    """
    # Create datasets
    train_dataset = TemporalFlorence2Dataset(
        qa_json_path=qa_json_path,
        iframes_dir=iframes_dir,
        processor=processor,
        num_frames=num_frames,
        split='train',
        train_ratio=train_ratio,
        random_seed=random_seed,
        question_types=['temporal']  # Only temporal questions for video-level VQA
    )
    
    val_dataset = TemporalFlorence2Dataset(
        qa_json_path=qa_json_path,
        iframes_dir=iframes_dir,
        processor=processor,
        num_frames=num_frames,
        split='val',
        train_ratio=train_ratio,
        random_seed=random_seed,
        question_types=['temporal']
    )
    
    # Create collator
    collator = TemporalFlorence2Collator(processor)
    
    # Create dataloaders
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True
    )
    
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True
    )
    
    return train_dataloader, val_dataloader


if __name__ == "__main__":
    """Test dataset loading."""
    from transformers import AutoProcessor
    
    # Test configuration
    qa_json = "/home/xingdi/temporal_florence2/data/qa_pairs/temporal_qa.json"
    iframes_dir = "/home/xingdi/temporal_florence2/data/iframes"
    
    # Load processor (CRITICAL: trust_remote_code=True is required for Florence-2)
    processor = AutoProcessor.from_pretrained(
        "microsoft/Florence-2-base",
        trust_remote_code=True
    )
    
    # Create dataset
    dataset = TemporalFlorence2Dataset(
        qa_json_path=qa_json,
        iframes_dir=iframes_dir,
        processor=processor,
        num_frames=16,
        split='train'
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test single sample
    sample = dataset[0]
    print(f"\nSample shapes:")
    print(f"  pixel_values: {sample['pixel_values'].shape}")
    print(f"  input_ids: {sample['input_ids'].shape}")
    print(f"  labels: {sample['labels'].shape}")
    print(f"\nMetadata:")
    print(f"  video_id: {sample['metadata']['video_id']}")
    print(f"  question: {sample['metadata']['question']}")
    print(f"  answer: {sample['metadata']['answer']}")
    print(f"  frames available: {sample['metadata']['num_frames_available']}")

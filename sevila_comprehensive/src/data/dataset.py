"""
Duke Laryngoscopy Dataset for Video Question Answering
========================================================

Handles data loading with proper train/val/test splits at VIDEO LEVEL
to avoid data leakage (same video cannot appear in multiple splits).

Dataset Statistics:
- 132 videos total
- 924 QA pairs across 14 clinical attributes
- Split: 92 train / 20 val / 20 test videos
- Multiple QA pairs per video

Author: Mark
Date: January 2026
"""

import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import random

from frame_extraction import get_frame_extractor


class DukeVideoQADataset(Dataset):
    """
    Duke Laryngoscopy Video Question Answering Dataset
    
    Features:
    - Video-level splits (no data leakage)
    - Multiple frame extraction strategies
    - 14 clinical attributes
    - Semantic similarity metrics support
    """
    
    def __init__(
        self,
        data_root: str,
        qa_json_path: str,
        labels_csv_path: str,
        split: str = 'train',
        frame_strategy: str = 'uniform',
        num_frames: int = 32,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42
    ):
        """
        Args:
            data_root: Root directory containing raw_videos/
            qa_json_path: Path to temporal_qa.json
            labels_csv_path: Path to duke_labels_full.csv
            split: One of ['train', 'val', 'test']
            frame_strategy: One of ['uniform', 'iframe', 'adaptive', 'maxdensity']
            num_frames: Number of frames to extract (32 for uniform/adaptive, 64 for maxdensity)
            train_ratio: Proportion of videos for training
            val_ratio: Proportion of videos for validation
            test_ratio: Proportion of videos for test
            random_seed: Random seed for reproducible splits
        """
        self.data_root = Path(data_root)
        self.split = split
        self.frame_strategy = frame_strategy
        self.num_frames = num_frames
        self.random_seed = random_seed
        
        # Load QA pairs and labels
        with open(qa_json_path, 'r') as f:
            data = json.load(f)
            self.qa_pairs = data['qa_pairs']
        
        self.labels_df = pd.read_csv(labels_csv_path)
        
        # 14 clinical attributes
        self.attributes = [
            'vocal_fold_immobile', 'glottic_insufficiency', 'blood',
            'vocal_granulomas', 'subglottic_mass', 'arytenoid',
            'hyoid_bone', 'secretions', 'laryngomalacia',
            'supraglottic mass', 'leukoplakia', 'supraglottic edema',
            'paresis', 'other abnormalities'
        ]
        
        # Get all unique video IDs
        all_video_ids = sorted(list(set([qa['video_id'] for qa in self.qa_pairs])))
        
        # Create video-level splits
        self.train_videos, self.val_videos, self.test_videos = self._create_video_splits(
            all_video_ids, train_ratio, val_ratio, test_ratio, random_seed
        )
        
        # Filter QA pairs for current split
        if split == 'train':
            self.video_ids = self.train_videos
        elif split == 'val':
            self.video_ids = self.val_videos
        elif split == 'test':
            self.video_ids = self.test_videos
        else:
            raise ValueError(f"Unknown split: {split}")
        
        self.samples = [qa for qa in self.qa_pairs if qa['video_id'] in self.video_ids]
        
        # Initialize frame extractor
        self.frame_extractor = get_frame_extractor(frame_strategy)
        
        print(f"\nDuke {split.upper()} Dataset Initialized")
        print(f"=" * 60)
        print(f"Videos: {len(self.video_ids)}")
        print(f"QA pairs: {len(self.samples)}")
        print(f"Frame strategy: {frame_strategy} ({num_frames} frames)")
        print(f"=" * 60)
    
    def _create_video_splits(
        self,
        video_ids: List[str],
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        random_seed: int
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Create video-level train/val/test splits
        
        Returns:
            train_videos, val_videos, test_videos
        """
        # Ensure ratios sum to 1.0
        total = train_ratio + val_ratio + test_ratio
        assert abs(total - 1.0) < 1e-6, f"Ratios must sum to 1.0, got {total}"
        
        # Shuffle with fixed seed for reproducibility
        random.seed(random_seed)
        shuffled_ids = video_ids.copy()
        random.shuffle(shuffled_ids)
        
        # Calculate split indices
        n_videos = len(shuffled_ids)
        n_train = int(n_videos * train_ratio)
        n_val = int(n_videos * val_ratio)
        
        train_videos = shuffled_ids[:n_train]
        val_videos = shuffled_ids[n_train:n_train + n_val]
        test_videos = shuffled_ids[n_train + n_val:]
        
        print(f"\nVideo-Level Data Splits (seed={random_seed})")
        print(f"-" * 60)
        print(f"Train: {len(train_videos)} videos ({len(train_videos)/n_videos*100:.1f}%)")
        print(f"Val:   {len(val_videos)} videos ({len(val_videos)/n_videos*100:.1f}%)")
        print(f"Test:  {len(test_videos)} videos ({len(test_videos)/n_videos*100:.1f}%)")
        print(f"-" * 60)
        
        return train_videos, val_videos, test_videos
    
    def __len__(self) -> int:
        """Return number of QA pairs in this split"""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single QA sample
        
        Returns:
            sample: {
                'video_id': str,
                'frames': (T, H, W, 3) tensor in [0, 1],
                'question': str,
                'answer': str,
                'answer_short': str,
                'attribute': str,
                'attribute_value': int,
                'metadata': dict
            }
        """
        qa_pair = self.samples[idx]
        
        # Load video frames
        video_path = self.data_root / "raw_videos" / f"{qa_pair['video_id']}.mp4"
        
        try:
            frames = self.frame_extractor.extract(str(video_path), num_frames=self.num_frames)
        except Exception as e:
            print(f"Warning: Failed to load {video_path}: {e}")
            # Return dummy frames on error
            frames = np.zeros((self.num_frames, 224, 224, 3), dtype=np.float32)
        
        # Convert to tensor
        frames = torch.from_numpy(frames)  # (T, H, W, 3)
        
        # Get metadata
        video_label = self.labels_df[
            self.labels_df['File Name'] == f"{qa_pair['video_id']}.mp4"
        ].iloc[0].to_dict() if not self.labels_df.empty else {}
        
        sample = {
            'video_id': qa_pair['video_id'],
            'frames': frames,
            'question': qa_pair['question'],
            'answer': qa_pair['answer'],
            'answer_short': qa_pair.get('answer_short', qa_pair['answer']),
            'attribute': qa_pair['ground_truth_attribute'],
            'attribute_value': qa_pair['ground_truth_value'],
            'question_type': qa_pair.get('question_type', 'temporal'),
            'temporal_category': qa_pair.get('temporal_category', ''),
            'metadata': {
                'grade': video_label.get('Grade', ''),
                'label': video_label.get('Label', -1),
                'disorder': video_label.get('Disorder', ''),
                'remarks': video_label.get('Remarks', ''),
                'paediatric': video_label.get('Paediatric', -1)
            }
        }
        
        return sample
    
    def get_attribute_distribution(self) -> Dict[str, int]:
        """
        Get distribution of clinical attributes in this split
        
        Returns:
            distribution: {attribute: count}
        """
        distribution = {attr: 0 for attr in self.attributes}
        
        for sample in self.samples:
            attr = sample['ground_truth_attribute']
            if attr in distribution:
                distribution[attr] += 1
        
        return distribution
    
    def get_video_ids(self) -> List[str]:
        """Get list of video IDs in this split"""
        return self.video_ids.copy()


class DukeDataModule:
    """
    Data module for managing train/val/test datasets and data loaders
    """
    
    def __init__(
        self,
        data_root: str,
        qa_json_path: str,
        labels_csv_path: str,
        frame_strategy: str = 'uniform',
        num_frames: int = 32,
        batch_size: int = 4,
        num_workers: int = 4,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42
    ):
        """
        Args:
            data_root: Root directory containing raw_videos/
            qa_json_path: Path to temporal_qa.json
            labels_csv_path: Path to duke_labels_full.csv
            frame_strategy: Frame extraction strategy
            num_frames: Number of frames to extract
            batch_size: Batch size for data loaders
            num_workers: Number of worker processes for data loading
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            random_seed: Random seed
        """
        self.data_root = data_root
        self.qa_json_path = qa_json_path
        self.labels_csv_path = labels_csv_path
        self.frame_strategy = frame_strategy
        self.num_frames = num_frames
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed
    
    def setup(self):
        """Create train/val/test datasets"""
        self.train_dataset = DukeVideoQADataset(
            data_root=self.data_root,
            qa_json_path=self.qa_json_path,
            labels_csv_path=self.labels_csv_path,
            split='train',
            frame_strategy=self.frame_strategy,
            num_frames=self.num_frames,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            random_seed=self.random_seed
        )
        
        self.val_dataset = DukeVideoQADataset(
            data_root=self.data_root,
            qa_json_path=self.qa_json_path,
            labels_csv_path=self.labels_csv_path,
            split='val',
            frame_strategy=self.frame_strategy,
            num_frames=self.num_frames,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            random_seed=self.random_seed
        )
        
        self.test_dataset = DukeVideoQADataset(
            data_root=self.data_root,
            qa_json_path=self.qa_json_path,
            labels_csv_path=self.labels_csv_path,
            split='test',
            frame_strategy=self.frame_strategy,
            num_frames=self.num_frames,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            random_seed=self.random_seed
        )
    
    def train_dataloader(self):
        """Get training data loader"""
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self):
        """Get validation data loader"""
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self):
        """Get test data loader"""
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def print_statistics(self):
        """Print dataset statistics"""
        print("\n" + "=" * 80)
        print("DUKE DATASET STATISTICS")
        print("=" * 80)
        
        for split_name, dataset in [
            ('TRAIN', self.train_dataset),
            ('VAL', self.val_dataset),
            ('TEST', self.test_dataset)
        ]:
            print(f"\n{split_name} SET:")
            print(f"  Videos: {len(dataset.get_video_ids())}")
            print(f"  QA pairs: {len(dataset)}")
            
            dist = dataset.get_attribute_distribution()
            print(f"  Attribute distribution:")
            for attr, count in sorted(dist.items(), key=lambda x: x[1], reverse=True):
                if count > 0:
                    print(f"    {attr}: {count}")
        
        print("\n" + "=" * 80)


# Example usage and testing
if __name__ == "__main__":
    print("Duke Video QA Dataset - Test Script")
    print("=" * 80)
    
    # Configuration
    data_root = "/mnt/markwen/sevila_comprehensive/data"
    qa_json = f"{data_root}/qa_pairs/temporal_qa.json"
    labels_csv = f"{data_root}/metadata/duke_labels_full.csv"
    
    # Create data module
    data_module = DukeDataModule(
        data_root=data_root,
        qa_json_path=qa_json,
        labels_csv_path=labels_csv,
        frame_strategy='uniform',
        num_frames=32,
        batch_size=4,
        num_workers=0,  # Set to 0 for testing
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42
    )
    
    # Setup datasets
    data_module.setup()
    
    # Print statistics
    data_module.print_statistics()
    
    # Test loading a single sample
    print("\nTesting single sample loading...")
    sample = data_module.train_dataset[0]
    
    print(f"\nSample keys: {list(sample.keys())}")
    print(f"Video ID: {sample['video_id']}")
    print(f"Frames shape: {sample['frames'].shape}")
    print(f"Frames dtype: {sample['frames'].dtype}")
    print(f"Frames range: [{sample['frames'].min():.3f}, {sample['frames'].max():.3f}]")
    print(f"Question: {sample['question']}")
    print(f"Answer: {sample['answer']}")
    print(f"Attribute: {sample['attribute']} = {sample['attribute_value']}")
    
    print("\n✅ Dataset test completed successfully!")

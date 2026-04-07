#!/usr/bin/env python3
"""
Verification script for Temporal LV-GPT setup
Runs quick checks to ensure everything is configured correctly before training
"""

import os
import json
import torch
import sys
from pathlib import Path

def check_dependencies():
    """Check if all required packages are installed"""
    print("Checking dependencies...")
    required = {
        'torch': 'PyTorch',
        'transformers': 'Hugging Face Transformers',
        'timm': 'PyTorch Image Models',
        'PIL': 'Pillow',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'scikit-learn',
        'tqdm': 'tqdm'
    }
    
    missing = []
    for package, name in required.items():
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - MISSING")
            missing.append(name)
    
    if missing:
        print(f"\nError: Missing packages: {', '.join(missing)}")
        print("Install with: pip install --break-system-packages torch transformers timm pillow numpy pandas scikit-learn tqdm")
        return False
    return True

def check_gpu():
    """Check GPU availability"""
    print("\nChecking GPU...")
    if not torch.cuda.is_available():
        print("  ✗ CUDA not available")
        return False
    
    print(f"  ✓ CUDA available")
    print(f"  ✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"  ✓ Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    return True

def check_data_structure():
    """Check if data files exist and are valid"""
    print("\nChecking data structure...")
    
    base_path = Path("/home/XINGDI/temporal_florence2/data")
    
    # Check iframes directory
    iframes_dir = base_path / "iframes"
    if not iframes_dir.exists():
        print(f"  ✗ I-frames directory not found: {iframes_dir}")
        return False
    
    # Count videos and frames
    video_dirs = [d for d in iframes_dir.iterdir() if d.is_dir()]
    total_frames = sum(len(list(d.glob("*.jpg"))) for d in video_dirs)
    
    print(f"  ✓ I-frames directory found")
    print(f"    Videos: {len(video_dirs)}")
    print(f"    Total frames: {total_frames}")
    
    # Check metadata file
    metadata_file = base_path / "metadata" / "duke_labels_full.csv"
    if not metadata_file.exists():
        print(f"  ✗ Metadata file not found: {metadata_file}")
        return False
    print(f"  ✓ Metadata file found")
    
    # Check QA pairs file
    qa_file = base_path / "qa_pairs" / "temporal_qa.json"
    if not qa_file.exists():
        print(f"  ✗ QA pairs file not found: {qa_file}")
        return False
    
    with open(qa_file, 'r') as f:
        qa_pairs = json.load(f)
    
    print(f"  ✓ QA pairs file found")
    print(f"    Total QA pairs: {len(qa_pairs)}")
    
    # Check splits
    splits = {}
    for item in qa_pairs:
        split = item.get('split', 'unknown')
        splits[split] = splits.get(split, 0) + 1
    
    print(f"    Train: {splits.get('train', 0)}")
    print(f"    Val: {splits.get('val', 0)}")
    print(f"    Test: {splits.get('test', 0)}")
    
    return True

def test_data_loading():
    """Test loading a sample video and question"""
    print("\nTesting data loading...")
    
    try:
        # Load QA pairs
        qa_file = "/home/XINGDI/temporal_florence2/data/qa_pairs/temporal_qa.json"
        with open(qa_file, 'r') as f:
            qa_pairs = json.load(f)
        
        # Get first training sample
        train_sample = next(item for item in qa_pairs if item['split'] == 'train')
        video_id = train_sample['video_id']
        
        print(f"  Test video: {video_id}")
        print(f"  Question: {train_sample['question']}")
        print(f"  Answer: {train_sample['answer']}")
        
        # Check if video frames exist
        video_dir = Path(f"/home/XINGDI/temporal_florence2/data/iframes/{video_id}")
        if not video_dir.exists():
            print(f"  ✗ Video directory not found: {video_dir}")
            return False
        
        frame_files = list(video_dir.glob("*.jpg"))
        print(f"  ✓ Found {len(frame_files)} frames")
        
        # Try loading first frame
        from PIL import Image
        img = Image.open(frame_files[0])
        print(f"  ✓ Successfully loaded frame: {img.size}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error during data loading: {e}")
        return False

def test_model_initialization():
    """Test if model can be initialized"""
    print("\nTesting model initialization...")
    
    try:
        import timm
        from transformers import GPT2Model, GPT2Tokenizer
        
        # Test vision encoder
        print("  Initializing ResNet-50...")
        vision_model = timm.create_model('resnet50', pretrained=False, num_classes=0, global_pool='avg')
        print(f"  ✓ ResNet-50 output dim: {vision_model.num_features}")
        
        # Test GPT-2
        print("  Initializing GPT-2...")
        gpt2 = GPT2Model.from_pretrained('gpt2')
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        print(f"  ✓ GPT-2 initialized")
        
        # Test forward pass with dummy data
        print("  Testing forward pass...")
        dummy_frames = torch.randn(2, 3, 224, 224)  # 2 frames
        dummy_features = vision_model(dummy_frames)  # Should be (2, 2048)
        print(f"  ✓ Vision encoder output shape: {dummy_features.shape}")
        
        # Test tokenizer
        tokens = tokenizer("Test question", return_tensors='pt')
        print(f"  ✓ Tokenizer output shape: {tokens['input_ids'].shape}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error during model initialization: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_output_directories():
    """Check and create output directories"""
    print("\nChecking output directories...")
    
    dirs = [
        "/home/XINGDI/temporal_lvgpt",
        "/home/XINGDI/temporal_lvgpt/checkpoints",
        "/home/XINGDI/temporal_lvgpt/results"
    ]
    
    for dir_path in dirs:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"  ✓ Created: {dir_path}")
        else:
            print(f"  ✓ Exists: {dir_path}")
    
    return True

def main():
    print("=" * 80)
    print("Temporal LV-GPT Setup Verification")
    print("=" * 80)
    
    checks = [
        ("Dependencies", check_dependencies),
        ("GPU", check_gpu),
        ("Data Structure", check_data_structure),
        ("Data Loading", test_data_loading),
        ("Model Initialization", test_model_initialization),
        ("Output Directories", check_output_directories)
    ]
    
    results = {}
    for name, check_func in checks:
        print()
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"  ✗ Unexpected error: {e}")
            results[name] = False
    
    # Summary
    print("\n" + "=" * 80)
    print("Verification Summary")
    print("=" * 80)
    
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8s} {name}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 80)
    if all_passed:
        print("✓ All checks passed! Ready to start training.")
        print("\nTo start training:")
        print("  screen -S lvgpt_training")
        print("  python3 train_temporal_lvgpt.py")
    else:
        print("✗ Some checks failed. Please fix the issues above before training.")
        sys.exit(1)
    print("=" * 80)

if __name__ == "__main__":
    main()

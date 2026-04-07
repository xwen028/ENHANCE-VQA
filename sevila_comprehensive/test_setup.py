"""
Quick Test Script - Verify Setup Before Training
=================================================

Run this script BEFORE starting full training to verify:
1. Data loading works
2. Frame extraction works
3. Model loads correctly
4. Semantic metrics work
5. GPU memory is sufficient

Author: Mark
Date: January 2026
"""

import sys
from pathlib import Path
import torch
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all required packages are installed"""
    print("\n" + "=" * 80)
    print("TEST 1: Checking Imports")
    print("=" * 80)
    
    try:
        import cv2
        print("✅ OpenCV (cv2) installed")
    except ImportError as e:
        print(f"❌ OpenCV not installed: {e}")
        return False
    
    try:
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        print("✅ Transformers (BLIP-2) installed")
    except ImportError as e:
        print(f"❌ Transformers not installed: {e}")
        return False
    
    try:
        import yaml
        print("✅ PyYAML installed")
    except ImportError as e:
        print(f"❌ PyYAML not installed: {e}")
        return False
    
    try:
        from nltk.translate.meteor_score import meteor_score
        print("✅ NLTK (METEOR) installed")
    except ImportError as e:
        print(f"❌ NLTK not installed: {e}")
        return False
    
    try:
        from rouge_score import rouge_scorer
        print("✅ ROUGE-score installed")
    except ImportError as e:
        print(f"❌ ROUGE-score not installed: {e}")
        return False
    
    print("\n✅ All imports successful!")
    return True


def test_gpu():
    """Test GPU availability and memory"""
    print("\n" + "=" * 80)
    print("TEST 2: Checking GPU")
    print("=" * 80)
    
    if not torch.cuda.is_available():
        print("❌ CUDA not available! Training will be very slow on CPU.")
        return False
    
    print(f"✅ CUDA available")
    print(f"   Device: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"   CUDA Version: {torch.version.cuda}")
    
    # Test GPU memory allocation
    try:
        test_tensor = torch.randn(1000, 1000, device='cuda')
        del test_tensor
        torch.cuda.empty_cache()
        print("✅ GPU memory allocation test passed")
    except Exception as e:
        print(f"❌ GPU memory test failed: {e}")
        return False
    
    return True


def test_frame_extraction():
    """Test frame extraction from a sample video"""
    print("\n" + "=" * 80)
    print("TEST 3: Testing Frame Extraction")
    print("=" * 80)
    
    from data.frame_extraction import get_frame_extractor
    
    # Find a sample video
    video_dir = Path("/mnt/markwen/sevila_comprehensive/data/raw_videos")
    
    if not video_dir.exists():
        print(f"❌ Video directory not found: {video_dir}")
        return False
    
    # Get first video
    videos = list(video_dir.glob("*.mp4"))
    if not videos:
        print(f"❌ No videos found in {video_dir}")
        return False
    
    test_video = videos[0]
    print(f"Testing with: {test_video.name}")
    
    # Test uniform sampling
    try:
        extractor = get_frame_extractor('uniform')
        frames = extractor.extract(str(test_video), num_frames=32)
        
        print(f"✅ Frame extraction successful")
        print(f"   Shape: {frames.shape}")
        print(f"   Dtype: {frames.dtype}")
        print(f"   Range: [{frames.min():.3f}, {frames.max():.3f}]")
        
        # Verify format
        assert frames.shape == (32, 224, 224, 3), "Unexpected frame shape"
        assert frames.dtype == np.float32, "Frames should be float32"
        assert 0 <= frames.min() and frames.max() <= 1, "Frames should be in [0, 1]"
        
        print("✅ Frame format validation passed")
        
    except Exception as e:
        print(f"❌ Frame extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def test_dataset():
    """Test dataset loading"""
    print("\n" + "=" * 80)
    print("TEST 4: Testing Dataset Loading")
    print("=" * 80)
    
    from data.dataset import DukeDataModule
    
    try:
        data_module = DukeDataModule(
            data_root="/mnt/markwen/sevila_comprehensive/data",
            qa_json_path="/mnt/markwen/sevila_comprehensive/data/qa_pairs/temporal_qa.json",
            labels_csv_path="/mnt/markwen/sevila_comprehensive/data/metadata/duke_labels_full.csv",
            frame_strategy='uniform',
            num_frames=32,
            batch_size=2,
            num_workers=0,  # Single process for testing
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=42
        )
        
        data_module.setup()
        print("✅ Data module setup successful")
        
        # Test loading a single sample
        sample = data_module.train_dataset[0]
        
        print(f"\nSample Data:")
        print(f"  Video ID: {sample['video_id']}")
        print(f"  Frames shape: {sample['frames'].shape}")
        print(f"  Question: {sample['question']}")
        print(f"  Answer: {sample['answer']}")
        print(f"  Attribute: {sample['attribute']}")
        
        # Verify format
        assert sample['frames'].shape == (32, 224, 224, 3), "Unexpected frame shape"
        assert isinstance(sample['question'], str), "Question should be string"
        assert isinstance(sample['answer'], str), "Answer should be string"
        
        print("\n✅ Dataset loading test passed")
        
    except Exception as e:
        print(f"❌ Dataset test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def test_semantic_metrics():
    """Test semantic metrics computation"""
    print("\n" + "=" * 80)
    print("TEST 5: Testing Semantic Metrics")
    print("=" * 80)
    
    from evaluation.semantic_metrics import SemanticMetrics
    
    try:
        metrics = SemanticMetrics()
        
        # Test single prediction
        pred = "Yes, normal movement"
        truth = "Yes, movement is normal"
        
        result = metrics.compute_all_metrics(pred, truth)
        
        print(f"\nTest prediction: \"{pred}\"")
        print(f"Ground truth: \"{truth}\"")
        print(f"\nMetrics:")
        print(f"  Exact Match: {result['exact_match']:.1%}")
        print(f"  METEOR:      {result['meteor']:.1%}")
        print(f"  ROUGE-L:     {result['rouge_l']:.1%}")
        print(f"  BLEU:        {result['bleu']:.1%}")
        
        # Verify metrics are in valid range
        for metric_name, value in result.items():
            assert 0 <= value <= 1, f"{metric_name} out of range: {value}"
        
        print("\n✅ Semantic metrics test passed")
        
    except Exception as e:
        print(f"❌ Semantic metrics test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def test_model_loading():
    """Test BLIP-2 model loading"""
    print("\n" + "=" * 80)
    print("TEST 6: Testing Model Loading")
    print("=" * 80)
    
    try:
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        
        print("Loading BLIP-2 model (this may take a few minutes)...")
        model_name = "Salesforce/blip2-flan-t5-xl"
        
        model = Blip2ForConditionalGeneration.from_pretrained(model_name)
        processor = Blip2Processor.from_pretrained(model_name)
        
        print("✅ Model and processor loaded successfully")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"   Total parameters: {total_params / 1e9:.2f}B")
        
        # Test moving to GPU
        if torch.cuda.is_available():
            model = model.to('cuda')
            print("✅ Model moved to GPU successfully")
            
            # Check GPU memory usage
            memory_allocated = torch.cuda.memory_allocated() / 1e9
            memory_reserved = torch.cuda.memory_reserved() / 1e9
            print(f"   GPU Memory Allocated: {memory_allocated:.2f} GB")
            print(f"   GPU Memory Reserved:  {memory_reserved:.2f} GB")
            
            # Clean up
            del model
            del processor
            torch.cuda.empty_cache()
            print("✅ GPU memory cleaned up")
        
    except Exception as e:
        print(f"❌ Model loading test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def main():
    """Run all tests"""
    print("\n" + "=" * 100)
    print(" " * 30 + "SEVILA SETUP VERIFICATION")
    print("=" * 100)
    print("\nThis script will verify that your environment is ready for training.")
    print("Tests will check: imports, GPU, data loading, frame extraction, and model loading.")
    print("\nNote: Test 6 (model loading) may take several minutes on first run.")
    
    tests = [
        ("Imports", test_imports),
        ("GPU", test_gpu),
        ("Frame Extraction", test_frame_extraction),
        ("Dataset", test_dataset),
        ("Semantic Metrics", test_semantic_metrics),
        ("Model Loading", test_model_loading),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n❌ Test '{test_name}' crashed with error: {e}")
            import traceback
            traceback.print_exc()
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 100)
    print(" " * 40 + "TEST SUMMARY")
    print("=" * 100)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test_name:.<30} {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 100)
    if all_passed:
        print("🎉 ALL TESTS PASSED! You're ready to start training!")
        print("\nNext steps:")
        print("  1. Review the configuration file: configs/training_config.yaml")
        print("  2. Start training: python train.py")
        print("=" * 100)
        return 0
    else:
        print("⚠️  SOME TESTS FAILED. Please fix the issues above before training.")
        print("=" * 100)
        return 1


if __name__ == "__main__":
    exit(main())

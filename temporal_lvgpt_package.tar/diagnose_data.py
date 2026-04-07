#!/usr/bin/env python3
"""
Diagnostic script to check temporal_lvgpt data setup
Run this to identify issues before training
"""

import os
import json
import sys

print("=" * 80)
print("Temporal LV-GPT Data Diagnostic")
print("=" * 80)

# Check possible paths
possible_base_paths = [
    "/home/xingdi/temporal_florence2",
    "/home/XINGDI/temporal_florence2",
    os.path.expanduser("~/temporal_florence2"),
    "/home/xingdi/LV-GPT_training",
    "/home/XINGDI/LV-GPT_training"
]

print("\n1. Checking for data directories...")
found_base = None
for path in possible_base_paths:
    if os.path.exists(path):
        print(f"  ✓ Found: {path}")
        found_base = path
        break
    else:
        print(f"  ✗ Not found: {path}")

if not found_base:
    print("\n❌ Error: Could not find temporal_florence2 or LV-GPT_training directory!")
    print("\nPlease specify where your data is located:")
    print("  Option 1: Create symlink: ln -s /path/to/your/data ~/temporal_florence2")
    print("  Option 2: Edit Config class in train_temporal_lvgpt.py to use your path")
    sys.exit(1)

print(f"\n✓ Using base path: {found_base}")

# Check subdirectories
print("\n2. Checking subdirectories...")
subdirs = ["data", "data/iframes", "data/metadata", "data/qa_pairs"]
for subdir in subdirs:
    path = os.path.join(found_base, subdir)
    if os.path.exists(path):
        if "iframes" in subdir:
            video_count = len([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))])
            print(f"  ✓ {subdir}: {video_count} video directories")
        else:
            print(f"  ✓ {subdir}")
    else:
        print(f"  ✗ {subdir} - MISSING!")

# Check for QA pairs file
print("\n3. Checking QA pairs file...")
possible_qa_files = [
    os.path.join(found_base, "data/qa_pairs/temporal_qa.json"),
    os.path.join(found_base, "data/qa_pairs/duke_qa_pairs.json"),
    os.path.join(found_base, "temporal_qa.json"),
    os.path.join(found_base, "duke_qa_pairs.json")
]

qa_file = None
for path in possible_qa_files:
    if os.path.exists(path):
        print(f"  ✓ Found QA file: {path}")
        qa_file = path
        break
    else:
        print(f"  ✗ Not found: {path}")

if not qa_file:
    print("\n❌ Error: Could not find QA pairs JSON file!")
    print("\nPlease check if your QA pairs file exists and specify its path.")
    sys.exit(1)

# Check QA file structure
print("\n4. Analyzing QA file structure...")
try:
    with open(qa_file, 'r') as f:
        qa_data = json.load(f)
    
    print(f"  ✓ Successfully loaded JSON")
    print(f"  Type: {type(qa_data)}")
    
    if isinstance(qa_data, dict):
        print(f"  Top-level keys: {list(qa_data.keys())}")
        
        # Check if it's nested structure with 'qa_pairs' key
        if 'qa_pairs' in qa_data:
            print("\n  ✓ Structure: Nested dictionary with 'qa_pairs' key")
            qa_list = qa_data['qa_pairs']
            if isinstance(qa_list, list):
                print(f"    Total QA pairs: {len(qa_list)}")
                if len(qa_list) > 0:
                    sample = qa_list[0]
                    if isinstance(sample, dict):
                        print(f"    Sample keys: {list(sample.keys())}")
                        print(f"\n    Sample item:")
                        print(f"      {json.dumps(sample, indent=6)}")
                        
                        # Check split distribution
                        splits = {}
                        for item in qa_list:
                            if isinstance(item, dict) and 'split' in item:
                                split = item['split']
                                splits[split] = splits.get(split, 0) + 1
                        
                        if splits:
                            print(f"\n    Split distribution:")
                            for split, count in splits.items():
                                print(f"      {split}: {count} samples")
                        else:
                            print(f"\n    ⚠️  No 'split' field found - will auto-generate 70/15/15 split")
        # Check if it's split-based structure
        elif 'train' in qa_data or 'test' in qa_data or 'val' in qa_data:
            print("\n  ✓ Structure: Split-based dictionary")
            for split in ['train', 'val', 'test']:
                if split in qa_data:
                    count = len(qa_data[split]) if isinstance(qa_data[split], list) else 0
                    print(f"    {split}: {count} samples")
                    if count > 0 and isinstance(qa_data[split], list):
                        sample = qa_data[split][0]
                        print(f"      Sample keys: {list(sample.keys()) if isinstance(sample, dict) else 'Not a dict'}")
        else:
            print(f"\n  ⚠️  Structure: Dictionary with {len(qa_data)} keys")
            print(f"      Keys: {list(qa_data.keys())}")
            print(f"      This structure may not be supported!")
            first_key = list(qa_data.keys())[0]
            print(f"    First key: '{first_key}'")
            print(f"    First value type: {type(qa_data[first_key])}")
    
    elif isinstance(qa_data, list):
        print(f"  Total items: {len(qa_data)}")
        if len(qa_data) > 0:
            sample = qa_data[0]
            print(f"  First item type: {type(sample)}")
            if isinstance(sample, dict):
                print(f"  Sample keys: {list(sample.keys())}")
                print(f"\n  Sample item:")
                print(f"    {json.dumps(sample, indent=4)}")
                
                # Check split distribution
                splits = {}
                for item in qa_data:
                    if isinstance(item, dict) and 'split' in item:
                        split = item['split']
                        splits[split] = splits.get(split, 0) + 1
                
                if splits:
                    print(f"\n  Split distribution:")
                    for split, count in splits.items():
                        print(f"    {split}: {count} samples")
                else:
                    print(f"\n  ⚠️  No 'split' field found in items!")
                    print(f"      You may need to add splits to your data")
            else:
                print(f"  ⚠️  First item is not a dictionary!")
                print(f"      Sample: {sample}")
    
except json.JSONDecodeError as e:
    print(f"  ❌ JSON parsing error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"  ❌ Error reading file: {e}")
    sys.exit(1)

# Check metadata file
print("\n5. Checking metadata file...")
metadata_file = os.path.join(found_base, "data/metadata/duke_labels_full.csv")
if os.path.exists(metadata_file):
    print(f"  ✓ Found: {metadata_file}")
    import pandas as pd
    try:
        df = pd.read_csv(metadata_file)
        print(f"    Rows: {len(df)}")
        print(f"    Columns: {list(df.columns)[:5]}...")
    except Exception as e:
        print(f"  ⚠️  Could not read CSV: {e}")
else:
    print(f"  ⚠️  Metadata file not found: {metadata_file}")

# Summary
print("\n" + "=" * 80)
print("Summary")
print("=" * 80)
print(f"Base data path: {found_base}")
print(f"QA pairs file: {qa_file}")
print("\nNext steps:")
print("  1. If QA file structure is different, update train_temporal_lvgpt.py")
print("  2. If paths are different, create symlink or update Config class")
print("  3. Run: python3 train_temporal_lvgpt.py")
print("=" * 80)

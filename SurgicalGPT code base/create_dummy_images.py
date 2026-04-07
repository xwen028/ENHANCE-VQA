#!/usr/bin/env python3
"""
Create Dummy Images for Testing
================================
This creates fake images so you can test Q&A loading
while you find/download the real surgical images
"""

import os
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def create_dummy_images(data_root):
    """Create dummy images for each Q&A file"""
    
    print("=" * 80)
    print("CREATING DUMMY IMAGES FOR TESTING")
    print("=" * 80)
    print()
    print("⚠️  WARNING: These are FAKE images for testing only!")
    print("   You still need to get real surgical images for actual training.")
    print()
    
    if not os.path.exists(data_root):
        print(f"❌ ERROR: Data root not found: {data_root}")
        return
    
    # Find all sequences
    sequences = sorted([d for d in os.listdir(data_root) if d.startswith('seq_')])
    print(f"Found {len(sequences)} sequences: {sequences}")
    print()
    
    total_created = 0
    
    for seq_name in sequences:
        seq_path = os.path.join(data_root, seq_name)
        classification_path = os.path.join(seq_path, 'vqa', 'Classification')
        
        if not os.path.exists(classification_path):
            print(f"⚠️  Skipping {seq_name} - no Classification folder")
            continue
        
        # Create left_frames folder
        img_folder = os.path.join(seq_path, 'left_frames')
        os.makedirs(img_folder, exist_ok=True)
        
        # Get all Q&A files
        qa_files = sorted([f for f in os.listdir(classification_path) if f.endswith('.txt')])
        
        print(f"Processing {seq_name}: {len(qa_files)} Q&A files")
        
        # Create image for each Q&A file
        created_count = 0
        for qa_file in qa_files:
            # Parse frame ID from filename
            # e.g., "frame000_QA.txt" -> "frame000"
            if '_QA.txt' in qa_file:
                frame_id = qa_file.replace('_QA.txt', '')
                img_path = os.path.join(img_folder, f"{frame_id}.png")
                
                # Create dummy image (224x224, gray with text)
                img = Image.new('RGB', (224, 224), color=(128, 128, 128))
                draw = ImageDraw.Draw(img)
                
                # Add text
                text = f"{seq_name}\n{frame_id}\n[DUMMY IMAGE]"
                
                # Use default font (PIL might not have fancy fonts)
                try:
                    # Try to load a font if available
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
                except:
                    font = ImageFont.load_default()
                
                # Draw text
                draw.text((10, 80), text, fill=(255, 255, 255), font=font)
                
                # Add some random noise to make it slightly different
                pixels = np.array(img)
                noise = np.random.randint(-20, 20, pixels.shape, dtype=np.int16)
                pixels = np.clip(pixels + noise, 0, 255).astype(np.uint8)
                img = Image.fromarray(pixels)
                
                # Save
                img.save(img_path)
                created_count += 1
        
        print(f"  ✅ Created {created_count} dummy images in {seq_name}/left_frames/")
        total_created += created_count
    
    print()
    print("=" * 80)
    print(f"✅ DONE: Created {total_created} dummy images")
    print("=" * 80)
    print()
    print("NOW YOU CAN:")
    print("1. Run the training script to test Q&A loading")
    print("2. The script will work but won't learn anything meaningful")
    print("3. GET REAL IMAGES ASAP for actual training")
    print()
    print("WHERE TO GET REAL IMAGES:")
    print("- Ask Michael Dorosan (he has the Duke dataset)")
    print("- Ask Prof Lee for access to the complete dataset")
    print("- Download from EndoVis Challenge site (if available)")

if __name__ == '__main__':
    # UPDATE THIS PATH
    DATA_ROOT = "/mnt/markwen/EndoVis-18-VQA"
    
    create_dummy_images(DATA_ROOT)

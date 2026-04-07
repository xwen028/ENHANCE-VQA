#!/usr/bin/env python3
"""
Bangladesh Dataset Validation Script
=====================================
Run this FIRST to check dataset before training
"""

import os
import pandas as pd
from PIL import Image

# UPDATE THESE PATHS
DATA_ROOT = "/mnt/markwen/Bangladesh1"
CSV_PATH = "/mnt/markwen/bangladesh_data_description.csv"

print("=" * 80)
print("BANGLADESH DATASET VALIDATION")
print("=" * 80)
print()

# Step 1: Check if CSV exists
print("Step 1: Checking CSV file...")
if not os.path.exists(CSV_PATH):
    print(f"❌ ERROR: CSV not found at {CSV_PATH}")
    print("Please upload bangladesh_data_description.csv")
    exit(1)
print(f"✅ CSV found: {CSV_PATH}")
print()

# Step 2: Load and inspect CSV
print("Step 2: Loading CSV...")
df = pd.read_csv(CSV_PATH)
df['Patient_ID'] = df['Patient_ID'].astype(str)
print(f"✅ Loaded {len(df)} patients")
print(f"   Columns: {len(df.columns)}")
print(f"   Sample Patient IDs: {df['Patient_ID'].head(10).tolist()}")
print()

# Step 3: Check if data root exists
print(f"Step 3: Checking data root: {DATA_ROOT}")
if not os.path.exists(DATA_ROOT):
    print(f"❌ ERROR: Data root not found: {DATA_ROOT}")
    print("Please create folder and upload patient folders")
    exit(1)
print(f"✅ Data root exists")
print()

# Step 4: Check patient folders
print("Step 4: Checking patient folders...")
folders_found = 0
folders_missing = []
images_found = 0

for idx, row in df.head(10).iterrows():  # Check first 10
    patient_id = row['Patient_ID']
    patient_folder = os.path.join(DATA_ROOT, patient_id)
    
    if os.path.exists(patient_folder):
        # Count .bmp files
        bmp_files = [f for f in os.listdir(patient_folder) if f.endswith('.bmp')]
        folders_found += 1
        images_found += len(bmp_files)
        print(f"  ✅ {patient_id}: {len(bmp_files)} .bmp images")
    else:
        folders_missing.append(patient_id)
        print(f"  ❌ {patient_id}: folder not found")

print()
print(f"Summary (first 10 patients):")
print(f"  Folders found: {folders_found}/10")
print(f"  Total images: {images_found}")

if folders_missing:
    print(f"  Missing folders: {folders_missing}")
print()

# Step 5: Test image loading
print("Step 5: Testing image loading...")
test_patient = df['Patient_ID'].iloc[0]
test_folder = os.path.join(DATA_ROOT, test_patient)

if os.path.exists(test_folder):
    bmp_files = [f for f in os.listdir(test_folder) if f.endswith('.bmp')]
    if bmp_files:
        test_image_path = os.path.join(test_folder, bmp_files[0])
        try:
            img = Image.open(test_image_path)
            print(f"✅ Successfully loaded test image: {test_image_path}")
            print(f"   Size: {img.size}")
            print(f"   Mode: {img.mode}")
        except Exception as e:
            print(f"❌ ERROR loading image: {e}")
    else:
        print(f"❌ No .bmp files in {test_folder}")
else:
    print(f"❌ Test folder not found: {test_folder}")
print()

# Step 6: Check binary columns
print("Step 6: Checking binary columns...")
binary_cols = [
    "Nasopharynx_Binary", "Base_of_the_Tongue_Binary", "Valleculae_Binary",
    "Pharynx_Binary", "Pyriform_Fossa_Binary", "Larynx_Binary",
    "Epiglottis_Binary", "AE_Fold_Binary", "Arytenoid_region_Binary",
    "Vestibule_Binary", "Vocal_Cords_Binary", "Vocal_Cord_Movement_Binary",
    "Subglottis_Binary"
]

found_cols = [col for col in binary_cols if col in df.columns]
print(f"✅ Found {len(found_cols)}/{len(binary_cols)} binary columns")

# Check distribution
for col in found_cols[:5]:  # First 5
    value_counts = df[col].value_counts()
    print(f"   {col}: {dict(value_counts)}")
print()

# Final summary
print("=" * 80)
print("VALIDATION SUMMARY")
print("=" * 80)

if folders_found == 10 and images_found > 0:
    print("✅ DATASET READY FOR TRAINING")
    print()
    print("Next step: Run bangladesh_baseline_run.py")
else:
    print("⚠️  ISSUES FOUND")
    print()
    print("Please fix the following:")
    if folders_found < 10:
        print(f"  - Upload patient folders to {DATA_ROOT}")
    if images_found == 0:
        print(f"  - Ensure .bmp images are in patient folders")
    print()
    print("Then re-run this validation script")

print("=" * 80)

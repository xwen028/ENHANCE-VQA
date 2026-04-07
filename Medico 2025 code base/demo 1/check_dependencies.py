#!/usr/bin/env python3
"""
Quick Dependency Check - Run this BEFORE medico_quick_run.py
=============================================================
This checks if all required packages are installed
"""

print("="*70)
print("CHECKING DEPENDENCIES")
print("="*70)

import sys

required_packages = {
    'torch': 'PyTorch',
    'PIL': 'Pillow (PIL)',
    'requests': 'requests (for downloading images)',
    'datasets': 'HuggingFace datasets',
    'numpy': 'NumPy',
}

missing = []
installed = []

for package, name in required_packages.items():
    try:
        __import__(package)
        installed.append(f"✅ {name}")
    except ImportError:
        missing.append(f"❌ {name} - MISSING")

print("\nInstalled packages:")
for pkg in installed:
    print(f"  {pkg}")

if missing:
    print("\n⚠️  Missing packages:")
    for pkg in missing:
        print(f"  {pkg}")
    
    print("\n" + "="*70)
    print("TO FIX:")
    print("="*70)
    
    if "requests" in [p for p in missing if "requests" in p]:
        print("pip install requests --break-system-packages")
    if "Pillow" in [p for p in missing if "Pillow" in p]:
        print("pip install pillow --break-system-packages")
    if "datasets" in [p for p in missing if "datasets" in p]:
        print("pip install datasets --break-system-packages")
    if "PyTorch" in [p for p in missing if "PyTorch" in p]:
        print("pip install torch --break-system-packages")
    if "NumPy" in [p for p in missing if "NumPy" in p]:
        print("pip install numpy --break-system-packages")
    
    print("\nRun the above commands, then try again.")
    sys.exit(1)
else:
    print("\n" + "="*70)
    print("✅ ALL DEPENDENCIES INSTALLED")
    print("="*70)
    print("\nYou're ready to run: python3 medico_quick_run.py")

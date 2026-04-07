#!/usr/bin/env python3
"""
Smart Package Installer for Temporal Florence-2
Checks what's installed and only installs missing packages.
"""

import subprocess
import sys

def check_package(package_name):
    """Check if a package is installed."""
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False

def get_package_version(package_name):
    """Get version of installed package."""
    try:
        if package_name == 'PIL':
            import PIL
            return PIL.__version__
        else:
            module = __import__(package_name)
            return getattr(module, '__version__', 'unknown')
    except ImportError:
        return None

def install_package(package_spec, description):
    """Install a package using pip."""
    print(f"\n{'='*70}")
    print(f"Installing {description}...")
    print(f"{'='*70}")
    
    cmd = [sys.executable, "-m", "pip", "install", package_spec, "--break-system-packages"]
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print(f"✓ {description} installed successfully")
        return True
    except subprocess.CalledProcessError:
        print(f"✗ Failed to install {description}")
        return False

def main():
    print("="*70)
    print("TEMPORAL FLORENCE-2 PACKAGE INSTALLER")
    print("="*70)
    
    # Package specifications
    packages = [
        # (import_name, pip_package_spec, description, critical)
        ('torch', 'torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118', 'PyTorch with CUDA 11.8', True),
        ('transformers', 'transformers>=4.37.0', 'Transformers', True),
        ('accelerate', 'accelerate', 'Accelerate', True),
        ('peft', 'peft', 'PEFT (LoRA)', True),
        ('wandb', 'wandb', 'Weights & Biases', False),
        ('tqdm', 'tqdm', 'Progress Bars (tqdm)', True),
    ]
    
    # Check what's already installed
    print("\nChecking installed packages...\n")
    
    to_install = []
    already_installed = []
    
    for import_name, pip_spec, description, critical in packages:
        version = get_package_version(import_name)
        if version:
            print(f"✓ {description:30s} v{version:12s} (already installed)")
            already_installed.append(description)
        else:
            status = "REQUIRED" if critical else "optional"
            print(f"✗ {description:30s} {'':12s} (NOT installed - {status})")
            to_install.append((import_name, pip_spec, description, critical))
    
    # Special check for CUDA
    print("\nChecking CUDA...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA Available: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("⚠ CUDA NOT available (CPU-only mode - training will be VERY slow)")
    except ImportError:
        print("✗ PyTorch not installed yet")
    
    # Summary
    print(f"\n{'='*70}")
    print("INSTALLATION SUMMARY")
    print(f"{'='*70}")
    print(f"Already installed: {len(already_installed)} packages")
    print(f"Need to install:   {len(to_install)} packages")
    
    if not to_install:
        print("\n✓ All required packages are already installed!")
        print("\nYou can proceed to training.")
        return
    
    # Ask for confirmation
    print(f"\n{'='*70}")
    print("PACKAGES TO INSTALL:")
    print(f"{'='*70}")
    for _, _, description, critical in to_install:
        status = "REQUIRED" if critical else "optional"
        print(f"  • {description} ({status})")
    
    print(f"\n{'='*70}")
    response = input("Do you want to install these packages? (y/n): ").strip().lower()
    
    if response != 'y':
        print("\nInstallation cancelled. You can install manually:")
        for _, pip_spec, description, _ in to_install:
            print(f"  pip install {pip_spec} --break-system-packages")
        return
    
    # Install packages
    print(f"\n{'='*70}")
    print("STARTING INSTALLATION")
    print(f"{'='*70}")
    
    success_count = 0
    failed = []
    
    for import_name, pip_spec, description, critical in to_install:
        if install_package(pip_spec, description):
            success_count += 1
        else:
            failed.append(description)
            if critical:
                print(f"\n✗ CRITICAL: {description} installation failed!")
    
    # Final summary
    print(f"\n{'='*70}")
    print("INSTALLATION COMPLETE")
    print(f"{'='*70}")
    print(f"Successfully installed: {success_count}/{len(to_install)} packages")
    
    if failed:
        print(f"\nFailed installations:")
        for pkg in failed:
            print(f"  ✗ {pkg}")
        print("\nPlease install failed packages manually.")
    else:
        print("\n✓ All packages installed successfully!")
    
    # Verify critical packages
    print(f"\n{'='*70}")
    print("VERIFYING INSTALLATION")
    print(f"{'='*70}")
    
    critical_packages = ['torch', 'transformers', 'peft', 'accelerate', 'tqdm']
    all_critical_ok = True
    
    for pkg in critical_packages:
        if check_package(pkg):
            version = get_package_version(pkg)
            print(f"✓ {pkg:20s} v{version}")
        else:
            print(f"✗ {pkg:20s} NOT FOUND")
            all_critical_ok = False
    
    if all_critical_ok:
        print("\n" + "="*70)
        print("✓ ALL CRITICAL PACKAGES VERIFIED!")
        print("="*70)
        print("\nYou can now proceed to:")
        print("  1. Test dataset: python3 src/dataset.py")
        print("  2. Start training: python3 src/train.py ...")
        print("="*70)
    else:
        print("\n" + "="*70)
        print("✗ SOME CRITICAL PACKAGES MISSING")
        print("="*70)
        print("\nPlease check the failed installations above.")

if __name__ == "__main__":
    main()

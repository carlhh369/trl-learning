#!/usr/bin/env python3
"""
Device detection and configuration tool optimized for Apple Silicon Macs
"""

import torch
import platform
import psutil
from typing import Dict, Any


def detect_apple_silicon():
    """Detect whether this is an Apple Silicon Mac"""
    try:
        # Check for macOS ARM64
        return platform.system() == "Darwin" and platform.machine() == "arm64"
    except:
        return False


def get_optimal_device():
    """Get the optimal compute device"""
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


def get_device_info():
    """Get detailed device information"""
    info = {
        "platform": platform.system(),
        "architecture": platform.machine(),
        "is_apple_silicon": detect_apple_silicon(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
    }

    # Device support
    info["mps_available"] = torch.backends.mps.is_available()
    info["mps_built"] = torch.backends.mps.is_built() if hasattr(
        torch.backends.mps, 'is_built') else False
    info["cuda_available"] = torch.cuda.is_available()
    info["optimal_device"] = get_optimal_device()

    # Memory info
    memory = psutil.virtual_memory()
    info["total_memory_gb"] = round(memory.total / (1024**3), 1)
    info["available_memory_gb"] = round(memory.available / (1024**3), 1)

    return info


def get_apple_silicon_config():
    """Get training configuration optimized for Apple Silicon"""

    device_info = get_device_info()
    memory_gb = device_info["total_memory_gb"]

    # Adjust config based on memory size
    if memory_gb >= 32:
        # High configuration (32GB+)
        config = {
            "batch_size": 8,
            "mini_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "max_length": 256,
        }
    elif memory_gb >= 16:
        # Medium configuration (16–32GB)
        config = {
            "batch_size": 4,
            "mini_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "max_length": 128,
        }
    else:
        # Low configuration (8–16GB)
        config = {
            "batch_size": 2,
            "mini_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "max_length": 64,
        }

    # General Apple Silicon optimizations
    config.update({
        "learning_rate": 5e-6,          # Slightly lower learning rate
        "dataloader_num_workers": 0,    # Recommended for Apple Silicon
        "optimize_cuda_cache": False,   # Disable CUDA optimizations
        "fp16": False,                  # MPS may not fully support fp16
        "device": get_optimal_device(),
    })

    return config


def apply_apple_silicon_optimizations():
    """Apply Apple Silicon optimization settings"""

    if detect_apple_silicon():
        print("🍎 Apple Silicon detected, applying optimization settings...")

        # Set environment variables
        import os
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # Enable MPS fallback
        # Avoid tokenizer parallelism issues
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        # Tips
        print("💡 Apple Silicon optimization tips:")
        print("   - Use MPS device acceleration")
        print("   - Use smaller batch_size")
        print("   - Disable dataloader multiprocessing")
        print("   - Monitor memory usage")

        return True
    else:
        print("🖥️  Non-Apple Silicon device, using standard configuration")
        return False


def show_device_recommendations():
    """Show device-related recommendations"""

    info = get_device_info()
    config = get_apple_silicon_config()

    print("🔍 Device information and recommended configuration")
    print("=" * 50)

    print(f"Platform: {info['platform']} {info['architecture']}")
    print(f"Python: {info['python_version']}")
    print(f"PyTorch: {info['pytorch_version']}")
    print(f"Total memory: {info['total_memory_gb']}GB")
    print(f"Available memory: {info['available_memory_gb']}GB")

    print(f"\n🎯 Recommended device: {info['optimal_device']}")

    if info["is_apple_silicon"]:
        print("🍎 Apple Silicon-specific optimizations:")
        print(f"   - MPS available: {info['mps_available']}")
        print(f"   - Recommended batch_size: {config['batch_size']}")
        print(f"   - Recommended max_length: {config['max_length']}")

    print(f"\n📊 Recommended training configuration:")
    for key, value in config.items():
        if key != "device":
            print(f"   {key}: {value}")


def create_device_specific_config():
    """Create a device-specific configuration file"""

    config = get_apple_silicon_config()
    device_info = get_device_info()

    # Generate configuration dictionary
    full_config = {
        "device_info": device_info,
        "training_config": config,
        "optimization_tips": [
            "Use smaller batch_size to reduce memory usage",
            "Use gradient_accumulation_steps to maintain effective batch size",
            "Disable CUDA-related optimizations on Apple Silicon",
            "Monitor memory usage to avoid swapping",
            "Use the MPS device for best performance",
        ],
    }

    # Save configuration
    import json
    with open("apple_silicon_config.json", "w", encoding="utf-8") as f:
        json.dump(full_config, f, indent=2, ensure_ascii=False)

    print("💾 Device configuration saved to apple_silicon_config.json")


def main():
    print("🍎 Apple Silicon Mac Optimization Tool")
    print("=" * 40)

    # Detect and apply optimizations
    apply_apple_silicon_optimizations()

    # Show device info
    show_device_recommendations()

    # Create configuration file
    create_device_specific_config()

    print("\n✅ Apple Silicon optimization complete!")
    print("You can now run all TRL tutorials normally.")


if __name__ == "__main__":
    main()

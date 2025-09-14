#!/usr/bin/env python3
"""
TRL Environment Verification and Testing Script (uv environment)
Run this script to verify your TRL environment is correctly installed
"""

import subprocess
import sys
import os

def check_uv_installation():
    """Check if uv is installed"""
    print("🔍 Checking uv package manager...")
    
    try:
        result = subprocess.run(['uv', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ uv installed: {result.stdout.strip()}")
            return True
        else:
            print("❌ uv not installed")
            return False
    except FileNotFoundError:
        print("❌ uv not installed")
        return False

def check_virtual_env():
    """Check if running in virtual environment"""
    print("\n🐍 Checking virtual environment...")
    
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("✅ Currently in virtual environment")
        print(f"   Environment path: {sys.prefix}")
        return True
    else:
        print("⚠️  Virtual environment not detected")
        print("   Recommended: source trl_env/bin/activate")
        return False

def check_imports():
    """Check if all required packages can be imported correctly"""
    print("\n🔍 Checking package imports...")
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('trl', 'TRL'),
        ('datasets', 'Datasets'),
        ('accelerate', 'Accelerate'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('matplotlib', 'Matplotlib'),
    ]
    
    all_imported = True
    
    for package_name, display_name in required_packages:
        try:
            module = __import__(package_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✅ {display_name}: {version}")
            
            # PyTorch special check
            if package == 'torch':
                print(f"   CUDA available: {module.cuda.is_available()}")
                if module.cuda.is_available():
                    print(f"   CUDA device count: {module.cuda.device_count()}")
        except ImportError:
            print(f"❌ {display_name} not installed")
                    
        except ImportError:
            print(f"❌ {display_name} not installed")
            all_imported = False
    
    return all_imported

def test_basic_functionality():
    """Test basic functionality"""
    print("\n🧪 Testing basic functionality...")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from trl import PPOConfig
        
        # Test configuration creation (new TRL version doesn't need model_name parameter)
        try:
            config = PPOConfig()  # New version method
            print("✅ PPO configuration created successfully (new TRL version)")
        except Exception:
            # Try old version method
            config = PPOConfig(model_name="gpt2")
            print("✅ PPO configuration created successfully (old TRL version)")
        
        # Test tokenizer loading
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("✅ Tokenizer loaded successfully")
        
        # Test device support
        import torch
        if torch.backends.mps.is_available():
            print("✅ Apple Silicon MPS acceleration available")
        elif torch.cuda.is_available():
            print("✅ CUDA GPU acceleration available")
        else:
            print("✅ CPU mode available")
        
        print("✅ Basic functionality test passed")
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        print("💡 Tip: This might be a TRL version compatibility issue")
        return False

def check_project_structure():
    """Check project directory structure"""
    print("\n📁 Checking project structure...")
    
    required_dirs = ["notebooks", "scripts", "models", "data", "configs", "utils"]
    required_files = ["pyproject.toml", "requirements.txt", "install.sh"]
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✅ Directory exists: {dir_name}/")
        else:
            print(f"⚠️  Directory missing: {dir_name}/")
    
    for file_name in required_files:
        if os.path.exists(file_name):
            print(f"✅ File exists: {file_name}")
        else:
            print(f"⚠️  File missing: {file_name}")

def create_project_structure():
    """Create project directory structure"""
    print("\n📁 Creating project directory structure...")
    
    import os
    
    dirs = [
        "notebooks",
        "scripts", 
        "models",
        "data",
        "configs",
        "utils"
    ]
    
    for dir_name in dirs:
        os.makedirs(dir_name, exist_ok=True)
        print(f"✅ Created directory: {dir_name}/")

def show_next_steps():
    """Show next steps suggestions"""
    print("\n📚 Next you can:")
    print("1. View learning guide: cat Learning_Guide.md")
    print("2. Read theory basics: cat 01_TRL_Basics.md")
    print("3. Run PPO example: python scripts/01_simple_ppo_example.py")
    print("4. Start Jupyter: jupyter notebook notebooks/")
    print("5. Run complete project: python project/run_project.py")

def show_uv_tips():
    """Show uv usage tips"""
    print("\n💡 uv Usage Tips:")
    print("- List installed packages: uv pip list")
    print("- Install new package: uv pip install package_name")
    print("- Update package: uv pip install --upgrade package_name")
    print("- Generate lock file: uv pip freeze > requirements.txt")
    print("- Sync environment: uv pip sync requirements.txt")

def main():
    print("🎯 TRL Environment Setup Wizard (uv version)")
    print("=" * 50)
    
    # Check uv
    if not check_uv_installation():
        print("\n❌ uv not installed. Please run the following command to install:")
        print("curl -LsSf https://astral.sh/uv/install.sh | sh")
        return
    
    # Check virtual environment
    in_venv = check_virtual_env()
    
    # Check imports
    if not check_imports():
        print("\n❌ Environment check failed. Please run installation script:")
        if in_venv:
            print("uv pip install -r requirements.txt")
        else:
            print("./install.sh")
        return
    
    # Test functionality
    if not test_basic_functionality():
        print("\n❌ Functionality test failed. Please check installation.")
        return
    
    # Check project structure
    check_project_structure()
    
    print("\n🎉 Environment setup completed!")
    
    # Show next steps
    show_next_steps()
    show_uv_tips()

if __name__ == "__main__":
    main()
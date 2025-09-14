# TRL Environment Setup Guide (Using uv Package Manager)

## 1. System Requirements
- Python 3.8+
- CUDA 11.0+ (if using GPU)
- At least 8GB RAM (16GB+ recommended)

## 2. Quick Installation with uv

### Method 1: One-click Installation Script
```bash
# Run automatic installation script
./install.sh

# Activate environment
source trl_env/bin/activate

# Verify installation
python setup_environment.py
```

### Method 2: Manual Installation with uv

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv trl_env

# Activate virtual environment
source trl_env/bin/activate  # Linux/Mac
# trl_env\Scripts\activate  # Windows

# Install project dependencies
uv pip install -e .

# Or install directly from requirements.txt
uv pip install -r requirements.txt
```

### Method 3: Using pyproject.toml (Recommended)

```bash
# Install basic dependencies
uv pip install -e .

# Install development dependencies
uv pip install -e ".[dev]"

# Install GPU support (if CUDA available)
uv pip install -e ".[gpu]"
```

## 3. Advantages of uv

- ⚡ **Ultra Fast**: 10-100x faster than pip
- 🔒 **Dependency Locking**: Automatically generates uv.lock file
- 🎯 **Precise Resolution**: Better dependency conflict resolution
- 💾 **Cache Optimization**: Intelligent caching mechanism
- 🐍 **Python Management**: Built-in Python version management

## 4. Verify Installation

```python
import trl
import transformers
import torch

print(f"TRL version: {trl.__version__}")
print(f"Transformers version: {transformers.__version__}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

## 5. Project Structure

```
trl_learning/
├── pyproject.toml      # Project configuration and dependencies
├── uv.lock            # Locked dependency versions (auto-generated)
├── trl_env/           # uv virtual environment
├── notebooks/         # Jupyter notebooks
├── scripts/           # Training scripts
├── models/            # Saved models
├── data/             # Datasets
├── configs/          # Configuration files
└── utils/            # Utility functions
```

## 6. Common uv Commands

```bash
# Create environment
uv venv [env_name]

# Install package
uv pip install package_name

# Install project dependencies
uv pip install -e .

# Generate requirements.txt
uv pip freeze > requirements.txt

# Sync environment
uv pip sync requirements.txt

# List installed packages
uv pip list

# Update package
uv pip install --upgrade package_name
```
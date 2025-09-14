# Quick Start Guide (uv version)

## 🚀 30-Second Quick Start

```bash
# 1. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create and activate environment
./install.sh
source trl_env/bin/activate

# 3. Verify installation
python setup_environment.py

# 4. Start learning
python scripts/01_simple_ppo_example.py
```

## 🎯 Different Learning Paths

### Path 1: Theory First (Recommended for beginners)
```bash
# 1. Read the basic concepts
cat 01_TRL_Basics.md

# 2. Understand the PPO algorithm
cat 03_PPO_Tutorial.md

# 3. Hands-on practice
jupyter notebook notebooks/PPO_Beginner_Practice.ipynb
```

### Path 2: Practice First (For experienced users)
```bash
# 1. Run the example directly
python scripts/01_simple_ppo_example.py

# 2. Try DPO training
python scripts/05_dpo_training_example.py

# 3. Complete project practice
python project/complete_rlhf_project.py
```

### Path 3: Project-Driven
```bash
# Run the complete learning workflow directly
python project/run_project.py --mode learn
```

## 🛠️ uv Command Cheat Sheet

```bash
# Environment management
uv venv trl_env                    # Create virtual env
source trl_env/bin/activate        # Activate env
uv pip list                        # List installed packages

# Package management
uv pip install package_name        # Install a package
uv pip install -e .               # Install project dependencies (editable)
uv pip install -r requirements.txt # Install from file
uv pip install --upgrade package   # Upgrade a package

# Dependency management
uv pip freeze > requirements.txt   # Generate dependency file
uv pip sync requirements.txt       # Sync dependencies
uv pip compile pyproject.toml      # Compile dependencies

# Project flavors
uv pip install -e ".[dev]"        # Install dev extras
uv pip install -e ".[gpu]"        # Install GPU extras
```

## ⚡ Why uv?

- 🚀 Speed: 10–100x faster than pip
- 🔒 Locking: Automatically creates lock files for reproducibility
- 🎯 Accuracy: Better dependency conflict resolution
- 💾 Smart: Global cache and incremental installs
- 🛠️ Modern: PEP-compliant and modern Python workflows

## 📚 Learning Resources

- [uv Documentation](https://docs.astral.sh/uv/)
- [TRL Documentation](https://huggingface.co/docs/trl)
- [Transformers Docs](https://huggingface.co/docs/transformers)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
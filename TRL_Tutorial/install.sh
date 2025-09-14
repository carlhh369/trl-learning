#!/bin/bash
# TRL environment installation script (using uv package manager)

echo "🚀 Starting installation of the TRL learning environment..."

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "📦 Installing the uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Reload shell configuration
    source ~/.bashrc 2>/dev/null || source ~/.zshrc 2>/dev/null || true
fi

# Check Python version
python_version=$(python3 --version 2>&1)
echo "Python version: $python_version"

# Create virtual environment
echo "🐍 Creating Python virtual environment..."
uv venv trl_env

# Activate virtual environment
echo "⚡ Activating virtual environment..."
source trl_env/bin/activate

# Install dependencies with uv
echo "📦 Installing dependencies with uv..."
uv pip install -r requirements.txt

echo "✅ Installation complete!"
echo ""
echo "🎯 Usage:"
echo "1. Activate env: source trl_env/bin/activate"
echo "2. Verify setup: python setup_environment.py"
echo "3. Start learning: python project/run_project.py"
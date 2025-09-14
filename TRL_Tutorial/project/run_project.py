#!/usr/bin/env python3
"""
Project Runner - One-click runner for the complete TRL learning project
"""

import os
import sys
import subprocess
import argparse


def run_command(command, description):
    """Run a shell command and show progress"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True,
                                check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_environment():
    """Check whether the environment is ready"""
    print("🔍 Checking environment...")

    # Check uv
    try:
        result = subprocess.run(['uv', '--version'],
                                capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ uv: {result.stdout.strip()}")
        else:
            print(
                "⚠️  uv not found; it's recommended to use uv for dependency management")
    except Exception:
        print("⚠️  uv not found; it's recommended to use uv for dependency management")

    try:
        import trl  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        print("✅ Environment check passed")
        return True
    except ImportError as e:
        print(f"❌ Environment check failed: {e}")
        print("Please run: ./install.sh or uv pip install -r requirements.txt first")
        return False


def run_learning_sequence():
    """Run learning examples in order"""

    scripts = [
        ("python scripts/01_simple_ppo_example.py", "PPO basic example"),
        ("python scripts/03_reward_model_training.py", "Reward model training"),
        ("python scripts/05_dpo_training_example.py", "DPO training example"),
        ("python scripts/06_advanced_reward_models.py", "Advanced reward models"),
    ]

    print("🎯 Starting TRL learning examples in sequence...")

    for command, description in scripts:
        success = run_command(command, description)
        if not success:
            print(f"⏸️  Stopped at step: {description}")
            return False

        print("-" * 50)

    print("🎉 All learning examples completed!")
    return True


def run_complete_project():
    """Run the complete project"""
    print("🏆 Launching complete project practice...")

    success = run_command(
        "python project/complete_rlhf_project.py",
        "Intelligent assistant project"
    )

    if success:
        print("🎉 Complete project ran successfully!")
    else:
        print("❌ Project run failed")


def launch_jupyter():
    """Launch Jupyter notebooks"""
    print("📓 Launching Jupyter notebooks...")

    try:
        # Launch Jupyter and open the notebooks directory
        os.system("jupyter notebook notebooks/")
    except KeyboardInterrupt:
        print("📓 Jupyter closed")


def show_project_status():
    """Show project status"""
    print("📈 TRL Learning Project Status")
    print("=" * 40)

    # Check file structure
    expected_files = [
        "01_TRL_Basics.md",
        "scripts/01_simple_ppo_example.py",
        "notebooks/PPO_Beginner_Practice.ipynb",
        "project/complete_rlhf_project.py"
    ]

    for file_path in expected_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} (missing)")

    # Check models directory
    models_dirs = ["models", "project/models"]
    for models_dir in models_dirs:
        if os.path.exists(models_dir):
            models = os.listdir(models_dir)
            print(f"\n📁 {models_dir}: {len(models)} model(s)")
            for model in models:
                print(f"   - {model}")
        else:
            print(f"\n📁 {models_dir}: directory does not exist")


def main():
    parser = argparse.ArgumentParser(description="TRL Learning Project Runner")
    parser.add_argument("--mode", choices=["learn", "project", "jupyter", "status"],
                        default="learn", help="Run mode")
    parser.add_argument("--check-env", action="store_true",
                        help="Only check environment")

    args = parser.parse_args()

    print("🎯 TRL Learning Project Runner")
    print("=" * 40)

    # Check environment
    if not check_environment():
        sys.exit(1)

    if args.check_env:
        return

    # Execute based on mode
    if args.mode == "learn":
        run_learning_sequence()
    elif args.mode == "project":
        run_complete_project()
    elif args.mode == "jupyter":
        launch_jupyter()
    elif args.mode == "status":
        show_project_status()


if __name__ == "__main__":
    main()

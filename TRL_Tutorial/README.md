# TRL Tutorial

Welcome to the TRL Learning Journey! This tutorial will guide you from zero to a solid understanding of Hugging Face's TRL library.

## Learning Path

### 1. Theory Basics
- File: `01_TRL_Basics.md`
- Content: TRL concepts, RL background, application scenarios
- Time: ~30 minutes

### 2. Environment Setup
- Files: `02_Environment_Setup.md`, `requirements.txt`, `install.sh`
- Content: Install dependencies, verify environment, project structure
- Command: `./install.sh && python setup_environment.py`

### 3. PPO Practice
- Files: `03_PPO_Tutorial.md`, `scripts/01_simple_ppo_example.py`
- Notebook: `notebooks/PPO_Beginner_Practice.ipynb`
- Content: PPO concepts, configuration, training loop, evaluation

### 4. Complete RLHF Flow
- Files: `04_RLHF_Complete_Flow.md`, `scripts/03_reward_model_training.py`
- Content: SFT → Reward Model → PPO three-stage training

### 5. DPO Algorithm
- Files: `05_DPO_Algorithm.md`, `scripts/05_dpo_training_example.py`
- Notebook: `notebooks/DPO_Practical_Tutorial.ipynb`
- Content: DPO principles, implementation, comparison with PPO

### 6. Advanced Customization
- Files: `06_Advanced_Customization.md`, `scripts/06_advanced_reward_models.py`
- Content: Custom reward models, training strategies, curriculum learning

### 7. Complete Project
- Files: `07_Complete_Project.md`, `project/complete_rlhf_project.py`
- Content: End-to-end intelligent assistant project

## Quick Start (using uv)

1. Clone and enter the directory
   ```bash
   cd "TRL_Tutorial"
   ```

2. Install uv and the environment
   ```bash
   # Install uv (if not already installed)
   curl -LsSf https://astral.sh/uv/install.sh | sh
   
   # Run the auto-install script
   ./install.sh
   
   # Activate the environment
   source trl_env/bin/activate
   
   # Verify installation
   python setup_environment.py
   ```

3. Run the first example
   ```bash
   python scripts/01_simple_ppo_example.py
   ```

4. Launch Jupyter to browse tutorials
   ```bash
   jupyter notebook notebooks/
   ```

## Project Structure

```
TRL_Tutorial/
├── 📚 Documentation
│   ├── 01_TRL_Basics.md
│   ├── 02_Environment_Setup.md
│   ├── 03_PPO_Tutorial.md
│   ├── 04_RLHF_Complete_Flow.md
│   ├── 05_DPO_Algorithm.md
│   ├── 06_Advanced_Customization.md
│   └── 07_Complete_Project.md
│
├── 💻 Scripts
│   ├── scripts/
│   │   ├── 01_simple_ppo_example.py        # PPO basic example
│   │   ├── 02_interactive_ppo_demo.py      # Interactive PPO demo
│   │   ├── 03_reward_model_training.py     # Reward model training
│   │   ├── 04_complete_rlhf_pipeline.py    # Complete RLHF pipeline
│   │   ├── 05_dpo_training_example.py      # DPO training example
│   │   ├── 06_advanced_reward_models.py    # Advanced reward models
│   │   └── 07_custom_training_strategies.py # Custom training strategies
│
├── 📓 Notebooks
│   ├── PPO_Beginner_Practice.ipynb
│   └── DPO_Practical_Tutorial.ipynb
│
├── 🏗️ Complete Project
│   └── project/
│       └── complete_rlhf_project.py        # Intelligent assistant project
│
├── ⚙️ Configuration
│   ├── requirements.txt                    # Python dependencies
│   ├── install.sh                          # Install script
│   └── setup_environment.py                # Environment verification
│
└── 📎 README.md                            # This file
```

## Learning Tips

### Step-by-step
1. Theory → Practice: Read theory docs, then run code examples
2. Progress gradually: Follow the numbered order, avoid skipping
3. Hands-on: Run and modify each example yourself
4. Understand principles: Go beyond running code to grasp core ideas

### Practical Tips
- 🔧 Tune parameters: Try adjusting learning rate, batch size, etc.
- 📈 Observe results: Watch training curves and output quality changes
- 🎨 Customize: Modify reward functions to fit your needs
- 📝 Keep notes: Record experiments and insights

## Common Commands (uv environment)

```bash
# Activate uv environment
source trl_env/bin/activate

# Environment verification
python setup_environment.py

# List installed packages
uv pip list

# Install new package
uv pip install package_name

# Run PPO basic example
python scripts/01_simple_ppo_example.py

# Run complete RLHF pipeline
python scripts/04_complete_rlhf_pipeline.py

# DPO training example
python scripts/05_dpo_training_example.py

# Complete project
python project/complete_rlhf_project.py

# Launch Jupyter
jupyter notebook

# Update dependencies
uv pip install --upgrade -r requirements.txt
```

## Learning Resources

- TRL Documentation: https://huggingface.co/docs/trl
- Paper Reading: PPO, DPO, RLHF-related papers
- Community: Hugging Face Forums, Reddit r/MachineLearning
- Video Tutorials: TRL and RLHF on YouTube

## FAQ

- Q: How to install uv?
  - A: Run `curl -LsSf https://astral.sh/uv/install.sh | sh` or see https://docs.astral.sh/uv/

- Q: Advantages of uv over pip?
  - A: Much faster (10–100x), better dependency resolution, lock files, smarter caching

- Q: What if memory is insufficient?
  - A: Reduce batch_size, use gradient_accumulation_steps, or choose a smaller model

- Q: Training too slow?
  - A: Use GPU acceleration, enable mixed precision, or use model parallelism

- Q: How to design reward functions?
  - A: Start with simple rules, then gradually add more evaluation dimensions

- Q: How to evaluate model quality?
  - A: Use automated metrics + human evaluation; consider multiple dimensions

- Q: How to manage dependency versions?
  - A: Use `uv pip freeze > requirements.txt` to lock versions; use `uv pip sync` to sync

## After Completing This Tutorial You Will

- ✅ Understand core concepts and usage of the TRL library
- ✅ Grasp the principles and implementations of PPO and DPO
- ✅ Master the complete RLHF training flow
- ✅ Customize reward models and training strategies
- ✅ Build end-to-end projects
- ✅ Evaluate and optimize models

Happy learning! 🎓✨
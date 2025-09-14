# RLHF (Reinforcement Learning from Human Feedback) Complete Flow

## 1. RLHF Three-Stage Training

### Stage 1: Supervised Fine-tuning (SFT)
- Fine-tune pre-trained model using high-quality dialogue data
- Teach the model basic dialogue format
- Improve model performance on target tasks

### Stage 2: Reward Model Training (RM)
- Train reward model using human preference data
- Reward model learns to predict human preferences for responses
- Replaces humans for large-scale evaluation

### Stage 3: PPO Reinforcement Learning (RL)
- Use reward model output as reward signal
- Optimize policy model through PPO algorithm
- Maximize expected reward

## 2. Data Format Requirements

### SFT Data Format
```json
{
  "instruction": "Please explain what machine learning is",
  "input": "",
  "output": "Machine learning is an artificial intelligence technology..."
}
```

### Reward Model Data Format
```json
{
  "instruction": "Please explain what machine learning is",
  "chosen": "Machine learning is a technology that enables computers to learn from data...",
  "rejected": "Machine learning is just computers being smart..."
}
```

## 3. Technical Details

### KL Divergence Penalty
- Prevents model from deviating too far from original behavior
- KL(π_new || π_ref) calculates difference between new and old policies
- Control penalty strength through β parameter

### Value Function Estimation
- Estimate long-term value of states
- Help calculate advantage function
- Reduce variance and stabilize training

### Experience Replay
- Reuse collected experiences
- Improve sample efficiency
- Requires importance sampling correction
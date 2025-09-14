#!/usr/bin/env python3
"""
Simple PPO Training Example
This script demonstrates how to use TRL for basic PPO training
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
from datasets import Dataset
import numpy as np


def create_sample_dataset():
    """Create a simple example dataset"""
    prompts = [
        "Write a poem about spring:",
        "Explain what artificial intelligence is:",
        "Recommend a good book:",
        "Describe your ideal vacation:",
        "Give me a healthy diet suggestion:",
    ] * 10  # Repeat to create 50 samples

    return Dataset.from_dict({"query": prompts})


def simple_reward_function(texts):
    """
    Simple reward function example
    Give rewards based on text length and positive vocabulary
    """
    rewards = []
    positive_words = ["good", "great", "excellent", "beautiful", "happy",
                      "healthy", "recommend", "wonderful", "amazing", "fantastic"]

    for text in texts:
        reward = 0.0

        # Length reward (moderate length)
        length = len(text)
        if 20 <= length <= 100:
            reward += 1.0
        elif length > 100:
            reward += 0.5

        # Positive vocabulary reward
        for word in positive_words:
            if word in text.lower():
                reward += 0.5

        rewards.append(reward)

    return rewards


def get_optimal_device():
    """Get the optimal compute device"""
    if torch.backends.mps.is_available():
        print("🍎 Using Apple Silicon MPS acceleration")
        return "mps"
    elif torch.cuda.is_available():
        print("🚀 Using CUDA GPU acceleration")
        return "cuda"
    else:
        print("💻 Using CPU mode")
        return "cpu"


def get_device_optimized_config():
    """Get optimized configuration based on device"""
    device = get_optimal_device()

    # Check memory size
    import psutil
    memory_gb = psutil.virtual_memory().total / (1024**3)

    # Adjust configuration based on device and memory
    if device == "mps":
        # Apple Silicon optimized configuration
        if memory_gb >= 16:
            return {
                "batch_size": 4,
                "mini_batch_size": 2,
                "gradient_accumulation_steps": 2,
                "optimize_cuda_cache": False,  # Disable CUDA optimizations
            }
        else:
            return {
                "batch_size": 2,
                "mini_batch_size": 1,
                "gradient_accumulation_steps": 4,
                "optimize_cuda_cache": False,
            }
    elif device == "cuda":
        # GPU configuration
        return {
            "batch_size": 8,
            "mini_batch_size": 4,
            "gradient_accumulation_steps": 1,
            "optimize_cuda_cache": True,
        }
    else:
        # CPU configuration
        return {
            "batch_size": 2,
            "mini_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "optimize_cuda_cache": False,
        }


def main():
    print("🎯 Starting simple PPO training example")

    # Get device-optimized configuration
    device_config = get_device_optimized_config()

    # 1. Configuration
    config = PPOConfig(
        learning_rate=1.41e-5,
        early_stopping=False,
        target_kl=0.1,
        ppo_epochs=4,
        seed=42,
        steps=20,  # Few steps for demonstration
        **device_config  # Apply device-optimized configuration
    )

    # 2. Load model and tokenizer
    print("📚 Loading model and tokenizer...")
    model = AutoModelForCausalLMWithValueHead.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Set pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    # Move model to the optimal device
    device = get_optimal_device()
    try:
        model = model.to(device)
        print(f"📱 Model moved to {device} device")
    except Exception as e:
        print(f"⚠️  Failed to move to device, using CPU: {e}")
        device = "cpu"
        model = model.to(device)

    # 3. Prepare data
    print("📊 Preparing training data...")
    dataset = create_sample_dataset()

    def tokenize_function(examples):
        return tokenizer(examples["query"],
                         truncation=True,
                         padding="max_length",
                         max_length=64,
                         return_tensors="pt")

    # 4. Create PPO trainer
    print("🏋️ Creating PPO trainer...")
    ppo_trainer = PPOTrainer(
        config=config,
        model=model,
        ref_model=None,  # Use default reference model
        tokenizer=tokenizer,
        dataset=dataset,
        data_collator=None,
    )

    print("🎮 Starting training...")

    # 5. Training loop
    for epoch, batch in enumerate(ppo_trainer.dataloader):
        if epoch >= config.steps:
            break

        print(f"\n--- Epoch {epoch + 1} ---")

        # Generate responses
        query_tensors = batch["input_ids"]
        response_tensors = ppo_trainer.generate(
            query_tensors,
            return_prompt=False,
            max_length=128,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
        )

        # Decode text for reward calculation
        batch_texts = []
        for i in range(len(query_tensors)):
            query_text = tokenizer.decode(
                query_tensors[i], skip_special_tokens=True)
            response_text = tokenizer.decode(
                response_tensors[i], skip_special_tokens=True)
            full_text = query_text + response_text
            batch_texts.append(response_text)
            print(f"Query: {query_text}")
            print(f"Response: {response_text}")

        # Compute rewards
        rewards = simple_reward_function(batch_texts)
        rewards = [torch.tensor(r) for r in rewards]

        print(f"Rewards: {[r.item() for r in rewards]}")

        # PPO update
        stats = ppo_trainer.step(query_tensors, response_tensors, rewards)

        # Print stats
        if stats:
            print(f"PPO Loss: {stats.get('ppo/loss/policy', 'N/A')}")
            print(f"Mean Reward: {stats.get('ppo/mean_scores', 'N/A')}")

    print("\n🎉 Training complete!")

    # 6. Save model
    model.save_pretrained("./models/ppo_gpt2_simple")
    tokenizer.save_pretrained("./models/ppo_gpt2_simple")
    print("💾 Model saved to ./models/ppo_gpt2_simple")


if __name__ == "__main__":
    main()

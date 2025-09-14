#!/usr/bin/env python3
"""
Custom Trainer Practical Example
Develop a custom multi-objective trainer based on the TRL framework
"""

import re
import torch
import torch.nn as nn
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from transformers import TrainingArguments, AutoTokenizer, AutoModelForCausalLM
from trl import PPOConfig, PPOTrainer
from datasets import Dataset
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


@dataclass
class CustomRLConfig(PPOConfig):
    """Custom Reinforcement Learning configuration class"""

    # Multi-objective optimization weights
    fluency_weight: float = field(
        default=0.4, metadata={"help": "Weight for fluency"})
    creativity_weight: float = field(
        default=0.3, metadata={"help": "Weight for creativity"})
    relevance_weight: float = field(
        default=0.3, metadata={"help": "Weight for relevance"})

    # Dynamic adaptation parameters
    enable_dynamic_weights: bool = field(
        default=True, metadata={"help": "Enable dynamic weight adaptation"})
    weight_adaptation_rate: float = field(
        default=0.01, metadata={"help": "Weight adaptation rate"})

    # Advanced monitoring
    enable_rich_logging: bool = field(
        default=True, metadata={"help": "Enable rich logging"})
    diversity_penalty: float = field(
        default=0.1, metadata={"help": "Diversity penalty coefficient"})

    # Custom sampling parameters
    custom_temperature_schedule: bool = field(
        default=True, metadata={"help": "Enable custom temperature schedule"})
    initial_temperature: float = field(
        default=1.0, metadata={"help": "Initial temperature"})
    final_temperature: float = field(
        default=0.1, metadata={"help": "Final temperature"})


class MultiObjectiveReward:
    """Multi-objective reward function"""

    def __init__(self, config: CustomRLConfig):
        self.config = config
        self.weights = {
            'fluency': config.fluency_weight,
            'creativity': config.creativity_weight,
            'relevance': config.relevance_weight,
        }
        self.history = defaultdict(list)

    def compute_fluency_score(self, texts: List[str]) -> List[float]:
        """Compute fluency scores."""
        scores = []
        for text in texts:
            score = 0.5  # base

            # Check language fluency indicators
            sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
            if len(sentences) > 1:
                # Has complete sentence structure
                score += 0.2

            # Check connectors usage
            connectors = ['because', 'so', 'but', 'however', 'and', 'moreover']
            connector_count = sum(
                1 for word in connectors if word in text.lower())
            score += min(0.3, connector_count * 0.1)

            # Avoid repetition
            words = text.split()
            if len(words) > 0:
                unique_ratio = len(set(words)) / len(words)
                score += unique_ratio * 0.3

            scores.append(max(0, min(1, score)))

        return scores

    def compute_creativity_score(self, texts: List[str]) -> List[float]:
        """Compute creativity scores."""
        scores = []
        creative_indicators = [
            'imagine', 'creative', 'innovation', 'innovative', 'unique', 'novel', 'interesting', 'surprising'
        ]

        for text in texts:
            score = 0.3  # base creativity
            text_lower = text.lower()

            # Creative indicators
            for indicator in creative_indicators:
                if indicator in text_lower:
                    score += 0.2

            # Vocabulary diversity
            words = text.split()
            if len(words) > 5:
                vocab_diversity = len(set(words)) / len(words)
                score += vocab_diversity * 0.3

            # Length reward
            if 30 <= len(text) <= 150:
                score += 0.2

            scores.append(max(0, min(1, score)))

        return scores

    def compute_relevance_score(self, prompts: List[str], texts: List[str]) -> List[float]:
        """Compute relevance scores."""
        scores = []

        for prompt, text in zip(prompts, texts):
            score = 0.5

            # Simple keyword overlap
            prompt_words = set(prompt.lower().split())
            text_words = set(text.lower().split())

            # Overlap ratio
            if prompt_words:
                overlap = len(prompt_words & text_words) / len(prompt_words)
                score += overlap * 0.5

            scores.append(max(0, min(1, score)))

        return scores

    def compute_composite_reward(self, prompts: List[str], texts: List[str]) -> List[float]:
        """Compute composite reward as a weighted sum of sub-scores."""
        fluency_scores = self.compute_fluency_score(texts)
        creativity_scores = self.compute_creativity_score(texts)
        relevance_scores = self.compute_relevance_score(prompts, texts)

        # Record history for dynamic adaptation
        self.history['fluency'].extend(fluency_scores)
        self.history['creativity'].extend(creativity_scores)
        self.history['relevance'].extend(relevance_scores)

        # Weighted average
        composite_scores = []
        for f, c, r in zip(fluency_scores, creativity_scores, relevance_scores):
            score = (
                f * self.weights['fluency'] +
                c * self.weights['creativity'] +
                r * self.weights['relevance']
            )
            composite_scores.append(score)

        return composite_scores

    def adapt_weights(self):
        """Dynamically adjust weights based on recent performance."""
        if not self.config.enable_dynamic_weights:
            return

        if len(self.history['fluency']) < 50:  # need enough samples
            return

        # Recent performance
        recent_fluency = np.mean(self.history['fluency'][-20:])
        recent_creativity = np.mean(self.history['creativity'][-20:])
        recent_relevance = np.mean(self.history['relevance'][-20:])

        # If a dimension is weak, increase its weight
        adaptation_rate = self.config.weight_adaptation_rate

        if recent_fluency < 0.6:
            self.weights['fluency'] += adaptation_rate
        if recent_creativity < 0.6:
            self.weights['creativity'] += adaptation_rate
        if recent_relevance < 0.6:
            self.weights['relevance'] += adaptation_rate

        # Renormalize
        total_weight = sum(self.weights.values())
        for key in self.weights:
            self.weights[key] /= total_weight

        print(f"🔄 Weights adapted: {self.weights}")


class CustomRLTrainer(PPOTrainer):
    """Custom RL trainer"""

    def __init__(self, config: CustomRLConfig, **kwargs):
        # Use custom config
        super().__init__(config, **kwargs)

        # Initialize custom components
        self.multi_objective_reward = MultiObjectiveReward(config)
        self.custom_config = config
        self.training_stats = defaultdict(list)
        self.step_count = 0

    def get_temperature_for_step(self, step: int) -> float:
        """Custom temperature schedule."""
        if not self.custom_config.custom_temperature_schedule:
            return 0.7  # default

        # Linear decay schedule
        total_steps = self.custom_config.num_train_epochs * \
            len(self.dataloader)
        progress = min(1.0, step / total_steps)

        initial_temp = self.custom_config.initial_temperature
        final_temp = self.custom_config.final_temperature

        current_temp = initial_temp * (1 - progress) + final_temp * progress
        return current_temp

    def custom_generate(self, query_tensors, **generation_kwargs):
        """Custom generate with dynamic temperature."""

        current_temp = self.get_temperature_for_step(self.step_count)
        generation_kwargs['temperature'] = current_temp

        # Call parent generate
        response_tensors = super().generate(
            query_tensors,
            **generation_kwargs,
        )

        return response_tensors

    def compute_custom_rewards(self, query_tensors, response_tensors):
        """Compute custom rewards."""

        # Decode texts
        prompts = [self.tokenizer.decode(
            q, skip_special_tokens=True) for q in query_tensors]
        responses = [self.tokenizer.decode(
            r, skip_special_tokens=True) for r in response_tensors]

        # Compute multi-objective reward
        rewards = self.multi_objective_reward.compute_composite_reward(
            prompts, responses)

        # Adapt weights periodically
        if self.step_count % 10 == 0:  # every 10 steps
            self.multi_objective_reward.adapt_weights()

        return [torch.tensor(r) for r in rewards]

    def custom_step(self, queries, responses):
        """Custom training step."""

        # Compute custom rewards
        rewards = self.compute_custom_rewards(queries, responses)

        # PPO update
        stats = super().step(queries, responses, rewards)

        # Record statistics
        if stats:
            self.training_stats['policy_loss'].append(
                stats.get('ppo/loss/policy', 0))
            self.training_stats['value_loss'].append(
                stats.get('ppo/loss/value', 0))
            self.training_stats['mean_reward'].append(
                np.mean([r.item() for r in rewards]))
            self.training_stats['current_weights'].append(
                self.multi_objective_reward.weights.copy())

        self.step_count += 1

        # Print every 20 steps
        if self.step_count % 20 == 0:
            self.print_training_stats()

        return stats

    def print_training_stats(self):
        """Print training statistics."""
        if not self.training_stats['mean_reward']:
            return

        recent_reward = np.mean(self.training_stats['mean_reward'][-10:])
        recent_policy_loss = np.mean(self.training_stats['policy_loss'][-10:])

        print(f"\n📊 Training stats (step {self.step_count}):")
        print(f"   Mean reward: {recent_reward:.3f}")
        print(f"   Policy loss: {recent_policy_loss:.3f}")
        print(f"   Current weights: {self.multi_objective_reward.weights}")

    def visualize_training_progress(self):
        """Visualize training progress."""
        if not self.training_stats['mean_reward']:
            print("❌ No training data to visualize")
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        # Reward curve
        axes[0, 0].plot(self.training_stats['mean_reward'])
        axes[0, 0].set_title('Mean Reward over Steps')
        axes[0, 0].set_xlabel('Training Steps')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)

        # Loss curves
        axes[0, 1].plot(self.training_stats['policy_loss'],
                        label='Policy loss')
        axes[0, 1].plot(self.training_stats['value_loss'], label='Value loss')
        axes[0, 1].set_title('Loss Curves')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Weight dynamics
        if self.training_stats['current_weights']:
            weights_history = self.training_stats['current_weights']
            fluency_weights = [w['fluency'] for w in weights_history]
            creativity_weights = [w['creativity'] for w in weights_history]
            relevance_weights = [w['relevance'] for w in weights_history]

            axes[1, 0].plot(fluency_weights, label='Fluency')
            axes[1, 0].plot(creativity_weights, label='Creativity')
            axes[1, 0].plot(relevance_weights, label='Relevance')
            axes[1, 0].set_title('Dynamic Weight Adaptation')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # Reward distribution
        if len(self.training_stats['mean_reward']) > 20:
            axes[1, 1].hist(self.training_stats['mean_reward']
                            [-50:], bins=20, alpha=0.7)
            axes[1, 1].set_title('Recent Reward Distribution')
            axes[1, 1].set_xlabel('Reward')
            axes[1, 1].set_ylabel('Frequency')

        plt.tight_layout()
        plt.savefig('custom_training_progress.png', dpi=150)
        plt.show()

        print("📈 Saved training visualization to custom_training_progress.png")


class AdaptiveKLController:
    """Adaptive KL-divergence controller"""

    def __init__(self, initial_kl_coef=0.05, target_kl=0.1):
        self.kl_coef = initial_kl_coef
        self.target_kl = target_kl
        self.kl_history = []

    def update(self, current_kl: float):
        """Adjust KL coefficient based on current KL."""
        self.kl_history.append(current_kl)

        # Keep only recent 100 KL values
        if len(self.kl_history) > 100:
            self.kl_history = self.kl_history[-100:]

        # Compute recent mean KL
        recent_kl = np.mean(self.kl_history[-10:])

        # Adapt KL coefficient
        if recent_kl > self.target_kl * 1.5:
            # KL too large, increase penalty
            self.kl_coef *= 1.1
        elif recent_kl < self.target_kl * 0.5:
            # KL too small, decrease penalty
            self.kl_coef *= 0.95

        # Clamp range
        self.kl_coef = max(0.001, min(1.0, self.kl_coef))

        return self.kl_coef


def create_demo_dataset():
    """Create a demo dataset."""
    prompts = [
        "Write a creative story:",
        "Explain a complex concept:",
        "Give some practical advice:",
        "Describe a scene:",
        "Analyze a problem:",
    ] * 20

    return Dataset.from_dict({"query": prompts})


def demo_custom_trainer():
    """Demonstrate the custom trainer."""

    print("🎯 Custom Trainer Demo")
    print("=" * 50)

    # 1. Create config
    config = CustomRLConfig(
        learning_rate=1e-5,
        batch_size=4,
        mini_batch_size=2,
        steps=30,
        fluency_weight=0.4,
        creativity_weight=0.3,
        relevance_weight=0.3,
        enable_dynamic_weights=True,
    )

    print(f"Initial weights:")
    print(f"  Fluency: {config.fluency_weight}")
    print(f"  Creativity: {config.creativity_weight}")
    print(f"  Relevance: {config.relevance_weight}")

    # 2. Prepare model and data
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from trl import AutoModelForCausalLMWithValueHead
    model = AutoModelForCausalLMWithValueHead.from_pretrained("gpt2")

    dataset = create_demo_dataset()

    # 3. Create custom trainer
    trainer = CustomRLTrainer(
        config=config,
        model=model,
        ref_model=None,
        tokenizer=tokenizer,
        dataset=dataset,
    )

    print(f"\n🚀 Starting custom training ({config.steps} steps)...")

    # 4. Simulated training loop
    for epoch, batch in enumerate(trainer.dataloader):
        if epoch >= config.steps:
            break

        print(f"\n--- Step {epoch + 1} ---")

        # Generate responses
        query_tensors = batch["input_ids"]
        current_temp = trainer.get_temperature_for_step(epoch)

        response_tensors = trainer.custom_generate(
            query_tensors,
            return_prompt=False,
            max_length=100,
            do_sample=True,
            temperature=current_temp,
            top_p=0.9,
        )

        # Show the first sample
        if epoch < 3:
            query_text = tokenizer.decode(
                query_tensors[0], skip_special_tokens=True)
            response_text = tokenizer.decode(
                response_tensors[0], skip_special_tokens=True)
            print(f"Prompt: {query_text}")
            print(f"Response: {response_text}")
            print(f"Temperature: {current_temp:.2f}")

        # Custom training step
        stats = trainer.custom_step(query_tensors, response_tensors)

    print("\n🎉 Training complete!")

    # 5. Visualization
    trainer.visualize_training_progress()

    # 6. Save model
    save_choice = input("\nSave the trained model? (y/n): ")
    if save_choice.lower() == 'y':
        model.save_pretrained("./models/custom_rl_model")
        tokenizer.save_pretrained("./models/custom_rl_model")
        print("💾 Model saved to ./models/custom_rl_model")


def analyze_custom_implementation():
    """Analyze design patterns used in the custom implementation."""

    print("🔍 Design Pattern Analysis for Custom Trainer")
    print("=" * 50)

    patterns = [
        {
            "name": "Strategy Pattern",
            "description": "MultiObjectiveReward supports different reward computation strategies",
            "example": "You can easily swap in other reward functions",
        },
        {
            "name": "Observer Pattern",
            "description": "AdaptiveKLController monitors training and auto-adjusts",
            "example": "Automatically adjusts KL penalty when divergence is too high",
        },
        {
            "name": "Template Method Pattern",
            "description": "CustomRLTrainer extends PPOTrainer and overrides key methods",
            "example": "The custom_step() method extends the standard PPO flow",
        },
        {
            "name": "Configuration Pattern",
            "description": "CustomRLConfig extends the standard configuration",
            "example": "Adds dedicated parameters for multi-objective optimization",
        },
    ]

    for pattern in patterns:
        print(f"\n🎨 {pattern['name']}:")
        print(f"   Description: {pattern['description']}")
        print(f"   Example: {pattern['example']}")


def main():
    print("🎯 TRL Custom Trainer Hands-on")

    while True:
        print("\nChoose an action:")
        print("1. Run custom trainer demo")
        print("2. Analyze design patterns")
        print("3. View training visualization")
        print("4. Exit")

        choice = input("Please choose (1-4): ")

        if choice == "1":
            demo_custom_trainer()
        elif choice == "2":
            analyze_custom_implementation()
        elif choice == "3":
            # If there is a saved image, show the path
            import os
            if os.path.exists("custom_training_progress.png"):
                print("📈 Training chart: custom_training_progress.png")
            else:
                print("❌ Please run the training demo first")
        elif choice == "4":
            print("👋 Bye")
            break
        else:
            print("❌ Invalid choice")


if __name__ == "__main__":
    main()

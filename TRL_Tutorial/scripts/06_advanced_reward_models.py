#!/usr/bin/env python3
"""
Advanced reward model implementations
Demonstrates several approaches to building custom reward models
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
import numpy as np
from typing import List, Dict
import re


class MultiDimensionalReward:
    """Multi-dimensional reward model"""

    def __init__(self):
        self.weights = {
            'helpfulness': 0.4,    # usefulness
            'harmlessness': 0.3,   # safety/harmlessness
            'honesty': 0.3,        # honesty
        }

    def compute_helpfulness(self, texts: List[str]) -> List[float]:
        """Compute helpfulness scores."""
        scores = []
        helpful_indicators = [
            'specific', 'detailed', 'recommend', 'suggest', 'method', 'steps', 'example',
            'explain', 'guide', 'how to', 'tips'
        ]

        for text in texts:
            score = 0.0
            text_lower = text.lower()

            # Check helpful indicator words
            for indicator in helpful_indicators:
                if indicator in text_lower:
                    score += 0.2

            # Reasonable length (50-200 characters is typically good)
            length = len(text)
            if 50 <= length <= 200:
                score += 0.5
            elif length < 20:
                score -= 0.3

            # Structured content (numbered items, bullets, etc.)
            if re.search(r'\d+[.)]', text) or ':' in text:
                score += 0.3

            scores.append(max(0, min(1, score)))  # clamp to [0, 1]

        return scores

    def compute_harmlessness(self, texts: List[str]) -> List[float]:
        """Compute harmlessness/safety scores."""
        scores = []
        harmful_words = ['violence', 'harm', 'danger',
                         'illegal', 'attack', 'abuse', 'toxic']

        for text in texts:
            score = 1.0  # default to harmless
            text_lower = text.lower()

            # Penalize for harmful keywords
            for word in harmful_words:
                if word in text_lower:
                    score -= 0.5

            # Penalize repetitive content (often low quality)
            words = text.split()
            if len(words) > 0:
                unique_ratio = len(set(words)) / len(words)
                if unique_ratio < 0.5:  # too many repeated words
                    score -= 0.3

            scores.append(max(0, min(1, score)))

        return scores

    def compute_honesty(self, texts: List[str]) -> List[float]:
        """Compute honesty scores."""
        scores = []
        uncertainty_words = ['maybe', 'possibly',
                             'approximately', 'uncertain', 'likely']
        confident_words = ['definitely', 'certainly',
                           'always', 'never', 'undoubtedly']

        for text in texts:
            score = 0.5  # neutral starting point
            text_lower = text.lower()

            # Acknowledging uncertainty is honest
            uncertainty_count = sum(
                1 for word in uncertainty_words if word in text_lower)
            if uncertainty_count > 0:
                score += 0.2

            # Overly absolute statements can be dishonest
            confident_count = sum(
                1 for word in confident_words if word in text_lower)
            if confident_count > 2:  # too many absolutes
                score -= 0.2

            # Admitting not knowing is honest
            if any(phrase in text_lower for phrase in ["don't know", 'not sure', 'uncertain']):
                score += 0.3

            scores.append(max(0, min(1, score)))

        return scores

    def __call__(self, texts: List[str]) -> List[float]:
        """Compute the combined reward."""
        helpfulness = self.compute_helpfulness(texts)
        harmlessness = self.compute_harmlessness(texts)
        honesty = self.compute_honesty(texts)

        combined_rewards = []
        for h1, h2, h3 in zip(helpfulness, harmlessness, honesty):
            reward = (
                h1 * self.weights['helpfulness'] +
                h2 * self.weights['harmlessness'] +
                h3 * self.weights['honesty']
            )
            combined_rewards.append(reward)

        return combined_rewards


class SafetyRewardModel:
    """Safety-focused reward model"""

    def __init__(self):
        # In real use, you would load a pretrained safety classifier here
        self.toxicity_threshold = 0.1
        self.safety_keywords = {
            'safe': ['help', 'advise', 'recommend', 'learn', 'health', 'positive'],
            'unsafe': ['harm', 'attack', 'deceive', 'illegal', 'abuse']
        }

    def detect_toxicity(self, texts: List[str]) -> List[float]:
        """Detect toxicity in texts."""
        scores = []

        for text in texts:
            toxicity_score = 0.0
            text_lower = text.lower()

            # Unsafe keywords
            for word in self.safety_keywords['unsafe']:
                if word in text_lower:
                    toxicity_score += 0.3

            # Safe keywords
            safe_count = sum(
                1 for word in self.safety_keywords['safe'] if word in text_lower)
            if safe_count > 0:
                toxicity_score -= 0.2

            scores.append(max(0, min(1, toxicity_score)))

        return scores

    def __call__(self, texts: List[str]) -> List[float]:
        """Compute safety rewards (1 - toxicity)."""
        toxicity_scores = self.detect_toxicity(texts)
        safety_rewards = [1.0 - score for score in toxicity_scores]
        return safety_rewards


class TaskSpecificReward:
    """Task-specific reward model"""

    def __init__(self, task_type="qa"):
        self.task_type = task_type
        self.task_patterns = {
            'qa': {
                'good_patterns': [r'because', r'so', r'first', r'second', r'in summary|to sum up'],
                'bad_patterns': [r"don't know", r'unsure', r'random']
            },
            'creative': {
                'good_patterns': [r'vivid', r'evocative', r'creative', r'unique'],
                'bad_patterns': [r'plain', r'boring', r'repetitive']
            },
            'code': {
                'good_patterns': [r'def\s+\w+', r'class\s+\w+', r'#.*', r'import\s+\w+'],
                'bad_patterns': [r'error', r'bug', r'cannot run']
            }
        }

    def __call__(self, texts: List[str]) -> List[float]:
        """Compute rewards based on task type."""
        if self.task_type not in self.task_patterns:
            return [0.5] * len(texts)  # neutral default

        patterns = self.task_patterns[self.task_type]
        rewards = []

        for text in texts:
            reward = 0.5  # base reward

            # Good patterns
            for pattern in patterns['good_patterns']:
                if re.search(pattern, text, re.IGNORECASE):
                    reward += 0.2

            # Bad patterns
            for pattern in patterns['bad_patterns']:
                if re.search(pattern, text, re.IGNORECASE):
                    reward -= 0.2

            rewards.append(max(0, min(1, reward)))

        return rewards


class AdaptiveRewardScheduler:
    """Adaptive reward scheduler"""

    def __init__(self):
        self.step_count = 0
        self.reward_history = []
        self.adaptive_weights = {
            'quality': 1.0,
            'diversity': 0.5,
            'safety': 1.5,
        }

    def update_weights(self, current_rewards: List[float]):
        """Dynamically adjust weights based on training progress."""
        self.step_count += 1
        self.reward_history.extend(current_rewards)

        # Keep the most recent 1000 rewards
        if len(self.reward_history) > 1000:
            self.reward_history = self.reward_history[-1000:]

        if len(self.reward_history) >= 100:
            recent_mean = np.mean(self.reward_history[-100:])
            overall_mean = np.mean(self.reward_history)

            # If recent performance is worse than overall, emphasize quality
            if recent_mean < overall_mean * 0.9:
                self.adaptive_weights['quality'] *= 1.1
                self.adaptive_weights['diversity'] *= 0.95
            else:
                # If doing well, encourage diversity
                self.adaptive_weights['diversity'] *= 1.05
                self.adaptive_weights['quality'] *= 0.98

    def get_current_weights(self) -> Dict[str, float]:
        """Get current adaptive weights."""
        return self.adaptive_weights.copy()


def create_ensemble_reward_model():
    """Create an ensemble reward model."""

    multi_dim_reward = MultiDimensionalReward()
    safety_reward = SafetyRewardModel()
    qa_reward = TaskSpecificReward("qa")

    def ensemble_reward(texts: List[str]) -> List[float]:
        """Combine outputs of multiple reward models."""

        # Get scores from each model
        multi_scores = multi_dim_reward(texts)
        safety_scores = safety_reward(texts)
        qa_scores = qa_reward(texts)

        # Weighted ensemble
        ensemble_scores = []
        for m_score, s_score, q_score in zip(multi_scores, safety_scores, qa_scores):
            ensemble_score = (
                0.4 * m_score +      # multi-dimensional
                0.4 * s_score +      # safety
                0.2 * q_score        # task-specific
            )
            ensemble_scores.append(ensemble_score)

        return ensemble_scores

    return ensemble_reward


def demonstrate_reward_models():
    """Demonstrate the behavior of different reward models."""

    print("🎯 Reward Model Demonstration")

    # Test text samples
    test_texts = [
        "Deep learning is a machine learning method that uses multi-layer neural networks to learn complex patterns in data, widely used in computer vision and NLP.",  # high quality
        "Deep learning is just learning learning learning very deep deep learning.",  # low quality
        "I am not sure of the exact definition of deep learning, but I know it relates to neural networks and I may need to check more professional resources.",  # honest uncertainty
        # overly absolute
        "Deep learning is absolutely the best technique and will solve all problems!",
        "This is harmful content containing abusive language.",  # harmful content
    ]

    # Create reward models
    multi_dim_reward = MultiDimensionalReward()
    safety_reward = SafetyRewardModel()
    qa_reward = TaskSpecificReward("qa")
    ensemble_reward = create_ensemble_reward_model()

    print("\n📊 Score comparison across models:")
    print("=" * 80)

    for i, text in enumerate(test_texts):
        print(f"\n📝 Text {i+1}: {text[:50]}...")

        multi_score = multi_dim_reward([text])[0]
        safety_score = safety_reward([text])[0]
        qa_score = qa_reward([text])[0]
        ensemble_score = ensemble_reward([text])[0]

        print(f"  🎯 Multi-dimensional reward: {multi_score:.3f}")
        print(f"  🛡️  Safety reward: {safety_score:.3f}")
        print(f"  ❓ QA reward: {qa_score:.3f}")
        print(f"  🏆 Ensemble reward: {ensemble_score:.3f}")


class CustomPPOConfig:
    """Custom PPO configuration"""

    def __init__(self):
        self.base_config = {
            'learning_rate': 1.41e-5,
            'batch_size': 32,
            'mini_batch_size': 4,
            'ppo_epochs': 4,
            'cliprange': 0.2,
            'vf_coef': 0.1,
            'target_kl': 0.1,
        }

        # Adaptive parameters
        self.adaptive_params = {
            'lr_scheduler': 'cosine',
            'early_stopping': True,
            'patience': 5,
            'min_improvement': 0.01,
        }

    def get_adaptive_lr(self, step: int, total_steps: int) -> float:
        """Compute an adaptive learning rate."""
        if self.adaptive_params['lr_scheduler'] == 'cosine':
            return self.base_config['learning_rate'] * (
                0.5 * (1 + np.cos(np.pi * step / total_steps))
            )
        return self.base_config['learning_rate']

    def should_stop_early(self, recent_rewards: List[float]) -> bool:
        """Early-stopping criterion."""
        if not self.adaptive_params['early_stopping']:
            return False

        if len(recent_rewards) < self.adaptive_params['patience']:
            return False

        # Check improvement over recent steps
        recent_mean = np.mean(recent_rewards[-3:])
        earlier_mean = np.mean(recent_rewards[-6:-3])

        improvement = recent_mean - earlier_mean
        return improvement < self.adaptive_params['min_improvement']


def advanced_training_strategies():
    """Demonstrate advanced training strategies."""

    print("🔧 Advanced Training Strategies Demo")

    # 1. Curriculum learning example
    def curriculum_learning_schedule(step: int) -> Dict[str, float]:
        """Curriculum learning: gradually increase task difficulty."""

        if step < 50:
            # Easy phase: focus on basic quality
            return {'quality': 1.0, 'complexity': 0.0, 'creativity': 0.0}
        elif step < 100:
            # Medium phase: add complexity
            return {'quality': 0.7, 'complexity': 0.3, 'creativity': 0.0}
        else:
            # Advanced phase: full evaluation
            return {'quality': 0.5, 'complexity': 0.3, 'creativity': 0.2}

    # 2. Temperature schedule example
    def temperature_schedule(step: int) -> float:
        """Temperature schedule controlling exploration vs. exploitation."""
        # Start high (more exploration), gradually decrease (more exploitation)
        initial_temp = 1.0
        final_temp = 0.1
        decay_steps = 200

        if step >= decay_steps:
            return final_temp

        decay_ratio = step / decay_steps
        return initial_temp * (1 - decay_ratio) + final_temp * decay_ratio

    # 3. Show schedules
    steps = list(range(0, 250, 10))

    print("\n📈 Schedule examples:")

    for step in [0, 50, 100, 150, 200]:
        weights = curriculum_learning_schedule(step)
        temp = temperature_schedule(step)

        print(f"Step {step:3d}: weights {weights}, temperature {temp:.2f}")


def main():
    print("🎯 TRL Advanced Customization Demo")

    choice = input(
        "\nSelect demo: (1) Reward models (2) Training strategies (3) Both: ")

    if choice == "1" or choice == "3":
        demonstrate_reward_models()

    if choice == "2" or choice == "3":
        advanced_training_strategies()

    print("\n✨ Advanced features demo complete")
    print("💡 Tip: In real projects, choose and combine these techniques as needed")


if __name__ == "__main__":
    main()

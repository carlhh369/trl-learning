#!/usr/bin/env python3
"""
Custom training strategy implementations
Demonstrates various advanced training techniques and strategies
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
from datasets import Dataset
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional
import math


class CurriculumLearning:
    """Curriculum learning implementation"""

    def __init__(self):
        self.current_stage = 0
        # Reward threshold to enter next stage
        self.stage_thresholds = [0.3, 0.6, 0.8]

        self.stages = [
            {
                'name': 'Basic Stage',
                'description': 'Learn basic response formats and polite expressions',
                'reward_weights': {'politeness': 0.8, 'length': 0.2, 'coherence': 0.0},
                'data_complexity': 'simple'
            },
            {
                'name': 'Intermediate Stage',
                'description': 'Improve coherence and information content of responses',
                'reward_weights': {'politeness': 0.3, 'length': 0.2, 'coherence': 0.5},
                'data_complexity': 'medium'
            },
            {
                'name': 'Advanced Stage',
                'description': 'Generate creative and in-depth responses',
                'reward_weights': {'politeness': 0.2, 'length': 0.1, 'coherence': 0.3, 'creativity': 0.4},
                'data_complexity': 'complex'
            }
        ]

    def should_advance_stage(self, recent_rewards: List[float]) -> bool:
        """Determine whether to advance to the next stage"""
        if self.current_stage >= len(self.stage_thresholds):
            return False

        if len(recent_rewards) < 10:
            return False

        avg_reward = np.mean(recent_rewards[-10:])
        threshold = self.stage_thresholds[self.current_stage]

        return avg_reward >= threshold

    def advance_stage(self):
        """Advance to the next stage"""
        if self.current_stage < len(self.stages) - 1:
            self.current_stage += 1
            print(f"🎓 Entered {self.stages[self.current_stage]['name']}")
            print(f"   {self.stages[self.current_stage]['description']}")

    def get_current_stage_info(self) -> Dict:
        """Get current stage info"""
        return self.stages[self.current_stage]

    def compute_stage_reward(self, texts: List[str]) -> List[float]:
        """Compute rewards based on the current stage"""
        stage_info = self.get_current_stage_info()
        weights = stage_info['reward_weights']

        # Compute scores for each dimension
        politeness_scores = self._compute_politeness(texts)
        length_scores = self._compute_length_score(texts)
        coherence_scores = self._compute_coherence(texts)
        creativity_scores = self._compute_creativity(
            texts) if 'creativity' in weights else [0] * len(texts)

        # Weighted average
        final_rewards = []
        for p, l, c, cr in zip(politeness_scores, length_scores, coherence_scores, creativity_scores):
            reward = (
                weights.get('politeness', 0) * p +
                weights.get('length', 0) * l +
                weights.get('coherence', 0) * c +
                weights.get('creativity', 0) * cr
            )
            final_rewards.append(reward)

        return final_rewards

    def _compute_politeness(self, texts: List[str]) -> List[float]:
        """Compute politeness"""
        polite_words = ['please', 'thank you', 'thanks',
                        'hello', 'hi', 'sorry', 'excuse me']
        scores = []

        for text in texts:
            score = 0.5  # base score
            text_lower = text.lower()

            for word in polite_words:
                if word in text_lower:
                    score += 0.1

            scores.append(min(1.0, score))

        return scores

    def _compute_length_score(self, texts: List[str]) -> List[float]:
        """Compute length reasonableness"""
        scores = []

        for text in texts:
            length = len(text)

            if 20 <= length <= 100:
                score = 1.0
            elif 10 <= length < 20 or 100 < length <= 150:
                score = 0.7
            elif length < 10:
                score = 0.3
            else:
                score = 0.5

            scores.append(score)

        return scores

    def _compute_coherence(self, texts: List[str]) -> List[float]:
        """Compute coherence"""
        scores = []

        for text in texts:
            # Simple coherence check
            sentences = text.split('.')

            if len(sentences) <= 1:
                score = 0.5
            else:
                # Check connectors between sentences
                connectors = ['therefore', 'so',
                              'however', 'but', 'and', 'moreover']
                connector_count = sum(
                    1 for conn in connectors if conn in text.lower())
                score = min(1.0, 0.3 + connector_count * 0.2)

            scores.append(score)

        return scores

    def _compute_creativity(self, texts: List[str]) -> List[float]:
        """Compute creativity"""
        creative_words = ['innovation', 'unique', 'novel',
                          'imaginative', 'creative', 'innovative', 'original']
        scores = []

        for text in texts:
            score = 0.3  # base creativity score
            text_lower = text.lower()

            # Check creative vocabulary
            for word in creative_words:
                if word in text_lower:
                    score += 0.2

            # Check vocabulary diversity
            words = text.split()
            if len(words) > 0:
                unique_ratio = len(set(words)) / len(words)
                score += unique_ratio * 0.3

            scores.append(min(1.0, score))

        return scores


class OnlineRewardLearning:
    """Online reward learning"""

    def __init__(self):
        self.reward_buffer = []
        self.quality_buffer = []
        self.learning_rate = 0.01

        # Learnable reward weights
        self.learned_weights = {
            'length': 0.3,
            'sentiment': 0.3,
            'coherence': 0.4
        }

    def update_reward_function(self, texts: List[str], human_scores: List[float]):
        """Update reward function based on human feedback"""

        # Predict current reward function outputs
        predicted_scores = self.compute_learned_rewards(texts)

        # Compute prediction error
        errors = [h - p for h, p in zip(human_scores, predicted_scores)]

        # Update weights (simple gradient descent)
        features = self._extract_features(texts)

        for i, error in enumerate(errors):
            for feature_name, feature_value in features[i].items():
                if feature_name in self.learned_weights:
                    self.learned_weights[feature_name] += self.learning_rate * \
                        error * feature_value

        # Normalize weights
        total_weight = sum(self.learned_weights.values())
        for key in self.learned_weights:
            self.learned_weights[key] /= total_weight

        print(f"🔄 Reward weight updated: {self.learned_weights}")

    def _extract_features(self, texts: List[str]) -> List[Dict[str, float]]:
        """Extract text features"""
        features_list = []

        for text in texts:
            features = {
                'length': min(1.0, len(text) / 100),  # normalized length
                'sentiment': self._simple_sentiment(text),
                'coherence': self._simple_coherence(text)
            }
            features_list.append(features)

        return features_list

    def _simple_sentiment(self, text: str) -> float:
        """Simple sentiment analysis"""
        positive_words = ['good', 'great',
                          'excellent', 'like', 'happy', 'nice']
        negative_words = ['bad', 'poor', 'awful', 'terrible', 'hate']

        pos_count = sum(1 for word in positive_words if word in text.lower())
        neg_count = sum(1 for word in negative_words if word in text.lower())

        return (pos_count - neg_count + 1) / 2  # Normalize to 0-1

    def _simple_coherence(self, text: str) -> float:
        """Simple coherence evaluation"""
        sentences = text.split('.')
        if len(sentences) <= 1:
            return 0.5

        # Check connectors
        connectors = ['therefore', 'so', 'however', 'but']
        connector_count = sum(1 for conn in connectors if conn in text.lower())
        return min(1.0, connector_count / max(1, len(sentences)))

    def compute_learned_rewards(self, texts: List[str]) -> List[float]:
        """Compute rewards using learned weights"""
        features_list = self._extract_features(texts)
        rewards = []

        for features in features_list:
            reward = sum(
                self.learned_weights[name] * value
                for name, value in features.items()
                if name in self.learned_weights
            )
            rewards.append(reward)

        return rewards


def demonstrate_curriculum_learning():
    """Demonstrate curriculum learning effects"""

    print("🎓 Curriculum learning demo")

    curriculum = CurriculumLearning()

    # Simulate training process
    all_rewards = []
    stage_changes = []

    for step in range(100):
        # Simulate a batch of rewards
        batch_rewards = np.random.normal(0.4 + step * 0.003, 0.1, 5)
        batch_rewards = [max(0, min(1, r)) for r in batch_rewards]
        all_rewards.extend(batch_rewards)

        # Check stage advancement
        if curriculum.should_advance_stage(all_rewards):
            stage_changes.append(step)
            curriculum.advance_stage()

    # Plot learning curves
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    # Moving average
    window_size = 10
    moving_avg = []
    for i in range(len(all_rewards)):
        start_idx = max(0, i - window_size + 1)
        moving_avg.append(np.mean(all_rewards[start_idx:i+1]))

    plt.plot(moving_avg)
    for change_step in stage_changes:
        plt.axvline(x=change_step*5, color='red', linestyle='--', alpha=0.7)
    plt.title('Curriculum Learning Reward Curve')
    plt.xlabel('Training Steps')
    plt.ylabel('Average Reward')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    stage_names = [stage['name'] for stage in curriculum.stages]
    stage_counts = [0] * len(stage_names)

    current_stage = 0
    for step in range(100):
        if step in [s//5 for s in stage_changes]:
            current_stage += 1
        if current_stage < len(stage_counts):
            stage_counts[current_stage] += 1

    plt.bar(stage_names, stage_counts)
    plt.title('Training Steps per Stage')
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

    print("📊 Curriculum learning visualization complete")


def main():
    print("🎯 Advanced training strategies demo")

    while True:
        print("\nChoose a demo:")
        print("1. Reward model comparison")
        print("2. Curriculum learning strategy")
        print("3. Online reward learning")
        print("4. Exit")

        choice = input("Please choose (1-4): ")

        if choice == "1":
            from scripts.advanced_reward_models import demonstrate_reward_models
            demonstrate_reward_models()
        elif choice == "2":
            demonstrate_curriculum_learning()
        elif choice == "3":
            online_learner = OnlineRewardLearning()

            # Demonstrate online learning
            sample_texts = [
                "This is a very good answer.",
                "Answer answer answer.",
                "I think this question is interesting."
            ]
            human_feedback = [0.8, 0.2, 0.7]  # Simulated human scores

            print("Initial weights:", online_learner.learned_weights)
            online_learner.update_reward_function(sample_texts, human_feedback)
            print("Updated weights:", online_learner.learned_weights)

        elif choice == "4":
            break
        else:
            print("❌ Invalid choice")


if __name__ == "__main__":
    main()

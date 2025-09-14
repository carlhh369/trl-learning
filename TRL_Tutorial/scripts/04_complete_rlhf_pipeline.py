#!/usr/bin/env python3
"""
Complete RLHF training pipeline example
Demonstrates the full flow from SFT to Reward Model training to PPO
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead


class RewardModel(nn.Module):
    """A simple reward model that produces a scalar reward for a given text."""

    def __init__(self, base_model: str = "gpt2"):
        super().__init__()
        # Use the base transformer model (no LM head) for embeddings
        self.backbone = AutoModel.from_pretrained(base_model)
        hidden_size = self.backbone.config.hidden_size
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        outputs = self.backbone(input_ids=input_ids,
                                attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state  # [B, T, H]
        if attention_mask is None:
            # Mean-pool across sequence length
            pooled = last_hidden.mean(dim=1)
        else:
            # Masked mean pooling
            mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
            summed = (last_hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            pooled = summed / counts
        rewards = self.value_head(pooled)  # [B, 1]
        return rewards


class RLHFPipeline:
    """Complete RLHF training pipeline."""

    def __init__(self, base_model: str = "gpt2"):
        self.base_model = base_model
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def create_sft_dataset(self):
        """Create a supervised fine-tuning dataset."""

        sft_data = [
            {
                "instruction": "Write a poem about friendship",
                "response": (
                    "Friendship is like a spring breeze, warming every heart.\n"
                    "When we stay sincere for long, true bonds show in trials."
                ),
            },
            {
                "instruction": "Explain what machine learning is",
                "response": (
                    "Machine learning is an AI technique that allows computers to learn "
                    "and improve from data without explicit programming."
                ),
            },
            {
                "instruction": "Give me some tips for learning programming",
                "response": (
                    "Start with basic syntax, practice a lot, join open-source projects, "
                    "and keep a daily coding habit."
                ),
            },
            {
                "instruction": "Describe an ideal work environment",
                "response": (
                    "An ideal work environment has a positive team culture, ample learning "
                    "opportunities, reasonable workload, and room to grow."
                ),
            },
            {
                "instruction": "Recommend some healthy lifestyle habits",
                "response": (
                    "Maintain a regular schedule, eat a balanced diet, exercise moderately, "
                    "sleep well, and keep a positive mindset."
                ),
            },
        ] * 20  # Duplicate to create more samples

        # Format into a dialogue-like text
        formatted_data = []
        for item in sft_data:
            text = f"Instruction: {item['instruction']}\nResponse: {item['response']}{self.tokenizer.eos_token}"
            formatted_data.append({"text": text})

        return Dataset.from_list(formatted_data)

    def run_sft(self):
        """Run Supervised Fine-Tuning (SFT)."""

        print("🎯 Stage 1: Supervised Fine-Tuning (SFT)")

        # Prepare data
        dataset = self.create_sft_dataset()

        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )

        tokenized_dataset = dataset.map(tokenize_function, batched=True)

        # Load model
        model = AutoModelForCausalLM.from_pretrained(self.base_model)
        model.resize_token_embeddings(len(self.tokenizer))

        # Training arguments
        training_args = TrainingArguments(
            output_dir="./models/sft_model",
            overwrite_output_dir=True,
            num_train_epochs=2,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            warmup_steps=10,
            logging_steps=5,
            save_steps=50,
            save_strategy="epoch",
            report_to=None,
            dataloader_drop_last=True,
        )

        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )

        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
        )

        # Train
        print("🚀 Starting SFT training...")
        trainer.train()

        # Save model
        trainer.save_model()
        self.tokenizer.save_pretrained("./models/sft_model")

        print("✅ SFT training complete")
        return "./models/sft_model"

    def create_preference_dataset(self):
        """Create a preference dataset for reward model training."""

        preference_data = [
            {
                "prompt": "Write a poem about friendship",
                "chosen": (
                    "Friendship is like a spring breeze, warming every heart.\n"
                    "When we stay sincere for long, true bonds show in trials."
                ),
                "rejected": "Poem poem poem poem poem.",
            },
            {
                "prompt": "Explain what machine learning is",
                "chosen": "Machine learning is an AI technique that enables computers to learn from data.",
                "rejected": "Machine learning is machine learning machine learning.",
            },
            {
                "prompt": "Give me some study tips",
                "chosen": "Make a plan, practice consistently, and reflect on what you learn.",
                "rejected": "Study study study study study.",
            },
            {
                "prompt": "Describe your ideal vacation",
                "chosen": "An ideal vacation is relaxing with family and friends while exploring new places.",
                "rejected": "Vacation vacation vacation vacation.",
            },
            {
                "prompt": "What are the elements of a healthy lifestyle",
                "chosen": "Regular schedule, balanced diet, moderate exercise, and a positive mindset.",
                "rejected": "Health health health health health.",
            },
        ] * 20

        return preference_data

    def train_reward_model(self):
        """Train a reward model."""

        print("🎯 Stage 2: Reward Model Training")

        # Create preference data
        preference_data = self.create_preference_dataset()

        # Prepare training data
        texts = []
        labels = []

        for item in preference_data:
            prompt = item["prompt"]
            chosen_text = prompt + " " + item["chosen"]
            rejected_text = prompt + " " + item["rejected"]

            texts.extend([chosen_text, rejected_text])
            labels.extend([1.0, 0.0])  # chosen=1, rejected=0

        # Tokenize
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt",
        )

        dataset = Dataset.from_dict(
            {
                "input_ids": encodings["input_ids"],
                "attention_mask": encodings["attention_mask"],
                "labels": labels,
            }
        )

        # Create reward model
        reward_model = RewardModel(self.base_model)

        # Training arguments
        training_args = TrainingArguments(
            output_dir="./models/reward_model",
            num_train_epochs=3,
            per_device_train_batch_size=4,
            logging_steps=10,
            save_strategy="epoch",
            report_to=None,
        )

        # Custom trainer
        class RewardTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                rewards = outputs.squeeze(-1)

                loss = nn.MSELoss()(rewards, torch.tensor(
                    labels, device=rewards.device, dtype=torch.float))

                return (loss, outputs) if return_outputs else loss

        trainer = RewardTrainer(
            model=reward_model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=self.tokenizer,
        )

        print("🚀 Starting reward model training...")
        trainer.train()
        trainer.save_model()

        print("✅ Reward model training complete")
        return reward_model

    def run_ppo_with_reward_model(self, reward_model):
        """Run PPO training using the reward model."""

        print("🎯 Stage 3: PPO Reinforcement Learning")

        # Load SFT model if available
        try:
            model = AutoModelForCausalLMWithValueHead.from_pretrained(
                "./models/sft_model")
        except Exception:
            print("⚠️  SFT model not found, using base model")
            model = AutoModelForCausalLMWithValueHead.from_pretrained(
                self.base_model)

        # PPO configuration
        config = PPOConfig(
            model_name=self.base_model,
            learning_rate=1.41e-5,
            batch_size=4,
            mini_batch_size=2,
            steps=20,
            ppo_epochs=4,
            target_kl=0.1,
        )

        # Build query dataset
        queries = [
            "Write a poem about friendship:",
            "Explain what machine learning is:",
            "Give me some learning advice:",
            "Describe your ideal vacation:",
            "What are the elements of a healthy lifestyle:",
        ] * 10

        query_dataset = Dataset.from_dict({"query": queries})

        # Create PPO trainer
        ppo_trainer = PPOTrainer(
            config=config,
            model=model,
            ref_model=None,
            tokenizer=self.tokenizer,
            dataset=query_dataset,
        )

        def compute_rewards_with_model(texts):
            """Compute rewards using the reward model."""
            rewards = []

            for text in texts:
                encoding = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=128,
                )

                with torch.no_grad():
                    reward = reward_model(**encoding)
                    rewards.append(reward.squeeze().item())

            return rewards

        print("🚀 Starting PPO training...")

        # PPO training loop
        for epoch, batch in enumerate(ppo_trainer.dataloader):
            if epoch >= config.steps:
                break

            print(f"\n--- PPO step {epoch + 1} ---")

            # Generate responses
            query_tensors = batch["input_ids"]
            response_tensors = ppo_trainer.generate(
                query_tensors,
                return_prompt=False,
                max_length=100,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
            )

            # Decode texts
            batch_texts = []
            for i in range(len(response_tensors)):
                query_text = self.tokenizer.decode(
                    query_tensors[i], skip_special_tokens=True)
                response_text = self.tokenizer.decode(
                    response_tensors[i], skip_special_tokens=True)
                full_text = query_text + " " + response_text
                batch_texts.append(full_text)

                if i == 0:  # Show the first sample
                    print(f"Query: {query_text}")
                    print(f"Response: {response_text}")

            # Compute rewards
            rewards = compute_rewards_with_model(batch_texts)
            rewards = [torch.tensor(r) for r in rewards]

            print(
                f"Average reward: {np.mean([r.item() for r in rewards]):.3f}")

            # PPO update
            stats = ppo_trainer.step(query_tensors, response_tensors, rewards)

            if stats:
                print(f"Policy loss: {stats.get('ppo/loss/policy', 'N/A')}")

        print("✅ PPO training complete")

        # Save final model
        model.save_pretrained("./models/rlhf_final_model")
        print("💾 Final model saved")


def main():
    pipeline = RLHFPipeline()

    print("🎯 Complete RLHF Training Pipeline")
    print("This pipeline has three stages:")
    print("1. Supervised Fine-Tuning (SFT)")
    print("2. Reward Model Training (RM)")
    print("3. PPO Reinforcement Learning (RL)")

    choice = input("\nChoose mode: (1) Full pipeline (2) Single stage: ")

    if choice == "1":
        print("\n🚀 Running full RLHF pipeline...")

        # Stage 1: SFT
        _ = pipeline.run_sft()

        # Stage 2: Reward model
        reward_model = pipeline.train_reward_model()

        # Stage 3: PPO
        pipeline.run_ppo_with_reward_model(reward_model)

        print("\n🎉 Full RLHF pipeline finished!")

    elif choice == "2":
        stage = input("Choose stage: (1) SFT (2) Reward Model (3) PPO: ")

        if stage == "1":
            pipeline.run_sft()
        elif stage == "2":
            _ = pipeline.train_reward_model()
        elif stage == "3":
            # Need to load a trained reward model first
            try:
                # If you have saved a reward model, load it here
                reward_model = RewardModel(pipeline.base_model)
                state_path = "./models/reward_model/pytorch_model.bin"
                if os.path.exists(state_path):
                    reward_model.load_state_dict(
                        torch.load(state_path, map_location="cpu"))
                else:
                    print(
                        "⚠️  Saved reward model not found, using randomly initialized reward model")
                pipeline.run_ppo_with_reward_model(reward_model)
            except Exception as e:
                print(f"❌ Failed to load reward model: {e}")
                print("Please train the reward model first")
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()

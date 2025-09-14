#!/usr/bin/env python3
"""
Reward Model Training Example
Demonstrates how to train a simple reward model to evaluate text quality
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, Trainer, TrainingArguments
from datasets import Dataset
import numpy as np
from sklearn.metrics import accuracy_score


class RewardModel(nn.Module):
    """Simple reward model"""

    def __init__(self, model_name="gpt2"):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.reward_head = nn.Linear(self.backbone.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.backbone(input_ids=input_ids,
                                attention_mask=attention_mask)
        # Use the last token's hidden state
        last_hidden_state = outputs.last_hidden_state[:, -1, :]
        reward = self.reward_head(last_hidden_state)
        return reward


def create_preference_dataset():
    """Create a preference comparison dataset"""

    # Example data: Each sample contains chosen (good reply) and rejected (bad reply)
    data = [
        {
            "prompt": "The weather is great today,",
            "chosen": "I want to go for a walk and enjoy the beautiful sunshine.",
            "rejected": "Uh uh uh uh uh uh uh uh uh uh."
        },
        {
            "prompt": "Recommend a good book:",
            "chosen": "I recommend 'The Three-Body Problem'. It's an excellent sci-fi novel with an engaging plot.",
            "rejected": "Book book book book book book book book book."
        },
        {
            "prompt": "Explain what AI is:",
            "chosen": "AI stands for artificial intelligence; it refers to computer systems that simulate human intelligence.",
            "rejected": "AI is AI, AI is AI."
        },
        {
            "prompt": "Give a health tip:",
            "chosen": "It's recommended to exercise daily, eat a balanced diet, and get sufficient sleep.",
            "rejected": "Eat eat eat, sleep sleep sleep, play play play."
        },
        {
            "prompt": "Describe spring:",
            "chosen": "Spring is when everything comes back to life, flowers bloom, and warm sunlight shines on the earth.",
            "rejected": "Spring is just spring spring spring spring."
        }
    ] * 20  # Repeat to create more samples

    return data


def prepare_training_data(preference_data, tokenizer):
    """Prepare training data"""

    all_texts = []
    all_labels = []

    for item in preference_data:
        prompt = item["prompt"]
        chosen = prompt + item["chosen"]
        rejected = prompt + item["rejected"]

        all_texts.extend([chosen, rejected])
        all_labels.extend([1.0, 0.0])  # chosen=1, rejected=0

    # Tokenize
    encodings = tokenizer(
        all_texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )

    return Dataset.from_dict({
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels": all_labels
    })


class RewardTrainer(Trainer):
    """Custom reward model trainer"""

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        rewards = outputs.squeeze(-1)

        # Use MSE loss
        loss = nn.MSELoss()(rewards, torch.tensor(
            labels, device=rewards.device, dtype=torch.float))

        return (loss, outputs) if return_outputs else loss


def train_reward_model():
    """Train the reward model"""

    print("🎯 Starting reward model training...")

    # 1. Prepare data
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    preference_data = create_preference_dataset()
    train_dataset = prepare_training_data(preference_data, tokenizer)

    print(f"Training dataset size: {len(train_dataset)}")

    # 2. Create model
    model = RewardModel("gpt2")

    # 3. Training arguments
    training_args = TrainingArguments(
        output_dir="./models/reward_model",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        warmup_steps=10,
        logging_steps=10,
        save_steps=100,
        evaluation_strategy="no",
        save_strategy="epoch",
        load_best_model_at_end=False,
        report_to=None,  # no wandb
    )

    # 4. Create trainer
    trainer = RewardTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    # 5. Start training
    print("🚀 Start training...")
    trainer.train()

    # 6. Save model
    trainer.save_model()
    print("💾 Reward model saved")

    return model, tokenizer


def test_reward_model():
    """Test the trained reward model"""

    try:
        print("🧪 Testing reward model...")

        # Load model
        tokenizer = AutoTokenizer.from_pretrained("./models/reward_model")
        model = RewardModel()
        model.load_state_dict(torch.load(
            "./models/reward_model/pytorch_model.bin"))
        model.eval()

        # Test samples
        test_texts = [
            "The weather is great today, I want to go for a walk.",  # good reply
            "Uh uh uh uh uh uh uh.",                                # bad reply
            "This is a meaningful answer.",                          # medium reply
        ]

        print("\nReward model scores:")
        for text in test_texts:
            encoding = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            )

            with torch.no_grad():
                reward = model(**encoding)
                print(f"'{text}' -> Reward: {reward.item():.3f}")

    except Exception as e:
        print(f"❌ Test failed: {e}")
        print("Please run training first")


def main():
    print("🎯 Reward Model Training Example")

    choice = input(
        "Choose an action: (1) Train reward model (2) Test existing model: ")

    if choice == "1":
        train_reward_model()
        print("\nTraining complete, you can run tests now")
    elif choice == "2":
        test_reward_model()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()

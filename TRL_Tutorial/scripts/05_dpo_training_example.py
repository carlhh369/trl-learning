#!/usr/bin/env python3
"""
DPO Training Example
Demonstrates how to use TRL for DPO (Direct Preference Optimization) training
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import DPOTrainer, DPOConfig
from datasets import Dataset
import json


def create_dpo_dataset():
    """Create a DPO training dataset"""

    # DPO requires preference pairs: chosen vs rejected
    dpo_data = [
        {
            "prompt": "Explain what deep learning is",
            "chosen": "Deep learning is a branch of machine learning that uses multi-layer neural networks to simulate the human brain's learning process, automatically extracting features and patterns from data.",
            "rejected": "Deep learning is just very deep learning, the kind of learning that is very very deep."
        },
        {
            "prompt": "Recommend a programming book",
            "chosen": "I recommend 'Python Programming: From Beginner to Practice'. The book has a clear structure with rich examples, suitable for beginners to learn Python systematically.",
            "rejected": "Book book book, recommend book book book book book."
        },
        {
            "prompt": "How to maintain a healthy lifestyle",
            "chosen": "To stay healthy: 1) Keep a regular schedule, go to bed early and wake up early; 2) Balanced diet, eat more vegetables and fruits; 3) Exercise moderately, at least 150 minutes per week; 4) Manage stress and maintain a good mindset.",
            "rejected": "Health is health health health health health."
        },
        {
            "prompt": "Describe your ideal job",
            "chosen": "An ideal job should be challenging with growth opportunities, a collaborative team environment, a balance between work and life, and make a positive contribution to society.",
            "rejected": "Work work work work work work work work."
        },
        {
            "prompt": "Learning advice for beginners",
            "chosen": "For beginners: set clear goals, stay patient and consistent, practice more and theorize less, proactively seek help when stuck, and establish good learning habits.",
            "rejected": "Learn learn learn learn learn learn learn learn learn."
        }
    ] * 20  # Repeat to create more samples

    return dpo_data


def format_dpo_data(data, tokenizer):
    """Format DPO data"""

    formatted_data = []

    for item in data:
        # Data format expected by DPOTrainer
        formatted_item = {
            "prompt": item["prompt"],
            "chosen": item["chosen"],
            "rejected": item["rejected"]
        }
        formatted_data.append(formatted_item)

    return Dataset.from_list(formatted_data)


def train_dpo_model():
    """Train a DPO model"""

    print("🎯 Starting DPO training")

    # 1. Prepare model and tokenizer
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    # 2. Prepare data
    raw_data = create_dpo_dataset()
    train_dataset = format_dpo_data(raw_data, tokenizer)

    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Sample data: {train_dataset[0]}")

    # 3. DPO configuration
    training_args = TrainingArguments(
        output_dir="./models/dpo_model",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        warmup_steps=10,
        logging_steps=5,
        save_steps=50,
        save_strategy="epoch",
        evaluation_strategy="no",
        report_to=None,
        remove_unused_columns=False,
        dataloader_drop_last=True,
    )

    # 4. Create DPO trainer
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,  # Use model copy as reference
        args=training_args,
        beta=0.1,  # DPO temperature parameter
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        max_length=128,
        max_prompt_length=64,
    )

    print("🚀 Training DPO...")

    # 5. Train
    dpo_trainer.train()

    # 6. Save model
    dpo_trainer.save_model()
    tokenizer.save_pretrained("./models/dpo_model")

    print("✅ DPO training complete")
    print("💾 Model saved to ./models/dpo_model")


def test_dpo_model():
    """Test model after DPO training"""

    try:
        print("🧪 Testing DPO model...")

        # Load model
        tokenizer = AutoTokenizer.from_pretrained("./models/dpo_model")
        model = AutoModelForCausalLM.from_pretrained("./models/dpo_model")

        test_prompts = [
            "Explain what deep learning is",
            "Recommend a programming book",
            "How to maintain a healthy lifestyle",
            "Learning advice for beginners"
        ]

        print("\n🎯 DPO model generation results:")
        print("=" * 50)

        for prompt in test_prompts:
            inputs = tokenizer.encode(prompt, return_tensors="pt")

            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_length=100,
                    do_sample=True,
                    top_p=0.9,
                    temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id
                )

            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_part = response[len(prompt):].strip()

            print(f"\nPrompt: {prompt}")
            print(f"Response: {generated_part}")
            print("-" * 30)

    except Exception as e:
        print(f"❌ Test failed: {e}")
        print("Please run DPO training first")


def compare_with_original():
    """Compare differences before and after DPO training"""

    print("🔍 Compare original model vs DPO model")

    # Load original model
    original_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    original_model = AutoModelForCausalLM.from_pretrained("gpt2")

    if original_tokenizer.pad_token is None:
        original_tokenizer.pad_token = original_tokenizer.eos_token

    try:
        # Load DPO model
        dpo_tokenizer = AutoTokenizer.from_pretrained("./models/dpo_model")
        dpo_model = AutoModelForCausalLM.from_pretrained("./models/dpo_model")

        test_prompt = "Learning advice for beginners"

        print(f"\nTest prompt: '{test_prompt}'")
        print("=" * 60)

        # Original model generation
        inputs = original_tokenizer.encode(test_prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = original_model.generate(
                inputs, max_length=80, do_sample=True,
                top_p=0.9, temperature=0.7,
                pad_token_id=original_tokenizer.pad_token_id
            )
        original_response = original_tokenizer.decode(
            outputs[0], skip_special_tokens=True)

        # DPO model generation
        inputs = dpo_tokenizer.encode(test_prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = dpo_model.generate(
                inputs, max_length=80, do_sample=True,
                top_p=0.9, temperature=0.7,
                pad_token_id=dpo_tokenizer.pad_token_id
            )
        dpo_response = dpo_tokenizer.decode(
            outputs[0], skip_special_tokens=True)

        print("📖 Original GPT2:")
        print(original_response[len(test_prompt):].strip())

        print("\n🎯 After DPO training:")
        print(dpo_response[len(test_prompt):].strip())

    except Exception as e:
        print(f"❌ Comparison failed: {e}")
        print("Please train the DPO model first")


def main():
    print("🎯 DPO (Direct Preference Optimization) Example")

    while True:
        print("\nChoose an action:")
        print("1. Train DPO model")
        print("2. Test DPO model")
        print("3. Compare performance before/after training")
        print("4. Exit")

        choice = input("Please choose (1-4): ")

        if choice == "1":
            train_dpo_model()
        elif choice == "2":
            test_dpo_model()
        elif choice == "3":
            compare_with_original()
        elif choice == "4":
            print("👋 Exit")
            break
        else:
            print("❌ Invalid choice")


if __name__ == "__main__":
    main()

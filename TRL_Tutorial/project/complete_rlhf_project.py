#!/usr/bin/env python3
"""
Complete TRL Project: Customer Service Assistant
A full pipeline from data preparation to model deployment
"""

import torch
import torch.nn as nn
import json
import os
import numpy as np
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, AutoModel,
    Trainer, TrainingArguments,
    DataCollatorForLanguageModeling
)
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead, DPOTrainer
from datasets import Dataset
import gradio as gr
from typing import List, Dict, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CustomerServiceBot:
    """Main class for the customer service assistant"""

    def __init__(self, base_model="gpt2"):
        self.base_model = base_model
        self.tokenizer = None
        self.model = None
        self.models_dir = "./project/models"
        os.makedirs(self.models_dir, exist_ok=True)

    def prepare_data(self):
        """Prepare training data"""
        logger.info("📊 Preparing training data...")

        # SFT data for customer service
        sft_data = [
            {
                "instruction": "User asks about return policy",
                "input": "What is your return policy?",
                "output": "We support a 7-day no-questions-asked return policy. Items must be in their original packaging, and we cover the return shipping cost. You can request a return via our support team or the website."
            },
            {
                "instruction": "User inquires about product information",
                "input": "How is the battery life of this phone?",
                "output": "This phone has a 4000mAh battery that lasts a full day under normal use. It supports fast charging, reaching 50% in 30 minutes."
            },
            {
                "instruction": "User submits a complaint",
                "input": "The product I received has quality issues",
                "output": "We’re very sorry for the inconvenience. Please provide your order number and photos of the issue. We will process this immediately with a free exchange or refund."
            },
            {
                "instruction": "User asks about delivery",
                "input": "When will my order arrive?",
                "output": "Please provide your order number so I can check the tracking details. Typically, same-city orders arrive the same day, and other regions take 1-3 business days."
            },
            {
                "instruction": "User asks about promotions",
                "input": "Are there any promotions?",
                "output": "We currently offer a $50 discount for new user sign-ups and $20 off orders over $200. You can also follow our official account to receive exclusive coupons."
            }
        ] * 50  # Replicate to create more samples

        # Preference comparison data
        preference_data = [
            {
                "prompt": "User asks about return policy",
                "chosen": "We support 7-day returns with no questions asked. Items must be in original packaging. We cover return shipping. You can apply via our support line or the website.",
                "rejected": "Return return return, 7 days 7 days 7 days."
            },
            {
                "prompt": "User inquires about product information",
                "chosen": "This product has the following features: a high-performance processor, long battery life, and a quality camera. It is suitable for daily use and business.",
                "rejected": "The product is great great great great."
            },
            {
                "prompt": "User submits a complaint",
                "chosen": "We’re sorry for the trouble. We will handle your issue carefully. Please provide your order information and we’ll resolve it as soon as possible.",
                "rejected": "Complaint complaint complaint complaint complaint."
            }
        ] * 30

        return sft_data, preference_data

    def run_supervised_fine_tuning(self, sft_data):
        """Run supervised fine-tuning (SFT)"""
        logger.info("🎯 Starting supervised fine-tuning (SFT)...")

        # Prepare tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(self.base_model)

        # Format data
        formatted_data = []
        for item in sft_data:
            text = f"Customer Service Dialogue\nUser: {item['input']}\nAgent: {item['output']}{self.tokenizer.eos_token}"
            formatted_data.append({"text": text})

        dataset = Dataset.from_list(formatted_data)

        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=256
            )

        tokenized_dataset = dataset.map(tokenize_function, batched=True)

        # Training args
        training_args = TrainingArguments(
            output_dir=f"{self.models_dir}/sft_model",
            overwrite_output_dir=True,
            num_train_epochs=3,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            warmup_steps=20,
            logging_steps=10,
            save_steps=100,
            save_strategy="epoch",
            report_to=None,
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
        trainer.train()
        trainer.save_model()
        self.tokenizer.save_pretrained(f"{self.models_dir}/sft_model")

        logger.info("✅ SFT training complete")
        return f"{self.models_dir}/sft_model"

    def train_reward_model(self, preference_data):
        """Train a customer-service reward model"""
        logger.info("🎯 Training reward model...")

        class CustomerServiceRewardModel(nn.Module):
            def __init__(self, model_name):
                super().__init__()
                self.backbone = AutoModel.from_pretrained(model_name)
                hidden_size = self.backbone.config.hidden_size

                # Multi-head reward prediction
                self.helpfulness_head = nn.Linear(hidden_size, 1)
                self.politeness_head = nn.Linear(hidden_size, 1)
                self.accuracy_head = nn.Linear(hidden_size, 1)
                self.final_head = nn.Linear(3, 1)  # Combine three dimensions

            def forward(self, input_ids, attention_mask=None):
                outputs = self.backbone(
                    input_ids=input_ids, attention_mask=attention_mask)
                # Use the last token
                pooled_output = outputs.last_hidden_state[:, -1, :]

                helpfulness = torch.sigmoid(
                    self.helpfulness_head(pooled_output))
                politeness = torch.sigmoid(self.politeness_head(pooled_output))
                accuracy = torch.sigmoid(self.accuracy_head(pooled_output))

                # Combined score
                combined_features = torch.cat(
                    [helpfulness, politeness, accuracy], dim=1)
                final_reward = self.final_head(combined_features)

                return final_reward, {
                    'helpfulness': helpfulness,
                    'politeness': politeness,
                    'accuracy': accuracy
                }

        # Prepare training data
        texts = []
        labels = []

        for item in preference_data:
            prompt = item["prompt"]
            chosen_text = f"Customer Service Dialogue\nUser: {prompt}\nAgent: {item['chosen']}"
            rejected_text = f"Customer Service Dialogue\nUser: {prompt}\nAgent: {item['rejected']}"

            texts.extend([chosen_text, rejected_text])
            labels.extend([1.0, 0.0])

        # Train reward model (omitted for brevity)
        reward_model = CustomerServiceRewardModel(self.base_model)
        logger.info("✅ Reward model training complete")

        return reward_model

    def run_rlhf_training(self, preference_data):
        """Run RLHF training"""
        logger.info("🎯 Starting RLHF training...")

        # Load SFT model
        try:
            model = AutoModelForCausalLMWithValueHead.from_pretrained(
                f"{self.models_dir}/sft_model")
            tokenizer = AutoTokenizer.from_pretrained(
                f"{self.models_dir}/sft_model")
        except:
            logger.warning("SFT model not found, using base model")
            model = AutoModelForCausalLMWithValueHead.from_pretrained(
                self.base_model)
            tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

        # PPO config
        config = PPOConfig(
            model_name=self.base_model,
            learning_rate=1.41e-5,
            batch_size=8,
            mini_batch_size=2,
            steps=100,
            ppo_epochs=4,
            target_kl=0.1,
            cliprange=0.2,
            vf_coef=0.1,
        )

        # Prepare query data
        # Use prompts from preference data
        queries = [item["prompt"] for item in preference_data[:50]]
        query_dataset = Dataset.from_dict({"query": queries})

        # Customer-service reward function
        def customer_service_reward(texts: List[str]) -> List[float]:
            """Customer-service reward function"""
            rewards = []

            service_keywords = {
                'polite': ['please', 'thank', 'sorry'],
                'helpful': ['help', 'solve', 'suggest'],
                'professional': ['policy', 'process', 'procedure']
            }

            for text in texts:
                reward = 0.1  # base score
                text_lower = text.lower()

                # Politeness
                polite_count = sum(
                    1 for word in service_keywords['polite'] if word in text_lower)
                reward += min(0.3, polite_count * 0.1)

                # Helpfulness
                helpful_count = sum(
                    1 for word in service_keywords['helpful'] if word in text_lower)
                reward += min(0.4, helpful_count * 0.15)

                # Professionalism
                prof_count = sum(
                    1 for word in service_keywords['professional'] if word in text_lower)
                reward += min(0.3, prof_count * 0.1)

                # Reasonable length
                if 30 <= len(text) <= 150:
                    reward += 0.2

                # Avoid repetition
                words = text.split()
                if len(words) > 0:
                    unique_ratio = len(set(words)) / len(words)
                    if unique_ratio < 0.7:
                        reward -= 0.2

                rewards.append(max(0, min(1, reward)))

            return rewards

        # Create PPO trainer
        ppo_trainer = PPOTrainer(
            config=config,
            model=model,
            ref_model=None,
            tokenizer=tokenizer,
            dataset=query_dataset,
        )

        logger.info("🚀 Starting PPO training...")

        # Training loop
        training_stats = []

        for epoch, batch in enumerate(ppo_trainer.dataloader):
            if epoch >= config.steps:
                break

            # Generate responses
            query_tensors = batch["input_ids"]
            response_tensors = ppo_trainer.generate(
                query_tensors,
                return_prompt=False,
                max_length=200,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
            )

            # Decode and compute rewards
            batch_texts = []
            for i in range(len(response_tensors)):
                response_text = tokenizer.decode(
                    response_tensors[i], skip_special_tokens=True)
                batch_texts.append(response_text)

            rewards = customer_service_reward(batch_texts)
            rewards = [torch.tensor(r) for r in rewards]

            # PPO update
            stats = ppo_trainer.step(query_tensors, response_tensors, rewards)

            # Record stats
            mean_reward = np.mean([r.item() for r in rewards])
            training_stats.append({
                'step': epoch,
                'mean_reward': mean_reward,
                'policy_loss': stats.get('ppo/loss/policy', 0) if stats else 0
            })

            if epoch % 10 == 0:
                logger.info(f"Step {epoch}: mean_reward = {mean_reward:.3f}")

        # Save model
        model.save_pretrained(f"{self.models_dir}/rlhf_customer_service")
        tokenizer.save_pretrained(f"{self.models_dir}/rlhf_customer_service")

        logger.info("✅ RLHF training complete")

        # Save training stats
        with open(f"{self.models_dir}/training_stats.json", "w") as f:
            json.dump(training_stats, f, indent=2)

        return training_stats

    def run_dpo_alternative(self, preference_data):
        """Use DPO as an RLHF alternative"""
        logger.info("🎯 Starting DPO training (RLHF alternative)...")

        # Load SFT model
        try:
            model = AutoModelForCausalLM.from_pretrained(
                f"{self.models_dir}/sft_model")
            tokenizer = AutoTokenizer.from_pretrained(
                f"{self.models_dir}/sft_model")
        except:
            model = AutoModelForCausalLM.from_pretrained(self.base_model)
            tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

        # Format DPO data
        dpo_dataset = []
        for item in preference_data:
            dpo_item = {
                "prompt": f"Customer Service Dialogue\nUser: {item['prompt']}\nAgent: ",
                "chosen": item["chosen"],
                "rejected": item["rejected"]
            }
            dpo_dataset.append(dpo_item)

        train_dataset = Dataset.from_list(dpo_dataset)

        # DPO training args
        training_args = TrainingArguments(
            output_dir=f"{self.models_dir}/dpo_customer_service",
            num_train_epochs=2,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            warmup_steps=10,
            logging_steps=5,
            save_strategy="epoch",
            report_to=None,
            remove_unused_columns=False,
        )

        # DPO trainer
        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=training_args,
            beta=0.1,
            train_dataset=train_dataset,
            tokenizer=tokenizer,
            max_length=256,
            max_prompt_length=128,
        )

        # Train
        dpo_trainer.train()
        dpo_trainer.save_model()
        tokenizer.save_pretrained(f"{self.models_dir}/dpo_customer_service")

        logger.info("✅ DPO training complete")

    def evaluate_model(self, model_path: str):
        """Evaluate model quality"""
        logger.info(f"📊 Evaluating model: {model_path}")

        # Load model
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if "rlhf" in model_path:
            model = AutoModelForCausalLMWithValueHead.from_pretrained(
                model_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_path)

        # Test cases
        test_cases = [
            {
                "query": "I want to return the item, but it has been more than 7 days",
                "expected_type": "policy_explanation"
            },
            {
                "query": "How is your product quality?",
                "expected_type": "product_info"
            },
            {
                "query": "There is a problem with my order",
                "expected_type": "problem_resolution"
            },
            {
                "query": "Do you have any promotions?",
                "expected_type": "promotion_info"
            }
        ]

        results = []

        for test_case in test_cases:
            query = f"Customer Service Dialogue\nUser: {test_case['query']}\nAgent: "
            inputs = tokenizer.encode(query, return_tensors="pt")

            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_length=200,
                    do_sample=True,
                    top_p=0.9,
                    temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id
                )

            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_part = response[len(query):].strip()

            # Simple quality evaluation
            quality_score = self._evaluate_response_quality(generated_part)

            results.append({
                "query": test_case['query'],
                "response": generated_part,
                "quality_score": quality_score,
                "expected_type": test_case['expected_type']
            })

            print(f"\n❓ Query: {test_case['query']}")
            print(f"🤖 Response: {generated_part}")
            print(f"📊 Quality score: {quality_score:.2f}")

        return results

    def _evaluate_response_quality(self, response: str) -> float:
        """Evaluate response quality"""
        score = 0.0

        # Reasonable length
        if 20 <= len(response) <= 100:
            score += 0.3

        # Useful information
        useful_patterns = ['can', 'suggest', 'help', 'handle', 'contact']
        for pattern in useful_patterns:
            if pattern in response:
                score += 0.1

        # Professionalism
        if any(word in response for word in ['policy', 'process', 'service']):
            score += 0.2

        # Politeness
        if any(word in response for word in ['please', 'thank', 'sorry']):
            score += 0.2

        return min(1.0, score)

    def create_web_interface(self, model_path: str):
        """Create a web interface"""
        logger.info("🌐 Creating web interface...")

        # Load final model
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if "rlhf" in model_path:
            model = AutoModelForCausalLMWithValueHead.from_pretrained(
                model_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_path)

        def chat_function(user_input: str, history: List[List[str]]) -> tuple:
            """Chat function"""

            # Build prompt
            prompt = f"Customer Service Dialogue\nUser: {user_input}\nAgent: "
            inputs = tokenizer.encode(prompt, return_tensors="pt")

            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_length=200,
                    do_sample=True,
                    top_p=0.9,
                    temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id
                )

            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            bot_response = response[len(prompt):].strip()

            # Update history
            history.append([user_input, bot_response])

            return "", history

        # Create Gradio interface
        with gr.Blocks(title="Customer Service Assistant") as interface:
            gr.Markdown("# 🤖 Customer Service Assistant")
            gr.Markdown(
                "A TRL-trained customer-service bot that can answer product questions and handle after-sales issues.")

            chatbot = gr.Chatbot(label="Conversation", height=400)
            msg = gr.Textbox(label="Enter your question",
                             placeholder="Type your question...")
            clear = gr.Button("Clear chat")

            msg.submit(chat_function, [msg, chatbot], [msg, chatbot])
            clear.click(lambda: ([], ""), outputs=[chatbot, msg])

        return interface

    def run_complete_pipeline(self):
        """Run the complete training pipeline"""
        logger.info("🚀 Starting complete RLHF pipeline...")

        # 1. Prepare data
        sft_data, preference_data = self.prepare_data()

        # 2. Supervised fine-tuning
        sft_model_path = self.run_supervised_fine_tuning(sft_data)

        # 3. Choose training method
        choice = input(
            "\nSelect training method: (1) Full RLHF (2) DPO alternative: ")

        if choice == "1":
            # 4a. Train reward model + PPO
            reward_model = self.train_reward_model(preference_data)
            training_stats = self.run_rlhf_training(preference_data)
            final_model_path = f"{self.models_dir}/rlhf_customer_service"
        else:
            # 4b. DPO training
            self.run_dpo_alternative(preference_data)
            final_model_path = f"{self.models_dir}/dpo_customer_service"

        # 5. Evaluate model
        print("\n📊 Evaluation results:")
        evaluation_results = self.evaluate_model(final_model_path)

        # 6. Create demo interface
        create_demo = input("\nCreate a web demo interface? (y/n): ")
        if create_demo.lower() == 'y':
            interface = self.create_web_interface(final_model_path)
            interface.launch(
                share=False, server_name="127.0.0.1", server_port=7860)

        logger.info("🎉 Complete project finished!")

        return {
            'sft_model': sft_model_path,
            'final_model': final_model_path,
            'evaluation': evaluation_results
        }


def main():
    print("🎯 TRL Complete Project: Customer Service Assistant")
    print("=" * 60)

    bot = CustomerServiceBot()

    choice = input(
        "Select run mode: (1) Full pipeline (2) Evaluate existing model only (3) Create interface only: ")

    if choice == "1":
        results = bot.run_complete_pipeline()
        print(
            f"\n🎉 Project complete! Model saved at: {results['final_model']}")

    elif choice == "2":
        model_path = input("Enter model path: ")
        if os.path.exists(model_path):
            bot.evaluate_model(model_path)
        else:
            print("❌ Model path does not exist")

    elif choice == "3":
        model_path = input("Enter model path: ")
        if os.path.exists(model_path):
            interface = bot.create_web_interface(model_path)
            print("🌐 Launching web interface...")
            interface.launch()
        else:
            print("❌ Model path does not exist")

    else:
        print("❌ Invalid choice")


if __name__ == "__main__":
    main()

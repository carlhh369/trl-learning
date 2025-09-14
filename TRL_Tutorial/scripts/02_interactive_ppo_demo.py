#!/usr/bin/env python3
"""
Interactive PPO Demo
Let you directly experience model differences before and after PPO training
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import AutoModelForCausalLMWithValueHead

def load_original_model():
    """Load original GPT2 model"""
    print("📚 Loading original GPT2 model...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer

def load_trained_model():
    """Load PPO trained model"""
    try:
        print("🎯 Loading PPO trained model...")
        tokenizer = AutoTokenizer.from_pretrained("./models/ppo_gpt2_simple")
        model = AutoModelForCausalLMWithValueHead.from_pretrained("./models/ppo_gpt2_simple")
        return model, tokenizer
    except Exception as e:
        print(f"❌ Unable to load trained model: {e}")
        print("Please run 01_simple_ppo_example.py first to train the model")
        return None, None

def generate_text(model, tokenizer, prompt, max_length=100):
    """Generate text"""
    inputs = tokenizer.encode(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=max_length,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id
        )
    
    # For models with value head, only take logits part
    if hasattr(model, 'pretrained_model'):
        # For models with value head, directly use generate output
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    else:
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return generated_text

def compare_models():
    """Compare model outputs before and after training"""
    
    # Load models
    original_model, original_tokenizer = load_original_model()
    trained_model, trained_tokenizer = load_trained_model()
    
    if trained_model is None:
        return
    
    test_prompts = [
        "Write a poem about spring: ",
        "Give me a healthy diet suggestion: ",
        "Recommend a good book: ",
        "Describe your ideal vacation: ",
        "Explain what artificial intelligence is: "
    ]
    
    print("\n" + "="*60)
    print("🔍 Model Comparison Test")
    print("="*60)
    
    for i, prompt in enumerate(test_prompts):
        print(f"\n🎯 Test {i+1}: {prompt}")
        print("-" * 50)
        
        # Original model output
        print("📖 Original GPT2 Output:")
        original_output = generate_text(original_model, original_tokenizer, prompt)
        print(original_output[len(prompt):])  # Only show generated part
        
        print("\n🎯 PPO Trained Output:")
        trained_output = generate_text(trained_model, trained_tokenizer, prompt)
        print(trained_output[len(prompt):])  # Only show generated part
        
        print("-" * 50)

def interactive_test():
    """Interactive testing"""
    trained_model, trained_tokenizer = load_trained_model()
    
    if trained_model is None:
        return
    
    print("\n🎮 Interactive Testing Mode")
    print("Enter prompts and the model will generate responses (type 'quit' to exit)")
    
    while True:
        prompt = input("\n💭 Your prompt: ")
        if prompt.lower() == 'quit':
            break
        
        output = generate_text(trained_model, trained_tokenizer, prompt)
        print(f"🤖 Model response: {output[len(prompt):]}")

def main():
    print("🎯 PPO Model Demo Program")
    
    while True:
        print("\nSelect operation:")
        print("1. Compare models before and after training")
        print("2. Interactive testing")
        print("3. Exit")
        
        choice = input("Please choose (1-3): ")
        
        if choice == "1":
            compare_models()
        elif choice == "2":
            interactive_test()
        elif choice == "3":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice, please try again")

if __name__ == "__main__":
    main()
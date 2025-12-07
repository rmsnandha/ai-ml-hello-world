"""
Example 5: Pre-trained Text Generator (GPT-2)
===============================================
Use a real, pre-trained generative AI model (GPT-2)

Technologies used:
- Hugging Face Transformers: Pre-trained models
- GPT-2: OpenAI's text generation model
- Runs completely locally (no API needed!)

Time to run: 30 seconds (first run downloads model ~500MB)
Quality: Much better than Example 4!

NOTE: This requires transformers and torch. Install with:
      pip install torch transformers
"""

try:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    import torch
    import warnings
    import os
    import ssl

    warnings.filterwarnings('ignore')

    # Workaround for SSL certificate issues
    # This disables SSL verification (use only if you trust the source)
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context

    # Alternative: Set environment variable for requests library
    os.environ['CURL_CA_BUNDLE'] = ''
    os.environ['REQUESTS_CA_BUNDLE'] = ''

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


def generate_text_gpt2(prompt, max_length=100, temperature=0.8, num_return=1):
    """Generate text using GPT-2"""
    
    # Load pre-trained model and tokenizer
    print("   Loading GPT-2 model...")
    print("   (First run will download ~500MB model)")
    print()
    
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    
    print("   ✓ Model loaded!")
    print()
    
    # Set padding token
    tokenizer.pad_token = tokenizer.eos_token
    
    # Encode input
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    
    # Generate
    print("   Generating text...")
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=max_length,
            temperature=temperature,
            num_return_sequences=num_return,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode
    generated_texts = []
    for i in range(num_return):
        text = tokenizer.decode(output[i], skip_special_tokens=True)
        generated_texts.append(text)
    
    return generated_texts


def demo_generation():
    """Demo different generation scenarios"""
    
    print()
    print("=" * 70)
    print("EXAMPLE 5: Pre-trained Text Generator (GPT-2)")
    print("=" * 70)
    print()
    print("This uses GPT-2 - a REAL generative AI model by OpenAI!")
    print("(The same technology behind ChatGPT, but smaller)")
    print()
    print("🌟 This is ACTUAL Generative AI - not a toy!")
    print()
    
    if not TRANSFORMERS_AVAILABLE:
        print("⚠️  ERROR: transformers library not installed")
        print()
        print("To run this example, install:")
        print("   pip install torch transformers")
        print()
        return
    
    # Demo prompts
    prompts = [
        ("Story", "Once upon a time, in a land far away,", 150),
        ("Tech", "Artificial intelligence is revolutionizing", 100),
        ("Recipe", "To bake a delicious chocolate cake, first", 120),
        ("Code", "Here's a Python function that", 80),
    ]
    
    print("=" * 70)
    print("DEMO GENERATIONS")
    print("=" * 70)
    print()
    
    for category, prompt, max_len in prompts:
        print(f"📝 Category: {category}")
        print(f"Prompt: \"{prompt}\"")
        print()
        
        generated = generate_text_gpt2(prompt, max_length=max_len, temperature=0.8)
        
        print("Generated Text:")
        print("-" * 70)
        print(generated[0])
        print("-" * 70)
        print()
        print()


def interactive_mode():
    """Let user generate their own text"""
    
    print()
    print("=" * 70)
    print("🎮 INTERACTIVE MODE")
    print("=" * 70)
    print()
    print("Now YOU can generate text with GPT-2!")
    print()
    print("Tips:")
    print("  • Start with clear, specific prompts")
    print("  • Complete sentences work best")
    print("  • Try different topics!")
    print()
    print("Commands:")
    print("  'quit' or 'q' - Exit")
    print("  'examples' - Show example prompts")
    print()
    
    # Load model once for interactive mode
    print("Loading model...")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    print("✓ Ready!")
    print()
    
    example_prompts = [
        "In the year 2050,",
        "The secret to happiness is",
        "Scientists have discovered that",
        "The most important lesson I learned was",
        "To build a successful startup, you need to",
    ]
    
    while True:
        user_input = input("Your prompt: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print()
            print("Thanks for trying the generative AI demo!")
            break
        
        if user_input.lower() == 'examples':
            print()
            print("Example prompts to try:")
            for ex in example_prompts:
                print(f"  • {ex}")
            print()
            continue
        
        if not user_input:
            continue
        
        # Generate
        print()
        print("Generating... (this takes a few seconds)")
        
        input_ids = tokenizer.encode(user_input, return_tensors='pt')
        
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_length=150,
                temperature=0.8,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated = tokenizer.decode(output[0], skip_special_tokens=True)
        
        print()
        print("Generated:")
        print("-" * 70)
        print(generated)
        print("-" * 70)
        print()


def main():
    if not TRANSFORMERS_AVAILABLE:
        print()
        print("=" * 70)
        print("EXAMPLE 5: Pre-trained Text Generator")
        print("=" * 70)
        print()
        print("⚠️  ERROR: Required libraries not installed")
        print()
        print("To run this example, install:")
        print("   pip install torch transformers")
        print()
        return
    
    # Run demo
    demo_generation()
    
    # Ask if user wants interactive mode
    print()
    choice = input("Try interactive mode? (y/n): ").strip().lower()
    if choice == 'y':
        interactive_mode()
    
    print()
    print("=" * 70)
    print("✅ Generative AI Demo Complete!")
    print("=" * 70)
    print()
    print("💡 What you just used:")
    print()
    print("   Model: GPT-2 (117M parameters)")
    print("   Released: 2019 by OpenAI")
    print("   Architecture: Transformer (decoder-only)")
    print("   Training: 40GB of internet text")
    print()
    print("🎯 This is REAL generative AI!")
    print("   • Completely local (no API, no internet needed after download)")
    print("   • Same technology as ChatGPT (but smaller)")
    print("   • Can generate coherent, creative text")
    print("   • Understands context and grammar")
    print()
    print("📊 Comparison with examples:")
    print()
    print("   Example 1: Classical ML      → Classify text")
    print("   Example 3: Neural Network    → Classify text") 
    print("   Example 4: Simple RNN        → Generate text (basic)")
    print("   Example 5: GPT-2            → Generate text (GOOD!) ⭐")
    print()
    print("🚀 Next steps:")
    print("   • Try GPT-2 Medium (355M params) or Large (774M)")
    print("   • Experiment with temperature (0.1-1.5)")
    print("   • Fine-tune on your own data")
    print("   • Try other models: GPT-Neo, LLaMA, Mistral")
    print()
    print("🎓 You now understand generative AI!")
    print()


if __name__ == "__main__":
    main()


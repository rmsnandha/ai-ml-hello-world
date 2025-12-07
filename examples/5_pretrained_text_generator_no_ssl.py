"""
Example 5: Pre-trained Text Generator (GPT-2) - SSL Fix Version
================================================================
Same as Example 5, but with SSL verification disabled for corporate networks

NOTE: This disables SSL verification for downloading the model.
      Safe for learning, but use proper certificates in production.

Install: pip install torch transformers
"""

try:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    import torch
    import warnings
    import ssl
    import os
    warnings.filterwarnings('ignore')
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


# Fix SSL certificate verification issue
def fix_ssl():
    """Disable SSL verification (for corporate networks)"""
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    
    # Also set environment variable for requests library
    os.environ['CURL_CA_BUNDLE'] = ''
    os.environ['REQUESTS_CA_BUNDLE'] = ''


def generate_text_gpt2(prompt, max_length=100, temperature=0.8, num_return=1):
    """Generate text using GPT-2"""
    
    # Load pre-trained model and tokenizer
    print("   Loading GPT-2 model...")
    print("   (First run will download ~500MB model)")
    print()
    
    # Disable SSL verification for download
    fix_ssl()
    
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
    print("EXAMPLE 5: Pre-trained Text Generator (GPT-2) - SSL Fix")
    print("=" * 70)
    print()
    print("This version works with corporate networks/firewalls!")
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
    print("Type 'quit' to exit")
    print()
    
    # Load model once
    print("Loading model...")
    fix_ssl()
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    print("✓ Ready!")
    print()
    
    while True:
        user_input = input("Your prompt: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not user_input:
            continue
        
        print()
        print("Generating...")
        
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


if __name__ == "__main__":
    main()


"""
Example 4: Simple Text Generator (Character-Level RNN)
=======================================================
A simple generative AI that creates text character by character

Technologies used:
- PyTorch: Deep learning framework
- Custom RNN architecture
- Trains on sample text, generates new text

Time to run: 2-3 minutes (training + generation)
Type: Generative AI (creates new content)

NOTE: This requires PyTorch. Install with:
      pip install torch
"""

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import random
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ============================================================================
# Sample Training Text
# ============================================================================

TRAINING_TEXT = """
Once upon a time, there was a curious cat named Whiskers.
Whiskers loved to explore the garden and chase butterflies.
One sunny day, Whiskers discovered a hidden path behind the roses.
The path led to a magical pond where fish could talk.
"Hello, Whiskers!" said a golden fish. "Welcome to our pond!"
Whiskers was amazed. Never before had she seen talking fish.
The fish told stories of ancient cats who ruled the land.
These wise cats had special powers and protected all creatures.
Whiskers listened carefully, learning about courage and kindness.
From that day on, Whiskers visited the pond every morning.
She shared the wisdom with other cats in the neighborhood.
Soon, all the cats became friends and helped each other.
They worked together to make their world a better place.
And they all lived happily ever after.
"""


# ============================================================================
# Character-Level RNN Model
# ============================================================================

class CharRNN(nn.Module):
    """Simple RNN for generating text character by character"""
    
    def __init__(self, vocab_size, hidden_size=128, num_layers=2):
        super(CharRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Embedding: converts character index to vector
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        
        # RNN: learns patterns in sequences
        self.rnn = nn.RNN(hidden_size, hidden_size, num_layers, batch_first=True)
        
        # Output: predicts next character
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden=None):
        # Embed characters
        embedded = self.embedding(x)
        
        # Pass through RNN
        if hidden is None:
            output, hidden = self.rnn(embedded)
        else:
            output, hidden = self.rnn(embedded, hidden)
        
        # Predict next character
        output = self.fc(output)
        
        return output, hidden
    
    def init_hidden(self, batch_size=1):
        """Initialize hidden state"""
        return torch.zeros(self.num_layers, batch_size, self.hidden_size)


# ============================================================================
# Data Preparation
# ============================================================================

def prepare_data(text):
    """Convert text to character-level data"""
    # Get unique characters
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    
    # Create mappings
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    
    # Convert text to indices
    data = [char_to_idx[ch] for ch in text]
    
    return data, char_to_idx, idx_to_char, vocab_size


def create_sequences(data, seq_length=50):
    """Create training sequences"""
    sequences = []
    targets = []
    
    for i in range(len(data) - seq_length):
        seq = data[i:i + seq_length]
        target = data[i + 1:i + seq_length + 1]
        sequences.append(seq)
        targets.append(target)
    
    return sequences, targets


# ============================================================================
# Training Function
# ============================================================================

def train_model(model, sequences, targets, epochs=100):
    """Train the generative model"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    print("   Training generative AI model...")
    print()
    
    for epoch in range(epochs):
        total_loss = 0
        hidden = model.init_hidden()
        
        # Shuffle data
        combined = list(zip(sequences, targets))
        random.shuffle(combined)
        sequences_shuffled, targets_shuffled = zip(*combined)
        
        for seq, target in zip(sequences_shuffled[:20], targets_shuffled[:20]):
            # Convert to tensors
            seq_tensor = torch.tensor([seq])
            target_tensor = torch.tensor([target])
            
            # Forward pass
            hidden = model.init_hidden()
            output, hidden = model(seq_tensor, hidden)
            
            # Calculate loss
            loss = criterion(output.view(-1, output.size(2)), target_tensor.view(-1))
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 20 == 0:
            avg_loss = total_loss / 20
            print(f"   Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
    
    print()
    print("   ✓ Training complete!")


# ============================================================================
# Text Generation Function
# ============================================================================

def generate_text(model, char_to_idx, idx_to_char, start_text, length=200, temperature=0.8):
    """Generate new text using the trained model"""
    model.eval()
    
    # Clean start text - only use characters in vocabulary
    cleaned_start = ''.join([ch if ch in char_to_idx else ' ' for ch in start_text])
    if not cleaned_start.strip():
        cleaned_start = "Once"

    # Convert start text to indices
    current_seq = [char_to_idx[ch] for ch in cleaned_start]
    generated = cleaned_start

    hidden = model.init_hidden()
    
    with torch.no_grad():
        for _ in range(length):
            # Get last characters as input
            input_seq = torch.tensor([current_seq[-50:]])
            
            # Predict next character
            output, hidden = model(input_seq, hidden)
            
            # Get probabilities for next character
            output_dist = output[0, -1, :].div(temperature).exp()
            
            # Sample from distribution
            next_idx = torch.multinomial(output_dist, 1).item()
            next_char = idx_to_char[next_idx]
            
            # Add to generated text
            generated += next_char
            current_seq.append(next_idx)
    
    return generated


# ============================================================================
# Main Function
# ============================================================================

def main():
    if not TORCH_AVAILABLE:
        print("⚠️  ERROR: PyTorch not installed")
        print()
        print("To run this example, install PyTorch:")
        print("   pip install torch")
        print()
        return
    
    print()
    print("=" * 70)
    print("EXAMPLE 4: Simple Text Generator (Generative AI)")
    print("=" * 70)
    print()
    print("This is a GENERATIVE AI - it creates new text!")
    print()
    
    # Step 1: Prepare data
    print("📊 Step 1: Preparing training data...")
    data, char_to_idx, idx_to_char, vocab_size = prepare_data(TRAINING_TEXT)
    sequences, targets = create_sequences(data)
    print(f"   ✓ Vocabulary size: {vocab_size} characters")
    print(f"   ✓ Training sequences: {len(sequences)}")
    print()
    
    # Step 2: Create model
    print("🧠 Step 2: Creating generative AI model...")
    model = CharRNN(vocab_size, hidden_size=128, num_layers=2)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ Model created with {total_params:,} parameters")
    print()
    print("   Model Architecture:")
    print("   ┌──────────────────────────────────┐")
    print("   │ Input (Character)                │")
    print("   │         ↓                        │")
    print("   │ Embedding Layer (128 dims)       │")
    print("   │         ↓                        │")
    print("   │ RNN Layer 1 (128 neurons)        │")
    print("   │         ↓                        │")
    print("   │ RNN Layer 2 (128 neurons)        │")
    print("   │         ↓                        │")
    print("   │ Output (Predict next character)  │")
    print("   └──────────────────────────────────┘")
    print()
    
    # Step 3: Train model
    print("🎓 Step 3: Training the model...")
    print("   (This will take 1-2 minutes)")
    print()
    train_model(model, sequences, targets, epochs=100)
    print()
    
    # Step 4: Generate text
    print("✨ Step 4: Generating new text...")
    print("-" * 70)
    print()
    
    # Generate multiple examples
    start_prompts = [
        "Once upon a time",
        "Whiskers the cat"
    ]
    
    for i, prompt in enumerate(start_prompts, 1):
        print(f"Generation {i}:")
        print(f"Prompt: '{prompt}'")
        print()
        generated = generate_text(
            model, char_to_idx, idx_to_char, 
            prompt, length=150, temperature=0.7
        )
        print(f"Generated Text:")
        print(generated)
        print()
        print("-" * 70)
        print()
    
    # Step 5: Interactive mode
    print()
    print("🎮 Step 5: Interactive Mode")
    print("-" * 70)
    print()
    print("Now you can generate your own text!")
    print("Type a starting phrase (or 'quit' to exit)")
    print()
    
    while True:
        user_input = input("Your prompt: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not user_input:
            continue

        print()
        print("Generating...")
        generated = generate_text(
            model, char_to_idx, idx_to_char,
            user_input, length=200, temperature=0.7
        )
        print()
        print("Generated:")
        print(generated)
        print()
        print("-" * 70)
        print()
    
    print()
    print("=" * 70)
    print("✅ Generative AI Demo Complete!")
    print("=" * 70)
    print()
    print("💡 What just happened?")
    print("   • You built a GENERATIVE AI from scratch!")
    print("   • It learned patterns from the training text")
    print("   • It can now CREATE new text (not just classify)")
    print("   • It generates text character by character")
    print()
    print("🎯 This is how early text generation worked!")
    print("   Modern LLMs (like GPT-4) use:")
    print("   • Transformers instead of RNNs")
    print("   • Billions of parameters (you used ~50K)")
    print("   • Trained on terabytes of text (you used a paragraph)")
    print("   • But the CONCEPT is the same!")
    print()
    print("🚀 Difference from Example 3:")
    print("   Example 3: Input → [Classify] → Label")
    print("   Example 4: Prompt → [Generate] → New Text ✨")
    print()
    print("   This is GENERATIVE AI!")
    print()


if __name__ == "__main__":
    main()


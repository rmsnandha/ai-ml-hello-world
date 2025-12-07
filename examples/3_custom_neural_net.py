"""
Example 3: Building Your Own Neural Network
============================================
A custom neural network for sentiment classification

Technologies used:
- PyTorch: Deep learning framework
- Custom neural network architecture
- Training from scratch

Time to run: 30-60 seconds (training time)
Accuracy: ~80-90% (depends on training)

NOTE: This requires PyTorch. Install with:
      pip install torch
"""

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

import numpy as np
from collections import Counter


# ============================================================================
# Step 1: Define the Neural Network Architecture
# ============================================================================

class SentimentNN(nn.Module):
    """
    A simple neural network for sentiment classification
    
    Architecture:
        Input Layer (vocabulary size) 
            → Hidden Layer 1 (128 neurons)
            → Hidden Layer 2 (64 neurons)
            → Output Layer (2 classes: positive/negative)
    """
    
    def __init__(self, vocab_size, embedding_dim=50, hidden_dim=128):
        super(SentimentNN, self).__init__()
        
        # Embedding layer: converts words to vectors
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Hidden layers with ReLU activation
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(hidden_dim, 64)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        
        # Output layer
        self.fc3 = nn.Linear(64, 2)  # 2 classes: positive, negative
    
    def forward(self, x):
        # x shape: (batch_size, sequence_length)
        
        # Embed and average
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        averaged = torch.mean(embedded, dim=1)  # (batch_size, embedding_dim)
        
        # Pass through layers
        x = self.fc1(averaged)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x


# ============================================================================
# Step 2: Data Preparation
# ============================================================================

def create_vocabulary(texts):
    """Build vocabulary from texts"""
    word_counts = Counter()
    for text in texts:
        words = text.lower().split()
        word_counts.update(words)
    
    # Create word to index mapping
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for i, (word, _) in enumerate(word_counts.most_common(1000), start=2):
        vocab[word] = i
    
    return vocab


def text_to_indices(text, vocab, max_length=20):
    """Convert text to list of word indices"""
    words = text.lower().split()
    indices = [vocab.get(word, vocab['<UNK>']) for word in words]
    
    # Pad or truncate to max_length
    if len(indices) < max_length:
        indices += [vocab['<PAD>']] * (max_length - len(indices))
    else:
        indices = indices[:max_length]
    
    return indices


def create_training_data():
    """Create expanded training dataset"""
    positive_reviews = [
        "this movie was excellent and amazing",
        "i loved this film it was fantastic",
        "great movie highly recommend it",
        "wonderful story and great acting",
        "best movie i have seen this year",
        "absolutely brilliant and entertaining",
        "this was an awesome experience",
        "perfect movie loved every minute",
        "outstanding performance by the actors",
        "incredible film must watch",
        "superb direction and cinematography",
        "loved it will watch again",
        "highly entertaining and fun",
        "masterpiece of cinema",
        "brilliant storytelling and acting",
        "amazing visuals and soundtrack",
        "exceeded all my expectations",
        "truly remarkable and inspiring",
        "captivating from start to finish",
        "one of the best films ever made",
    ]
    
    negative_reviews = [
        "this movie was terrible and boring",
        "i hated this film waste of time",
        "awful movie do not recommend",
        "horrible story and bad acting",
        "worst movie i have seen",
        "absolutely terrible and painful to watch",
        "this was a disaster",
        "terrible movie walked out early",
        "poor performance by everyone",
        "disappointing film avoid it",
        "bad direction and terrible script",
        "hated it complete waste",
        "boring and uninteresting",
        "disaster of a movie",
        "awful storytelling and acting",
        "poorly made and confusing",
        "complete waste of money",
        "dull and uninspiring",
        "nothing good about this film",
        "regret watching this movie",
    ]
    
    texts = positive_reviews + negative_reviews
    labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    
    return texts, labels


# ============================================================================
# Step 3: Training Function
# ============================================================================

def train_neural_network(model, train_loader, criterion, optimizer, epochs=50):
    """Train the neural network"""
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for texts, labels in train_loader:
            # Forward pass
            outputs = model(texts)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            accuracy = 100 * correct / total
            avg_loss = total_loss / len(train_loader)
            print(f"   Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.1f}%")


# ============================================================================
# Step 4: Main Function
# ============================================================================

def main():
    if not TORCH_AVAILABLE:
        print("⚠️  ERROR: PyTorch not installed")
        print()
        print("To run this example, install PyTorch:")
        print("   pip install torch")
        print()
        return
    
    print("=" * 70)
    print("EXAMPLE 3: Building Your Own Neural Network")
    print("=" * 70)
    print()
    
    # Step 1: Prepare data
    print("📊 Step 1: Preparing training data...")
    texts, labels = create_training_data()
    print(f"   ✓ Loaded {len(texts)} training examples")
    
    # Build vocabulary
    vocab = create_vocabulary(texts)
    print(f"   ✓ Built vocabulary with {len(vocab)} words")
    print()
    
    # Convert texts to indices
    X = torch.tensor([text_to_indices(text, vocab) for text in texts])
    y = torch.tensor(labels)
    
    # Create data loader
    dataset = torch.utils.data.TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # Step 2: Build the neural network
    print("🧠 Step 2: Building neural network...")
    model = SentimentNN(vocab_size=len(vocab))
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ Model created with {total_params:,} parameters")
    print()
    print("   Network Architecture:")
    print("   ┌─────────────────────────────────────┐")
    print("   │ Input (Vocabulary)                  │")
    print("   │         ↓                           │")
    print("   │ Embedding Layer (50 dims)           │")
    print("   │         ↓                           │")
    print("   │ Hidden Layer 1 (128 neurons)        │")
    print("   │         ↓                           │")
    print("   │ Hidden Layer 2 (64 neurons)         │")
    print("   │         ↓                           │")
    print("   │ Output (2 classes)                  │")
    print("   └─────────────────────────────────────┘")
    print()
    
    # Step 3: Train the model
    print("🎓 Step 3: Training the neural network...")
    print("   (This will take 30-60 seconds)")
    print()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_neural_network(model, train_loader, criterion, optimizer, epochs=50)
    print()
    print("   ✓ Training complete!")
    print()
    
    # Step 4: Test the model
    print("🧪 Step 4: Testing with new reviews...")
    print("-" * 70)
    
    test_reviews = [
        "this movie was absolutely fantastic and wonderful",
        "terrible film very disappointing",
        "i enjoyed this movie very much",
        "boring and poorly made",
        "great entertainment for the whole family",
        "worst thing i have ever watched",
    ]
    
    model.eval()
    with torch.no_grad():
        for i, review in enumerate(test_reviews, 1):
            # Convert to tensor
            indices = text_to_indices(review, vocab)
            input_tensor = torch.tensor([indices])
            
            # Make prediction
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][prediction].item() * 100
            
            sentiment = "POSITIVE" if prediction == 1 else "NEGATIVE"
            
            print(f"\nTest {i}:")
            print(f"  Review: '{review}'")
            print(f"  Prediction: {sentiment} (confidence: {confidence:.1f}%)")
    
    print()
    print("=" * 70)
    print("✅ Neural Network Test Complete!")
    print("=" * 70)
    print()
    print("💡 What just happened?")
    print("   • You built a neural network from scratch!")
    print("   • The network learned to map words to sentiment")
    print("   • Training happened in 50 epochs (iterations)")
    print("   • The model can now classify new text")
    print()
    print("🎯 The Full AI Stack You Just Used:")
    print("   Your Application (this script)")
    print("        ↓")
    print("   Custom Neural Network (SentimentNN)")
    print("        ↓")
    print("   PyTorch Framework")
    print("        ↓")
    print("   NumPy & Math Libraries")
    print("        ↓")
    print("   Your CPU (or GPU if available)")
    print()
    print("📚 What makes this 'Deep Learning'?")
    print("   • Multiple layers of neurons (hence 'deep')")
    print("   • Learns representations automatically")
    print("   • Uses backpropagation to adjust weights")
    print("   • Can learn complex patterns")
    print()


if __name__ == "__main__":
    main()


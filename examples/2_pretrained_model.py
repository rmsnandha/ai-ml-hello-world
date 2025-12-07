"""
Example 2: Using Pre-trained AI Models
========================================
A sentiment classifier using a pre-trained deep learning model from Hugging Face

Technologies used:
- Hugging Face Transformers: State-of-the-art NLP models
- PyTorch: Deep learning framework
- Pre-trained BERT-based model

Time to run: 5-10 seconds (first run downloads model)
Accuracy: ~90-95% (much better than simple classifier)

NOTE: This requires additional libraries. Install with:
      pip install torch transformers
"""

try:
    from transformers import pipeline
    import warnings
    warnings.filterwarnings('ignore')
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


def test_with_pretrained_model():
    """Use a pre-trained model from Hugging Face"""
    
    if not TRANSFORMERS_AVAILABLE:
        print("⚠️  ERROR: transformers library not installed")
        print()
        print("To run this example, install the required libraries:")
        print("   pip install torch transformers")
        print()
        return
    
    print("=" * 70)
    print("EXAMPLE 2: Using Pre-trained AI Model")
    print("=" * 70)
    print()
    
    # Step 1: Load pre-trained model
    print("🔄 Step 1: Loading pre-trained model...")
    print("   (This may take a minute on first run - downloading model)")
    
    # This loads a model that was trained on millions of examples!
    sentiment_analyzer = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    
    print("   ✓ Model loaded successfully!")
    print("   ℹ️  This model was trained on ~67 million parameters")
    print()
    
    # Step 2: Test with examples
    print("🧪 Step 2: Testing with various reviews...")
    print("-" * 70)
    
    test_reviews = [
        "This movie was absolutely fantastic and wonderful",
        "Terrible film, very disappointing and boring",
        "I enjoyed this movie very much, great acting",
        "Boring and poorly made, waste of time",
        "Great entertainment for the whole family",
        "The cinematography was beautiful but the story was weak",
        "Not bad, but could have been better",
        "This is the best movie I've ever seen!",
        "I fell asleep halfway through, very dull",
        "Mixed feelings about this one",
    ]
    
    for i, review in enumerate(test_reviews, 1):
        # Make prediction
        result = sentiment_analyzer(review)[0]
        
        sentiment = result['label']
        confidence = result['score'] * 100
        
        print(f"\nTest {i}:")
        print(f"  Review: '{review}'")
        print(f"  Prediction: {sentiment} (confidence: {confidence:.1f}%)")
    
    print()
    print("=" * 70)
    print("✅ Pre-trained Model Test Complete!")
    print("=" * 70)
    print()
    print("💡 What's different from Example 1?")
    print("   • This model was trained on MILLIONS of examples")
    print("   • Uses deep learning (neural networks with 67M parameters)")
    print("   • Much more accurate on complex/nuanced text")
    print("   • Understands context better")
    print()
    print("🎯 The AI Stack in Action:")
    print("   Pre-trained Model (Hugging Face)")
    print("        ↓")
    print("   Transformer Architecture (BERT)")
    print("        ↓")
    print("   PyTorch Framework")
    print("        ↓")
    print("   Your CPU/GPU")
    print()
    print("🚀 Benefits of Pre-trained Models:")
    print("   ✓ No training data needed")
    print("   ✓ High accuracy out-of-the-box")
    print("   ✓ Fast to deploy")
    print("   ✓ Production-ready")
    print()


def compare_approaches():
    """Compare simple vs pre-trained approach"""
    print()
    print("=" * 70)
    print("📊 COMPARISON: Simple ML vs Pre-trained Deep Learning")
    print("=" * 70)
    print()
    print("┌─────────────────────┬──────────────────┬──────────────────────┐")
    print("│ Aspect              │ Simple ML        │ Pre-trained DL       │")
    print("├─────────────────────┼──────────────────┼──────────────────────┤")
    print("│ Training Time       │ < 1 second       │ 0 (already trained)  │")
    print("│ Inference Speed     │ Very Fast        │ Fast                 │")
    print("│ Accuracy            │ 75-85%           │ 90-95%               │")
    print("│ Data Required       │ ~100 examples    │ 0 (pre-trained)      │")
    print("│ Model Size          │ Few KB           │ ~250 MB              │")
    print("│ Complexity          │ Low              │ Medium               │")
    print("│ Use Case            │ Simple tasks     │ Production systems   │")
    print("└─────────────────────┴──────────────────┴──────────────────────┘")
    print()


if __name__ == "__main__":
    test_with_pretrained_model()
    compare_approaches()


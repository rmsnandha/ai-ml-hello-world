"""
Example 1: Simplest Possible AI System
========================================
A sentiment classifier using classical machine learning (Naive Bayes)

Technologies used:
- scikit-learn: ML library
- NumPy: numerical operations
- No GPU required, runs on any laptop

Time to run: < 1 second
Accuracy: ~75-85% on simple data
"""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def create_sample_data():
    """Create a simple dataset of movie reviews"""
    # Training data: [review_text, sentiment]
    # 1 = positive, 0 = negative
    reviews = [
        # Positive reviews
        "This movie was excellent and amazing",
        "I loved this film, it was fantastic",
        "Great movie, highly recommend it",
        "Wonderful story and great acting",
        "Best movie I have seen this year",
        "Absolutely brilliant and entertaining",
        "This was an awesome experience",
        "Perfect movie, loved every minute",
        "Outstanding performance by the actors",
        "Incredible film, must watch",
        "Superb direction and cinematography",
        "Loved it, will watch again",
        "Highly entertaining and fun",
        "Masterpiece of cinema",
        "Brilliant storytelling and acting",
        
        # Negative reviews
        "This movie was terrible and boring",
        "I hated this film, waste of time",
        "Awful movie, do not recommend",
        "Horrible story and bad acting",
        "Worst movie I have seen",
        "Absolutely terrible and painful to watch",
        "This was a disaster",
        "Terrible movie, walked out early",
        "Poor performance by everyone",
        "Disappointing film, avoid it",
        "Bad direction and terrible script",
        "Hated it, complete waste",
        "Boring and uninteresting",
        "Disaster of a movie",
        "Awful storytelling and acting",
    ]
    
    # Labels: 1 = positive, 0 = negative
    labels = [1] * 15 + [0] * 15  # First 15 are positive, next 15 are negative
    
    return reviews, labels


def build_and_train_model(X_train, y_train):
    """
    Build and train a simple AI model
    
    Steps:
    1. Convert text to numbers (vectorization)
    2. Train a Naive Bayes classifier
    """
    # Step 1: Convert text to numerical features
    # This creates a "bag of words" representation
    vectorizer = CountVectorizer()
    X_train_vectorized = vectorizer.fit_transform(X_train)
    
    # Step 2: Train the model
    model = MultinomialNB()
    model.fit(X_train_vectorized, y_train)
    
    return model, vectorizer


def predict_sentiment(text, model, vectorizer):
    """Make a prediction on new text"""
    # Convert text to same format as training data
    text_vectorized = vectorizer.transform([text])
    
    # Make prediction
    prediction = model.predict(text_vectorized)[0]
    probability = model.predict_proba(text_vectorized)[0]
    
    sentiment = "POSITIVE" if prediction == 1 else "NEGATIVE"
    confidence = max(probability) * 100
    
    return sentiment, confidence


def evaluate_model(model, vectorizer, X_test, y_test):
    """Evaluate model performance"""
    X_test_vectorized = vectorizer.transform(X_test)
    predictions = model.predict(X_test_vectorized)
    
    accuracy = accuracy_score(y_test, predictions)
    return accuracy, predictions


def main():
    print("=" * 70)
    print("EXAMPLE 1: Simple AI Sentiment Classifier")
    print("=" * 70)
    print()
    
    # Step 1: Get data
    print("📊 Step 1: Loading sample data...")
    reviews, labels = create_sample_data()
    print(f"   ✓ Loaded {len(reviews)} reviews")
    print()
    
    # Step 2: Split data into training and testing
    print("🔀 Step 2: Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        reviews, labels, test_size=0.2, random_state=42
    )
    print(f"   ✓ Training samples: {len(X_train)}")
    print(f"   ✓ Testing samples: {len(X_test)}")
    print()
    
    # Step 3: Build and train the model
    print("🧠 Step 3: Training the AI model...")
    model, vectorizer = build_and_train_model(X_train, y_train)
    print("   ✓ Model trained successfully!")
    print()
    
    # Step 4: Evaluate the model
    print("📈 Step 4: Evaluating model accuracy...")
    accuracy, predictions = evaluate_model(model, vectorizer, X_test, y_test)
    print(f"   ✓ Accuracy: {accuracy * 100:.1f}%")
    print()
    
    # Step 5: Test with new examples
    print("🧪 Step 5: Testing with new reviews...")
    print("-" * 70)
    
    test_reviews = [
        "This movie was absolutely fantastic and wonderful",
        "Terrible film, very disappointing",
        "I enjoyed this movie very much",
        "Boring and poorly made",
        "Great entertainment for the whole family",
    ]
    
    for i, review in enumerate(test_reviews, 1):
        sentiment, confidence = predict_sentiment(review, model, vectorizer)
        print(f"\nTest {i}:")
        print(f"  Review: '{review}'")
        print(f"  Prediction: {sentiment} (confidence: {confidence:.1f}%)")
    
    print()
    print("=" * 70)
    print("✅ AI System Test Complete!")
    print("=" * 70)
    print()
    print("💡 What just happened?")
    print("   1. The AI learned patterns from 24 training examples")
    print("   2. It learned which words indicate positive/negative sentiment")
    print("   3. It tested its knowledge on 6 unseen examples")
    print("   4. It made predictions on brand new reviews")
    print()
    print("🎯 This is a complete AI pipeline:")
    print("   Data → Training → Testing → Prediction")
    print()


if __name__ == "__main__":
    main()


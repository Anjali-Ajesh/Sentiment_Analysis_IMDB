# sentiment_analysis.py

from sklearn.datasets import load_files
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def run_sentiment_analysis():
    """
    Loads the IMDb dataset, trains a sentiment analysis model,
    and evaluates its performance.
    """
    # --- 1. Load the Dataset ---
    # Scikit-learn's load_files function can load text files from directories.
    # It will automatically download the dataset if not found locally.
    try:
        print("Loading IMDb movie review dataset...")
        # The dataset is structured with 'pos' and 'neg' subdirectories.
        # 'load_files' will use these directory names as the labels.
        reviews_train = load_files('aclImdb/train/', categories=['pos', 'neg'], shuffle=True, random_state=42)
        reviews_test = load_files('aclImdb/test/', categories=['pos', 'neg'], shuffle=True, random_state=42)
        
        # For demonstration, we'll combine and re-split. In a real scenario,
        # you might use the provided train/test split.
        X = reviews_train.data + reviews_test.data
        y = reviews_train.target + reviews_test.target
        
        print(f"Dataset loaded. Total samples: {len(X)}")

    except FileNotFoundError:
        print("\nError: Could not find the 'aclImdb' directory.")
        print("Please download the 'Large Movie Review Dataset' from http://ai.stanford.edu/~amaas/data/sentiment/")
        print("Extract it, and ensure the 'aclImdb' folder is in your project directory.")
        return
    except Exception as e:
        print(f"\nAn error occurred. Scikit-learn might be unable to download the dataset.")
        print("Please try downloading it manually as described above.")
        print(f"Error details: {e}")
        return

    # --- 2. Split Data ---
    # Split the combined data into a training set and a testing set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

    # --- 3. Vectorize the Text ---
    # Convert the text data into numerical feature vectors using TF-IDF
    print("Vectorizing text data with TF-IDF...")
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # --- 4. Train the Classification Model ---
    # Using Logistic Regression, a simple and effective model for text classification
    print("Training a Logistic Regression model...")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_tfidf, y_train)
    print("Model training complete.")

    # --- 5. Evaluate the Model ---
    print("\n--- Model Evaluation ---")
    y_pred = model.predict(X_test_tfidf)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=reviews_train.target_names)

    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    print("------------------------")

    # --- 6. Test with a custom review ---
    print("\n--- Testing with custom reviews ---")
    custom_reviews = [
        "This movie was absolutely fantastic! The acting was brilliant and the plot was gripping.",
        "A complete waste of time. The movie was boring and predictable from the start."
    ]
    custom_reviews_tfidf = vectorizer.transform(custom_reviews)
    custom_predictions = model.predict(custom_reviews_tfidf)

    for review, prediction in zip(custom_reviews, custom_predictions):
        sentiment = reviews_train.target_names[prediction]
        print(f"\nReview: '{review}'")
        print(f"Predicted Sentiment: {sentiment.upper()}")


if __name__ == '__main__':
    run_sentiment_analysis()

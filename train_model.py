import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score, classification_report


# Load processed dataset
df = pd.read_csv("data/processed_reviews.csv")

X = df["clean_review"]
y = df["sentiment"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC()
}


results = {}

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")


for name, model in models.items():

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.2%}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


# Find best model
best_model_name = max(results, key=results.get)

print("\n==============================")
print("BEST MODEL")
print("==============================")

print(f"{best_model_name}")
print(f"Accuracy: {results[best_model_name]:.2%}")


# Train best model again
best_model = models[best_model_name]
best_model.fit(X_train_tfidf, y_train)


# Save best model
joblib.dump(best_model, "models/best_sentiment_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nBest model saved successfully!")
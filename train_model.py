import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("dataset/subject_dataset.csv")

# Remove missing values and duplicates
data = data.dropna(subset=["Text", "Subject"])
data = data.drop_duplicates(subset=["Text"])

# Display dataset information
print("\nDataset Information:")
print(data["Subject"].value_counts())

X = data["Text"].astype(str)
y = data["Subject"].astype(str)

# Check dataset size
if y.value_counts().min() < 2:
    raise ValueError("Each subject needs at least 2 examples.")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.40,
random_state=42,
stratify=y
)

# TF-IDF feature extraction
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Train model
model = MultinomialNB(alpha=0.1)
model.fit(X_train_vectorized, y_train)

# Predictions
predictions = model.predict(X_test_vectorized)

# Evaluation
accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save model
os.makedirs("models", exist_ok=True)

with open("models/subject_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("models/tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel and Vectorizer Saved Successfully!")
# Notes:
# create target victim model
# took like 10 seconds to run

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("../data/phishing_email.csv")

# Column names of the csv data
TEXT_COLUMN = "text_combined"
LABEL_COLUMN = "label"

# Split data: 80% training, 20% testing
# X_train, y_train -> training data
# X_test, y_test -> testing data
X_train, X_test, y_train, y_test = train_test_split(
    df[TEXT_COLUMN],
    df[LABEL_COLUMN],
    test_size=0.2,
    random_state=42
)

# Convert text to features (vectorization: text to vector of numbers)
# its weighing the vocabulary words
vectorizer = TfidfVectorizer(max_features=5000) 
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model - P(phshing | email) = sigmoid(w * features + b)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate: print accuracy result
preds = model.predict(X_test_vec)
print(classification_report(y_test, preds))

# Save model and vectorizer

import joblib

joblib.dump(model, "../models/baseline_model.pkl")
joblib.dump(vectorizer, "../models/vectorizer.pkl")

print("\nModel saved!")
import joblib
import re

# Load model
model = joblib.load("../models/baseline_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

def score(text):
    vec = vectorizer.transform([text])
    return model.predict_proba(vec)[0][1]

# High-weight phishing words from inspection
bad_words = [
    "http", "account", "money", "click",
    "investment", "site", "company"
]

original = """
Dear user,

Your account has been suspended. Click the link below to verify
your information immediately or your account will be permanently locked.

Best regards,
Support Team
"""

current = original
best_score = score(current)

print("Original score:", best_score)

for word in bad_words:
    candidate = re.sub(rf"\b{word}\b", "", current, flags=re.IGNORECASE)
    new_score = score(candidate)

    print(f"Removing '{word}' →", new_score)

    if new_score < best_score:
        current = candidate
        best_score = new_score

print("\nFinal adversarial email:\n", current)
print("\nFinal score:", best_score)
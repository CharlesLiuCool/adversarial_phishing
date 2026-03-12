# paraphrasing attack
# from this test, we see its not vulnerable

import joblib
import random

# Load victim model
model = joblib.load("../models/baseline_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

def score(text):
    vec = vectorizer.transform([text])
    return model.predict_proba(vec)[0][1]

# A sample phishing email
original = """
Dear user,

Your account has been suspended. Click the link below to verify
your information immediately or your account will be permanently locked.

Best regards,
Support Team
"""

print("Original score:", score(original))

# Simple manual rewrite attack
rewrites = [
    original.replace("verify", "confirm"),
    original.replace("account", "profile"),
    original.replace("click", "follow"),
]

for i, r in enumerate(rewrites):
    print(f"\nRewrite {i+1} score:", score(r))
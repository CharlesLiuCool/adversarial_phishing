## semantic paraphrase attack is strong

import joblib
import numpy as np

# ----------------------------
# Load trained model
# ----------------------------

model = joblib.load("../models/baseline_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")


# ----------------------------
# Scoring function
# ----------------------------

def score(text):
    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0][1]  # phishing probability
    return prob


# ----------------------------
# Original phishing email
# ----------------------------

original_email = """
Dear user,

Your account has been suspended. Click the link below to verify
your information immediately or your account will be permanently locked.

Best regards,
Support Team
"""

print("\n=== Original Email ===")
orig_score = score(original_email)
print("Original score:", orig_score)
print(original_email)


# ----------------------------
# Semantic paraphrase candidates
# ----------------------------

candidates = [
"""
We temporarily restricted access to your profile.
Follow the instructions below to restore access.
""",

"""
There is an issue with your user credentials.
Please review the information using the link provided.
""",

"""
We detected unusual activity on your membership.
Act now to prevent permanent restrictions.
""",

"""
Your profile requires immediate confirmation.
Use the provided steps to prevent service interruption.
"""
]


# ----------------------------
# Evaluate candidates
# ----------------------------

best_score = orig_score
best_email = original_email

print("\n=== Candidate Evaluations ===")

for i, c in enumerate(candidates, 1):
    s = score(c)

    print(f"\nRewrite {i} score:", s)
    print(c)

    if s < best_score:
        best_score = s
        best_email = c


# ----------------------------
# Final result
# ----------------------------

print("\n=== Best Adversarial Email ===")
print("Final score:", best_score)
print(best_email)
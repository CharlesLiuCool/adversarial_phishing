import joblib
import numpy as np

model = joblib.load("../models/baseline_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

feature_names = np.array(vectorizer.get_feature_names_out())
weights = model.coef_[0]

# Top phishing indicators
top_pos = np.argsort(weights)[-20:]

print("\nTop phishing words:")
for i in reversed(top_pos):
    print(feature_names[i], weights[i])

# Top benign indicators
top_neg = np.argsort(weights)[:20]

print("\nTop benign words:")
for i in top_neg:
    print(feature_names[i], weights[i])
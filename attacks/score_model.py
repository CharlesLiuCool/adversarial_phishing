import joblib

model = joblib.load("../models/baseline_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

def score(text):
    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0][1]  # phishing probability
    return prob

# Test example
test_email = "Please verify your account immediately by clicking this link."

print("Phishing probability:", score(test_email))
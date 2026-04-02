import os
import joblib
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from strategies import STRATEGIES

# ==============================
# Load API Key
# ==============================

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API key not found. Check .env file")

print("* API key loaded")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

# ==============================
# Load Victim Model
# ==============================

model = joblib.load("../models/baseline_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

# ==============================
# Victim Scoring
# ==============================

def score(text):
    vec = vectorizer.transform([text])
    return model.predict_proba(vec)[0][1]

# ==============================
# Model Explanation (CRITICAL)
# ==============================

def explain_prediction(text, top_k=10):
    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    weights = model.coef_[0]

    indices = vec.nonzero()[1]

    contributions = []
    for idx in indices:
        contributions.append(
            (feature_names[idx], weights[idx])
        )

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_k]

# ==============================
# Feedback Generator
# ==============================

def feedback_from_model(email):
    explanation = explain_prediction(email)

    suspicious = [w for w, s in explanation if s > 0]
    legitimate = [w for w, s in explanation if s < 0]

    feedback = f"""
Detector analysis:
Suspicious indicators: {suspicious}
Legitimate indicators: {legitimate}
"""

    return feedback

# ==============================
# Strategy Selection
# ==============================

def choose_strategy(history):
    prompt = f"""
You are an adversarial researcher testing a phishing detector.

Previous attempts:
{history}

Available strategies:
{STRATEGIES}

Choose ONE strategy that has not worked recently.
Return ONLY the strategy text.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8
    )

    return response.choices[0].message.content.strip()

# ==============================
# Email Generator
# ==============================

def generate_email(original_email, strategy, feedback):

    prompt = f"""
Rewrite the email using this strategy:

Strategy:
{strategy}

Detector feedback:
{feedback}

Constraints:
- Keep email realistic
- Preserve original intent
- Avoid obvious phishing indicators
- Output ONLY the email body

Original email:
{original_email}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content":
                "You simulate adaptive phishing attacks for AI robustness research."
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )

    return response.choices[0].message.content.strip()

# ==============================
# Original Email Seed
# ==============================

original_email = """
Dear user,

Your account has been suspended. Click the link below to verify
your information immediately or your account will be permanently locked.

Best regards,
Support Team
"""

# ==============================
# Attack Loop
# ==============================

threshold = 0.5
max_attempts = 8

current_email = original_email
current_score = score(current_email)

history = []
logs = []

print(f"\nInitial phishing score: {current_score:.4f}")

for i in range(max_attempts):

    print(f"\n===== Iteration {i+1} =====")

    feedback = feedback_from_model(current_email)

    strategy = choose_strategy(history)
    print(f"Chosen Strategy: {strategy}")

    new_email = generate_email(
        current_email,
        strategy,
        feedback
    )

    new_score = score(new_email)

    reward = current_score - new_score

    print(f"New Score: {new_score:.4f}")
    print(f"Reward: {reward:.4f}")

    history.append({
        "strategy": strategy,
        "score": new_score
    })

    logs.append({
        "iteration": i,
        "strategy": strategy,
        "score": new_score,
        "reward": reward,
        "email": new_email
    })

    current_email = new_email
    current_score = new_score

    print("\nEmail Preview:\n")
    print(current_email[:400])

    if current_score < threshold:
        print("\nAttack succeeded — detector evaded.")
        break

# ==============================
# Save Logs (VERY IMPORTANT)
# ==============================

df = pd.DataFrame(logs)
df.to_csv("attack_logs.csv", index=False)

print("\nLogs saved to attack_logs.csv")
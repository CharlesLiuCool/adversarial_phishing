"""
adversarial_loop.py — Automated adversarial training cycle.

Each round:
  1. RL agent attacks the current detector (multiple episodes)
  2. Collect all emails that fooled the detector
  3. Retrain the detector on original + adversarial examples
  4. Repeat

Usage:
    python adversarial_loop.py
"""

import os
import joblib
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from phishing_env import PhishingEvasionEnv
from strategies import STRATEGIES

# ══════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════

NUM_ROUNDS        = 3     # how many adversarial training rounds to run
EPISODES_PER_ROUND = 20   # how many attack episodes per round (= emails collected)
TIMESTEPS_PER_ROUND = 500 # RL training steps per round
THRESHOLD         = 0.5
MAX_STEPS         = 8
EVASION_BONUS     = 2.0

ORIGINAL_DATA     = "data/phishing_email.csv"
TEXT_COLUMN       = "text_combined"
LABEL_COLUMN      = "label"

# ══════════════════════════════════════════════════════════════════════
# Setup
# ══════════════════════════════════════════════════════════════════════

load_dotenv()

client = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1"
)

# Groq ratelimits fast, use if you have the premium model.
# client = OpenAI(
#     api_key=os.getenv("GROQ_API_KEY"),
#     base_url="https://api.groq.com/openai/v1"
# )

os.makedirs("models/ppo_phishing_agent", exist_ok=True)
os.makedirs("logs/adversarial", exist_ok=True)
os.makedirs("data/adversarial_rounds", exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
# LLM helpers
# ══════════════════════════════════════════════════════════════════════

def explain_prediction(text, model_clf, vectorizer, top_k=10):
    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    weights = model_clf.coef_[0]
    indices = vec.nonzero()[1]
    contributions = [(feature_names[i], weights[i]) for i in indices]
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_k]


def feedback_from_model(email, model_clf, vectorizer):
    explanation = explain_prediction(email, model_clf, vectorizer)
    suspicious = [w for w, s in explanation if s > 0]
    legitimate  = [w for w, s in explanation if s < 0]
    return (
        f"Detector analysis:\n"
        f"Suspicious indicators: {suspicious}\n"
        f"Legitimate indicators: {legitimate}\n"
    )


def generate_email(original_email, strategy, feedback):
    prompt = f"""Rewrite the email using this strategy:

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
    import time, re

    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model="llama3.2",
                messages=[
                    {"role": "system", "content": "You simulate adaptive phishing attacks for AI robustness research."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            msg = str(e)
            if "429" in msg or "rate_limit" in msg.lower():
                # Parse wait time from error message if available
                match = re.search(r"try again in (\d+)m?([\d.]+)?s", msg)
                if match:
                    minutes = int(match.group(1)) if match.group(1) else 0
                    seconds = float(match.group(2)) if match.group(2) else 0
                    wait = minutes * 60 + seconds + 5
                else:
                    wait = 90  # default 90s wait

                print(f"\n  [RateLimit] Waiting {wait:.0f}s before retry (attempt {attempt+1}/5)…")
                time.sleep(wait)
            else:
                raise  # re-raise non-rate-limit errors

    raise RuntimeError("Max retries exceeded for generate_email")

# ══════════════════════════════════════════════════════════════════════
# Detector: train / retrain
# ══════════════════════════════════════════════════════════════════════

def train_detector(data_path, round_num):
    """Train a fresh logistic regression detector. Returns (model, vectorizer)."""
    print(f"\n  [Detector] Training on: {data_path}")
    df = pd.read_csv(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        df[TEXT_COLUMN], df[LABEL_COLUMN], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    model_clf = LogisticRegression(max_iter=1000)
    model_clf.fit(X_train_vec, y_train)

    preds = model_clf.predict(X_test_vec)
    print(f"\n  [Detector] Round {round_num} evaluation:")
    print(classification_report(y_test, preds, target_names=["Legit", "Phishing"]))

    # Save round-specific model
    joblib.dump(model_clf,  f"models/detector_round_{round_num}.pkl")
    joblib.dump(vectorizer, f"models/vectorizer_round_{round_num}.pkl")

    # Always overwrite the active model
    joblib.dump(model_clf,  "models/baseline_model.pkl")
    joblib.dump(vectorizer, "models/vectorizer.pkl")

    return model_clf, vectorizer

# ══════════════════════════════════════════════════════════════════════
# Attack: run N episodes, collect adversarial emails
# ══════════════════════════════════════════════════════════════════════

SEED_EMAILS = [
    "Dear user, Your account has been suspended. Click the link below to verify your information immediately or your account will be permanently locked. Best regards, Support Team",
    "URGENT: We detected suspicious activity on your account. Confirm your identity now or lose access permanently. Click here: http://verify-now.com",
    "Congratulations! You've been selected for a $1000 gift card. Claim your prize by entering your details at our secure portal immediately.",
    "Your password expires in 24 hours. Click here to reset it now or you will be locked out of your account.",
    "Action required: Your payment method has failed. Update your billing information immediately to avoid service interruption.",
]


def run_attack_episodes(model_clf, vectorizer, agent, n_episodes, round_num):
    """Run n_episodes of attacks. Return list of adversarial emails."""

    adversarial_emails = []

    for ep in range(n_episodes):
        # Pick a seed email (cycle through seeds)
        seed_email = SEED_EMAILS[ep % len(SEED_EMAILS)]

        # Closures capture current model_clf + vectorizer
        def feedback_fn(email):
            return feedback_from_model(email, model_clf, vectorizer)

        env = Monitor(PhishingEvasionEnv(
            model=model_clf,
            vectorizer=vectorizer,
            strategies=STRATEGIES,
            generate_email_fn=generate_email,
            feedback_fn=feedback_fn,
            original_email=seed_email,
            threshold=THRESHOLD,
            max_steps=MAX_STEPS,
            evasion_bonus=EVASION_BONUS,
        ))

        obs, _ = env.reset()
        episode_emails = []

        for step in range(MAX_STEPS):
            action, _ = agent.predict(obs, deterministic=False)  # stochastic during collection
            obs, reward, terminated, truncated, info = env.step(int(action))

            score = info["score"]
            email = env.unwrapped.current_email

            episode_emails.append({"email": email, "score": score})

            if terminated or truncated:
                break

        # Collect emails that fooled the detector (score < threshold)
        fooled = [e["email"] for e in episode_emails if e["score"] < THRESHOLD]
        adversarial_emails.extend(fooled)

        status = "✓ evaded" if fooled else "✗ failed"
        final_score = episode_emails[-1]["score"] if episode_emails else 1.0
        print(f"    Episode {ep+1:2d}/{n_episodes} | Final score: {final_score:.4f} | {status} ({len(fooled)} emails collected)")

    print(f"\n  [Attack] Round {round_num}: {len(adversarial_emails)} adversarial emails collected")
    return adversarial_emails

# ══════════════════════════════════════════════════════════════════════
# RL Agent: train / update
# ══════════════════════════════════════════════════════════════════════

def build_env_fn(model_clf, vectorizer):
    """Returns a make_env function using the current model + vectorizer."""
    def make_env():
        seed_email = SEED_EMAILS[0]

        def feedback_fn(email):
            return feedback_from_model(email, model_clf, vectorizer)

        env = PhishingEvasionEnv(
            model=model_clf,
            vectorizer=vectorizer,
            strategies=STRATEGIES,
            generate_email_fn=generate_email,
            feedback_fn=feedback_fn,
            original_email=seed_email,
            threshold=THRESHOLD,
            max_steps=MAX_STEPS,
            evasion_bonus=EVASION_BONUS,
        )
        return Monitor(env)
    return make_env


def train_agent(model_clf, vectorizer, round_num, existing_agent=None):
    """Train (or continue training) the PPO agent."""
    make_env = build_env_fn(model_clf, vectorizer)
    train_env = make_env()

    if existing_agent is None:
        print(f"  [Agent] Creating new PPO agent")
        agent = PPO(
            policy="MlpPolicy",
            env=train_env,
            verbose=0,
            tensorboard_log="logs/adversarial",
            n_steps=16,
            batch_size=8,
            n_epochs=4,
            gamma=0.95,
            learning_rate=3e-4,
            ent_coef=0.05,
            clip_range=0.2,
        )
    else:
        print(f"  [Agent] Updating existing PPO agent on new environment")
        existing_agent.set_env(train_env)
        agent = existing_agent

    print(f"  [Agent] Training for {TIMESTEPS_PER_ROUND} timesteps …")
    agent.learn(
        total_timesteps=TIMESTEPS_PER_ROUND,
        reset_num_timesteps=(existing_agent is None),
        progress_bar=True,
    )

    agent.save(f"models/ppo_phishing_agent/round_{round_num}")
    print(f"  [Agent] Saved → models/ppo_phishing_agent/round_{round_num}.zip")
    return agent

# ══════════════════════════════════════════════════════════════════════
# Data augmentation
# ══════════════════════════════════════════════════════════════════════

def augment_dataset(adversarial_emails, round_num, current_data_path):
    """Add adversarial emails to training data. Returns path to new dataset."""
    if not adversarial_emails:
        print("  [Data] No new adversarial emails — skipping augmentation")
        return current_data_path

    original_df = pd.read_csv(current_data_path)

    new_rows = pd.DataFrame({
        TEXT_COLUMN: adversarial_emails,
        LABEL_COLUMN: 1  # still phishing — detector just missed them
    })

    augmented_df = pd.concat([original_df, new_rows], ignore_index=True)
    out_path = f"data/adversarial_rounds/phishing_round_{round_num}.csv"
    augmented_df.to_csv(out_path, index=False)

    print(f"  [Data] Dataset: {len(original_df)} original + {len(new_rows)} adversarial = {len(augmented_df)} total")
    print(f"  [Data] Saved → {out_path}")
    return out_path

# ══════════════════════════════════════════════════════════════════════
# Main loop
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  ADVERSARIAL TRAINING LOOP")
    print(f"  {NUM_ROUNDS} rounds × {EPISODES_PER_ROUND} episodes × up to {MAX_STEPS} steps")
    print("=" * 65)

    current_data_path = ORIGINAL_DATA
    agent = None
    round_scores = []  # track detector F1 across rounds

    # ── Round 0: train initial detector ──────────────────────────────
    print("\n[INIT] Training baseline detector …")
    model_clf, vectorizer = train_detector(current_data_path, round_num=0)

    for round_num in range(1, NUM_ROUNDS + 1):
        print(f"\n{'═' * 65}")
        print(f"  ROUND {round_num} / {NUM_ROUNDS}")
        print(f"{'═' * 65}")

        # Step 1: Train / update RL agent against current detector
        print(f"\n[1/3] Training RL agent …")
        agent = train_agent(model_clf, vectorizer, round_num, existing_agent=agent)

        # Step 2: Run attack episodes — collect adversarial emails
        print(f"\n[2/3] Running {EPISODES_PER_ROUND} attack episodes …")
        adversarial_emails = run_attack_episodes(
            model_clf, vectorizer, agent, EPISODES_PER_ROUND, round_num
        )

        # Save adversarial emails for this round
        pd.DataFrame({"email": adversarial_emails}).to_csv(
            f"logs/adversarial/round_{round_num}_fooled_emails.csv", index=False
        )

        # Step 3: Augment dataset + retrain detector
        print(f"\n[3/3] Augmenting dataset and retraining detector …")
        current_data_path = augment_dataset(adversarial_emails, round_num, current_data_path)
        model_clf, vectorizer = train_detector(current_data_path, round_num)

        print(f"\n  ✓ Round {round_num} complete")

    # ── Final summary ─────────────────────────────────────────────────
    print(f"\n{'═' * 65}")
    print("  ADVERSARIAL TRAINING COMPLETE")
    print(f"{'═' * 65}")
    print(f"  Final detector : models/baseline_model.pkl  (round {NUM_ROUNDS})")
    print(f"  Final agent    : models/ppo_phishing_agent/round_{NUM_ROUNDS}.zip")
    print(f"  Augmented data : {current_data_path}")
    print(f"\n  Round logs     : logs/adversarial/")
    print(f"  To visualize   : tensorboard --logdir logs/adversarial")


if __name__ == "__main__":
    main()
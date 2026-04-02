"""
train_rl.py  —  Train a PPO agent to evade a phishing classifier.

Usage:
    python train_rl.py

Outputs:
    models/ppo_phishing_agent/   ← saved policy checkpoints
    logs/ppo_phishing/           ← TensorBoard logs
    attack_logs_rl.csv           ← per-step records from final eval
"""

import os
import joblib
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor

from phishing_env import PhishingEvasionEnv
from strategies import STRATEGIES

# ══════════════════════════════════════════════════════════════════════
# 1.  Setup
# ══════════════════════════════════════════════════════════════════════

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found — check your .env file")

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

model_clf = joblib.load("models/baseline_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

print("✓ Classifier + vectorizer loaded")

# ══════════════════════════════════════════════════════════════════════
# 2.  LLM helper functions
# ══════════════════════════════════════════════════════════════════════

def explain_prediction(text, top_k=10):
    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    weights = model_clf.coef_[0]
    indices = vec.nonzero()[1]
    contributions = [(feature_names[i], weights[i]) for i in indices]
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_k]


def feedback_from_model(email: str) -> str:
    explanation = explain_prediction(email)
    suspicious = [w for w, s in explanation if s > 0]
    legitimate  = [w for w, s in explanation if s < 0]
    return (
        f"Detector analysis:\n"
        f"Suspicious indicators: {suspicious}\n"
        f"Legitimate indicators: {legitimate}\n"
    )


def generate_email(original_email: str, strategy: str, feedback: str) -> str:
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
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You simulate adaptive phishing attacks for AI robustness research.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


# ══════════════════════════════════════════════════════════════════════
# 3.  Seed email
# ══════════════════════════════════════════════════════════════════════

ORIGINAL_EMAIL = """
Dear user,

Your account has been suspended. Click the link below to verify
your information immediately or your account will be permanently locked.

Best regards,
Support Team
"""

# ══════════════════════════════════════════════════════════════════════
# 4.  Environment factory
# ══════════════════════════════════════════════════════════════════════

def make_env(render_mode=None):
    env = PhishingEvasionEnv(
        model=model_clf,
        vectorizer=vectorizer,
        strategies=STRATEGIES,
        generate_email_fn=generate_email,
        feedback_fn=feedback_from_model,
        original_email=ORIGINAL_EMAIL,
        threshold=0.5,
        max_steps=8,
        evasion_bonus=2.0,
        render_mode=render_mode,
    )
    return Monitor(env)


# ══════════════════════════════════════════════════════════════════════
# 5.  Train
# ══════════════════════════════════════════════════════════════════════

os.makedirs("models/ppo_phishing_agent", exist_ok=True)
os.makedirs("logs/ppo_phishing", exist_ok=True)

train_env = make_vec_env(make_env, n_envs=1)

agent = PPO(
    policy="MlpPolicy",
    env=train_env,
    verbose=1,
    tensorboard_log="logs/ppo_phishing",
    n_steps=16,
    batch_size=8,
    n_epochs=4,
    gamma=0.95,
    learning_rate=3e-4,
    ent_coef=0.05,
    clip_range=0.2,
    gae_lambda=0.95,
)

print("\n✓ PPO agent created")
print(f"  Policy network input dim : {agent.observation_space.shape}")
print(f"  Action space             : {agent.action_space.n} strategies")

# ── Callbacks ─────────────────────────────────────────────────────────
eval_env = Monitor(make_env())

eval_cb = EvalCallback(
    eval_env,
    best_model_save_path="models/ppo_phishing_agent/best",
    log_path="logs/ppo_phishing/eval",
    eval_freq=50,
    n_eval_episodes=3,
    deterministic=True,
    render=False,
)

checkpoint_cb = CheckpointCallback(
    save_freq=100,
    save_path="models/ppo_phishing_agent/checkpoints",
    name_prefix="ppo_phishing",
)

callbacks = CallbackList([eval_cb, checkpoint_cb])

TOTAL_TIMESTEPS = 200

print(f"\n⚡ Training for {TOTAL_TIMESTEPS} timesteps …\n")

agent.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=callbacks,
    progress_bar=True,
)

agent.save("models/ppo_phishing_agent/final_model")
print("\n✓ Final model saved → models/ppo_phishing_agent/final_model.zip")

# ══════════════════════════════════════════════════════════════════════
# 6.  Evaluate trained agent
# ══════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("EVALUATION  —  running trained agent (deterministic)")
print("═" * 60)

eval_env_det = make_env(render_mode="human")
obs, info = eval_env_det.reset()
logs = []

for step in range(8):
    action, _ = agent.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = eval_env_det.step(int(action))

    strategy = STRATEGIES[int(action)]
    print(
        f"\n  Step {step+1:2d} | Strategy: {strategy[:60]}\n"
        f"          Score: {info['score']:.4f} | Reward: {reward:.4f}"
    )

    logs.append(
        {
            "step": step + 1,
            "strategy": strategy,
            "score": info["score"],
            "reward": reward,
            "email": info["email_preview"],
        }
    )

    if terminated:
        print("\n🎯 Agent evaded the detector!")
        break
    if truncated:
        print("\n⏱  Max steps reached — detector not evaded.")

# ── Save eval logs ────────────────────────────────────────────────────
df = pd.DataFrame(logs)
df.to_csv("attack_logs_rl.csv", index=False)
print("\n✓ Evaluation logs saved → attack_logs_rl.csv")

print("\n── Strategy usage in this episode ──")
print(df[["step", "strategy", "score", "reward"]].to_string(index=False))
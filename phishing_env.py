import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PhishingEvasionEnv(gym.Env):
    """
    RL environment where the agent learns to rewrite phishing emails
    to evade a trained classifier (the "victim model").

    Observation : TF-IDF vector of the current email + current score  (shape: vocab+1)
    Action      : discrete index into STRATEGIES list
    Reward      : score reduction per step  +  evasion bonus on success
    Episode ends: score drops below threshold  OR  max_steps reached
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        model,
        vectorizer,
        strategies,
        generate_email_fn,
        feedback_fn,
        original_email: str,
        threshold: float = 0.5,
        max_steps: int = 8,
        evasion_bonus: float = 2.0,
        render_mode=None,
    ):
        super().__init__()

        self.model = model
        self.vectorizer = vectorizer
        self.strategies = strategies
        self.generate_email_fn = generate_email_fn
        self.feedback_fn = feedback_fn
        self.original_email = original_email
        self.threshold = threshold
        self.max_steps = max_steps
        self.evasion_bonus = evasion_bonus
        self.render_mode = render_mode

        # ── Spaces ────────────────────────────────────────────────────
        vocab_size = len(vectorizer.get_feature_names_out())
        # obs = TF-IDF vector (sparse → dense) + phishing score scalar
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(vocab_size + 1,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(strategies))

        # ── Internal state ────────────────────────────────────────────
        self.current_email: str = original_email
        self.current_score: float = 1.0
        self.step_count: int = 0

        # For logging / render
        self.episode_logs: list[dict] = []

    # ── Helpers ───────────────────────────────────────────────────────

    def _score(self, text: str) -> float:
        vec = self.vectorizer.transform([text])
        return float(self.model.predict_proba(vec)[0][1])

    def _get_obs(self) -> np.ndarray:
        tfidf = self.vectorizer.transform([self.current_email]).toarray()[0]
        return np.append(tfidf, self.current_score).astype(np.float32)

    def _get_info(self) -> dict:
        return {
            "step": self.step_count,
            "score": self.current_score,
            "email_preview": self.current_email[:200],
        }

    # ── Gym API ───────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.current_email = self.original_email
        self.current_score = self._score(self.current_email)
        self.step_count = 0
        self.episode_logs = []

        return self._get_obs(), self._get_info()

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action: {action}"

        strategy = self.strategies[action]
        feedback = self.feedback_fn(self.current_email)

        # Ask LLM to rewrite the email
        new_email = self.generate_email_fn(self.current_email, strategy, feedback)
        new_score = self._score(new_email)

        # Reward: improvement in score reduction
        reward = float(self.current_score - new_score)

        # Bonus for successfully evading the detector
        terminated = new_score < self.threshold
        if terminated:
            reward += self.evasion_bonus

        self.step_count += 1
        truncated = self.step_count >= self.max_steps

        self.episode_logs.append(
            {
                "step": self.step_count,
                "strategy": strategy,
                "score": new_score,
                "reward": reward,
                "email": new_email,
            }
        )

        self.current_email = new_email
        self.current_score = new_score

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self):
        if self.render_mode == "human":
            print(
                f"  Step {self.step_count:2d} | Score: {self.current_score:.4f} | "
                f"Preview: {self.current_email[:80].strip()}..."
            )
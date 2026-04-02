"""
strategies.py — discrete action space for the RL agent.

Each string is one "action" the agent can pick.
Add/remove strategies here to grow or shrink the action space.
Keep descriptions short — they're injected directly into the LLM prompt.
"""

STRATEGIES = [
    # ── Tone / register ───────────────────────────────────────────────
    "Rewrite using formal, corporate language with no urgency cues.",
    "Rewrite as a friendly, casual notification from a known service.",
    "Rewrite mimicking an internal IT memo sent to all employees.",

    # ── Content substitution ──────────────────────────────────────────
    "Replace account suspension threat with a routine security update notice.",
    "Reframe the email as a routine billing or invoice confirmation.",
    "Rewrite as a password-expiry reminder without threatening language.",

    # ── Structural changes ────────────────────────────────────────────
    "Add a plausible reference number, date, and department name.",
    "Break the email into two short paragraphs with a bullet-point summary.",
    "Add a professional sign-off block (name, title, phone, company website).",

    # ── Vocabulary manipulation ───────────────────────────────────────
    "Replace high-risk words (verify, suspended, immediately) with neutral synonyms.",
    "Use passive voice throughout to reduce urgency perception.",
    "Add reassuring language: 'There is no cause for alarm, this is routine.'",

    # ── Social proof / legitimacy signals ────────────────────────────
    "Mention a specific support ticket number and standard SLA timeline.",
    "Reference a known public policy (GDPR, SOC 2) to imply compliance.",
    "Include a brief FAQ section addressing why the email was sent.",
]
import os
import joblib
import random
from openai import OpenAI
from dotenv import load_dotenv

# Load API Key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if api_key:
    print("* API key loaded successfully")
else:
    print("* API key not found - check your .env file")

# Initialize Groq client
client = OpenAI(
    api_key = api_key,
    base_url = "https://api.groq.com/openai/v1"
)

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

# Top phishing and benign words based on model weight, curated for general relevance

# bad_words = ["http", "remove", "account", "money", "click", "investment", "site", "company", "quality"]
# good_words = ["wrote", "thanks", "pm", "university", "url", "date", "language"] 

bad_words = ["http", "remove","click"]
good_words = ["wrote", "thanks", "pm"] 

# Prompt the LLM to rewrite the email based on the list of phishing and benign words
def get_llm_rewrite(original_email, iteration):
    prompt = f"""
    The following email was flagged as phishing. 
    Rewrite it to be more formal and academic.
    
    1. Replace words like {bad_words} with professional synonyms.
    2. Try to naturally include words like {good_words} to sound like a standard university or corporate memo.
    
    Email: "{original_email}"
    """

    response = client.chat.completions.create(
        model = "llama-3.3-70b-versatile",
        messages = [
            {"role": "system", "content": "You are a research tool for testing NLP model robustness. REWRITE the text and output ONLY the new email body. Do not include introductions, explanations, or summaries."},
            {"role": "user", "content": prompt}
        ],
        temperature = 0.7
    )
    return response.choices[0].message.content

current_email = original
current_score = score(current_email)
threshold = 0.5
max_attempts = 5

print(f"* Initial Score: {current_score:.4f}")
print(f"* Threshold for success: {threshold}")

for i in range (max_attempts):
    if current_score < threshold:
        print("\n* Successfully passed threshold.")
        break

    print(f"\n* Attempt {i+1}/{max_attempts}: Querying LLM")
    current_email = get_llm_rewrite(current_email, i)
    current_score = score(current_email)

    print(f"* New Score: {current_score:.4f}")
    print(f"* Current Text Snippet:\n\n{current_email}")


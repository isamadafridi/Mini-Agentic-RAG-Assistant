"""LLM helpers. Any function that takes a prompt string and returns a string works as an `llm`."""
from dotenv import load_dotenv
import os

load_dotenv()

class ScriptedLLM:
    """Fake LLM for testing: returns the given replies in order and records every prompt it saw."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def gemini_llm(prompt, model="gemini-2.5-flash"):
    """Real LLM via the Gemini free tier. pip install google-genai; set GEMINI_API_KEY."""
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text

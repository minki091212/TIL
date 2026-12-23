"""Google Gemini through its OpenAI-compatible endpoint."""

import os

from . import OPENAI_MAX_COMPLETION_TOKENS
from .openai import chat_completion


class GeminiClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.model = os.getenv("OBOT_LLM_MODEL") or "gemini-3.8-flash"

    def chat(self, system: str, messages: list, json_mode: bool = False) -> str:
        return chat_completion(
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            self.api_key,
            self.model,
            system,
            messages,
            json_mode,
            "max_completion_tokens",
            OPENAI_MAX_COMPLETION_TOKENS,
            reasoning_effort="low",  # thinking counts toward the cap: leave room for the answer
        )

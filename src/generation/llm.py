"""
llm.py - Unified LLM client supporting local Ollama and cloud Groq API.
"""

import os
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from dotenv import load_dotenv

load_dotenv()


class BaseLLMClient(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass


class OllamaLLMClient(BaseLLMClient):
    """Client for local Ollama instances."""

    def __init__(self, model_name: str = "llama3.2", host: Optional[str] = None):
        self.model_name = model_name
        self.host = host
        import ollama
        self.client = ollama.Client(host=host) if host else ollama

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        response = self.client.chat(
            model=self.model_name,
            messages=messages,
            options={"temperature": temperature}
        )
        return response["message"]["content"]

    def is_available(self) -> bool:
        try:
            models = self.client.list()
            # Check if any models are returned or if Ollama responds
            return True
        except Exception:
            return False


class GroqLLMClient(BaseLLMClient):
    """Client for Groq cloud API (free tier, ultra-fast inference)."""

    def __init__(self, api_key: Optional[str] = None, model_name: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model_name = model_name
        self._client = None

        if self.api_key:
            from groq import Groq
            self._client = Groq(api_key=self.api_key)

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        if not self._client:
            raise ValueError("Groq API key not provided.")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        completion = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=1024
        )
        return completion.choices[0].message.content

    def is_available(self) -> bool:
        return self._client is not None and bool(self.api_key)


def get_llm_client(
    provider: str = "auto",
    model_name: Optional[str] = None,
    api_key: Optional[str] = None
) -> BaseLLMClient:
    """
    Factory to retrieve an active LLM client.
    'auto' checks for Groq API key first; if absent, falls back to local Ollama.
    """
    groq_key = api_key or os.getenv("GROQ_API_KEY")

    if provider.lower() == "groq" or (provider.lower() == "auto" and groq_key):
        if not groq_key:
            raise ValueError("Groq provider selected but no GROQ_API_KEY found.")
        groq_model = model_name or "llama-3.3-70b-versatile"
        return GroqLLMClient(api_key=groq_key, model_name=groq_model)

    # Default to local Ollama
    ollama_model = model_name or "llama3.2"
    client = OllamaLLMClient(model_name=ollama_model)
    return client

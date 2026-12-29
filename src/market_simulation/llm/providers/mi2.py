"""DeepSeek LLM provider."""

import os

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from .base import LLMProvider


class MI2Provider(LLMProvider):
    """DeepSeek provider implementation (uses OpenAI-compatible API)."""

    # MI2_BASE_URL = "http://100.77.25.111:11434/v1"
    MI2_BASE_URL = "http://100.77.25.111:8000/v1"
    
    def _create_model(self) -> BaseChatModel:
        """Create DeepSeek chat model via OpenAI-compatible API.

        Returns:
            ChatOpenAI: DeepSeek chat model instance.
        """
        api_key = os.getenv("OPENWEBUI_API_KEY")
        if not api_key:
            raise ValueError("OPENWEBUI_API_KEY environment variable not set")

        return ChatOpenAI(
            model=self.config.model,
            temperature=self.config.temperature,
            max_retries=self.config.max_retries,
            base_url=self.MI2_BASE_URL,
            api_key=api_key,
            reasoning_effort="none",
        )

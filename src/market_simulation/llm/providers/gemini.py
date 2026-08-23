"""Google Gemini LLM provider."""

from typing import Any

from pydantic import BaseModel as PydanticBaseModel

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from .base import LLMProvider


class GeminiProvider(LLMProvider):
    """Google Gemini provider implementation."""

    def _create_model(self) -> BaseChatModel:
        """Create Gemini chat model.

        Returns:
            ChatGoogleGenerativeAI: Gemini chat model instance.
        """
        return ChatGoogleGenerativeAI(
            model=self.config.model,
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_tokens,
            # langchain-google-genai reads max_retries as a total attempt count
            # (1 = no retries, 0 = "use the SDK default"), unlike OpenAI/Anthropic
            # where it counts retries after the first attempt. Add 1 so that
            # config.max_retries means the same number of retries everywhere.
            max_retries=self.config.max_retries + 1,
            thinking_level="low",
            include_thoughts=True,
        )

    def _max_tokens_kwargs(self, max_tokens: int) -> dict[str, Any]:
        """Gemini uses max_output_tokens instead of max_tokens."""
        return {"max_output_tokens": max_tokens}

    def invoke_structured(
        self,
        prompt: str,
        schema: type[PydanticBaseModel],
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        system: str | None = None,
    ) -> PydanticBaseModel:
        """Invoke Gemini with structured output using native JSON schema.

        Uses method="json_schema" which constrains Gemini's generation
        directly via the response_json_schema API parameter, producing
        reliable structured responses.

        Note: max_output_tokens is set on the model constructor and cannot
        be overridden at invoke time on a RunnableSequence chain.
        """
        model = self.get_model()
        structured_model = model.with_structured_output(schema, method="json_schema")
        messages = self._build_messages(prompt, system)

        config: dict[str, Any] = {}
        if callbacks:
            config["callbacks"] = callbacks
        if metadata:
            config["metadata"] = metadata

        return structured_model.invoke(messages, config=config)

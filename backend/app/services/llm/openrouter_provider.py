from openai import AsyncOpenAI

from backend.app.core.config import settings
from backend.app.core.exceptions import ExternalServiceError
from backend.app.core.logging import get_logger
from backend.app.services.llm.base_provider import BaseLLMProvider


logger = get_logger(__name__)


class OpenRouterProvider(BaseLLMProvider):
    """OpenRouter LLM provider."""

    provider_name = "openrouter"

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self) -> None:
        self.api_key = settings.openrouter_api_key
        self.client = (
            AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.BASE_URL,
            )
            if self.api_key
            else None
        )

    async def is_available(self) -> bool:
        return self.client is not None

    async def generate(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:

        if not self.client:
            raise ExternalServiceError(
                "OpenRouter API key is not configured."
            )

        try:
            response = await self.client.chat.completions.create(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            answer = response.choices[0].message.content

            if not answer or not answer.strip():
                raise ExternalServiceError(
                    "OpenRouter returned an empty response."
                )

            logger.info(
                "OpenRouter response generated successfully."
            )
            return answer.strip()

        except ExternalServiceError:
            raise
        except Exception as exc:
            logger.exception("OpenRouter generation failed.")
            raise ExternalServiceError(
                "OpenRouter failed to generate a response."
            ) from exc

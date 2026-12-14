from groq import AsyncGroq

from backend.app.core.config import settings
from backend.app.core.exceptions import ExternalServiceError
from backend.app.core.logging import get_logger
from backend.app.services.llm.base_provider import BaseLLMProvider


logger = get_logger(__name__)


class GroqProvider(BaseLLMProvider):
    """Groq LLM provider."""

    provider_name = "groq"

    def __init__(self) -> None:
        self.api_key = settings.groq_api_key
        self.client = (
            AsyncGroq(api_key=self.api_key)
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
                "Groq API key is not configured."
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
                    "Groq returned an empty response."
                )

            logger.info("Groq response generated successfully.")
            return answer.strip()

        except ExternalServiceError:
            raise
        except Exception as exc:
            logger.exception("Groq generation failed.")
            raise ExternalServiceError(
                "Groq failed to generate a response."
            ) from exc

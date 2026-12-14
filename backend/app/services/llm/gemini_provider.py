from google import genai
from google.genai import types

from backend.app.core.config import settings
from backend.app.core.exceptions import ExternalServiceError
from backend.app.core.logging import get_logger
from backend.app.services.llm.base_provider import BaseLLMProvider


logger = get_logger(__name__)


class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM provider."""

    provider_name = "gemini"

    def __init__(self) -> None:
        self.api_key = settings.gemini_api_key
        self.client = (
            genai.Client(api_key=self.api_key)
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
                "Gemini API key is not configured."
            )

        system_instruction = None
        contents = []

        for message in messages:
            role = message["role"]
            content = message["content"]

            if role == "system":
                system_instruction = content
            elif role in ("user", "assistant"):
                contents.append(
                    types.Content(
                        role="user" if role == "user" else "model",
                        parts=[types.Part(text=content)],
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported message role: {role}"
                )

        try:
            response = await self.client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )

            answer = response.text

            if not answer or not answer.strip():
                raise ExternalServiceError(
                    "Gemini returned an empty response."
                )

            logger.info("Gemini response generated successfully.")
            return answer.strip()

        except ExternalServiceError:
            raise
        except Exception as exc:
            logger.exception("Gemini generation failed.")
            raise ExternalServiceError(
                "Gemini failed to generate a response."
            ) from exc

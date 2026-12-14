from pathlib import Path
from typing import Any

import yaml

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.exceptions import ExternalServiceError
from backend.app.core.logging import get_logger
from backend.app.services.llm.fallback_manager import FallbackManager
from backend.app.services.llm.gemini_provider import GeminiProvider
from backend.app.services.llm.groq_provider import GroqProvider
from backend.app.services.llm.openrouter_provider import OpenRouterProvider

logger = get_logger(__name__)


class LLMRouter:

    def __init__(self) -> None:
        config_path = PROJECT_ROOT / "config" / "llm_providers.yaml"

        with open(config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file) or {}

        self.providers = {
            "gemini": GeminiProvider(),
            "groq": GroqProvider(),
            "openrouter": OpenRouterProvider(),
        }

        self.fallback_manager = FallbackManager(self.config)

    def _get_candidates(
        self,
        preferred_provider: str | None = None,
    ) -> list[tuple[str, Any, str]]:

        provider_configs = self.config.get("providers", {})
        candidates = []

        for name, provider in self.providers.items():
            provider_config = provider_configs.get(name, {})

            if not provider_config.get("enabled", False):
                continue

            model = provider_config.get("model")

            if not isinstance(model, str) or not model.strip():
                continue

            priority = provider_config.get("priority", 999)

            candidates.append(
                (name, provider, model, priority)
            )

        candidates.sort(key=lambda item: item[3])

        if preferred_provider:
            preferred = [
                item for item in candidates
                if item[0] == preferred_provider
            ]

            if not preferred:
                raise ValueError(
                    f"Provider '{preferred_provider}' is not enabled or configured."
                )

            candidates = preferred + [
                item for item in candidates
                if item[0] != preferred_provider
            ]

        return [
            (name, provider, model)
            for name, provider, model, _ in candidates
        ]

    async def get_available_providers(self) -> list[str]:
        candidates = self._get_candidates()
        available = []

        for name, provider, _ in candidates:
            if await provider.is_available():
                available.append(name)

        return available

    async def generate(
        self,
        messages: list[dict[str, str]],
        preferred_provider: str | None = None,
    ) -> tuple[str, str]:

        if not messages:
            raise ValueError("Messages cannot be empty.")

        generation_config = self.config.get("generation", {})

        temperature = generation_config.get("temperature", 0.2)
        max_tokens = generation_config.get("max_tokens", 1500)

        candidates = self._get_candidates(preferred_provider)

        if not candidates:
            raise ExternalServiceError(
                "No LLM provider has a configured model."
            )

        if not self.fallback_manager.should_fallback():
            candidates = candidates[:1]

        errors = []

        for name, provider, model in candidates:
            if not await provider.is_available():
                logger.info(
                    "Skipping %s: API key is unavailable.", name
                )
                continue

            for attempt in range(
                1, self.fallback_manager.max_retries + 2
            ):
                try:
                    logger.info(
                        "Generating with %s (attempt %s).",
                        name,
                        attempt,
                    )

                    answer = await provider.generate(
                        messages=messages,
                        model=model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )

                    logger.info(
                        "Generation completed using %s.", name
                    )

                    return answer, name

                except Exception as exc:
                    self.fallback_manager.record_failure(
                        name, attempt, exc
                    )
                    errors.append(f"{name}: {exc}")

                    if not self.fallback_manager.should_retry(attempt):
                        break

        error_summary = "; ".join(errors)

        raise ExternalServiceError(
            "All configured LLM providers failed or are unavailable. "
            + error_summary
        )


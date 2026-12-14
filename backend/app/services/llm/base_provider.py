from abc import ABC, abstractmethod
from typing import Any


class BaseLLMProvider(ABC):
    """Common interface for all LLM providers."""

    provider_name: str = "base"

    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:
        """Generate a response from a list of messages."""
        raise NotImplementedError

    @abstractmethod
    async def is_available(self) -> bool:
        """Check whether the provider is configured and available."""
        raise NotImplementedError

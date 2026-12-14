from typing import Any

from backend.app.core.logging import get_logger


logger = get_logger(__name__)


class FallbackManager:
    """Manages retries and fallback decisions."""

    def __init__(self, config: dict[str, Any]) -> None:
        fallback_config = config.get("fallback", {})

        self.enabled = fallback_config.get("enabled", True)
        self.max_retries = fallback_config.get(
            "max_retries", 1
        )

        if (
            not isinstance(self.max_retries, int)
            or isinstance(self.max_retries, bool)
            or self.max_retries < 0
        ):
            raise ValueError(
                "max_retries must be a non-negative integer."
            )

    def should_retry(self, attempt: int) -> bool:
        """Check whether another attempt is allowed."""
        return self.enabled and attempt <= self.max_retries

    def should_fallback(self) -> bool:
        return self.enabled

    def record_failure(
        self,
        provider_name: str,
        attempt: int,
        error: Exception,
    ) -> None:
        logger.warning(
            "Provider %s failed on attempt %s: %s",
            provider_name,
            attempt,
            error,
        )

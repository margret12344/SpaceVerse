class SpaceVerseException(Exception):
    """Base exception for SpaceVerse AI."""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
    ) -> None:
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class ConfigurationError(SpaceVerseException):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=500)


class ResourceNotFoundError(SpaceVerseException):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=404)


class ValidationError(SpaceVerseException):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class ExternalServiceError(SpaceVerseException):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=502)


class RateLimitError(SpaceVerseException):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429)


class RetrievalError(SpaceVerseException):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=500)

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ConversationMessage(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User's scientific question.",
    )
    topic: str | None = Field(default=None, max_length=100)
    language: str | None = Field(default=None, pattern="^(en|ar)$")
    content_type: str | None = Field(default=None, max_length=100)
    preferred_provider: str | None = Field(
        default=None,
        pattern="^(gemini|groq|openrouter)$",
    )
    conversation_history: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=10,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value:
            raise ValueError("Question cannot be empty.")
        return value


class CitationResponse(BaseModel):
    document_id: str
    references: list[int] = Field(default_factory=list)
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    source_url: str | None = None
    pdf_url: str | None = None
    pages: list[int] = Field(default_factory=list)
    published_at: str | None = None
    license: str | None = None
    license_url: str | None = None


class ChatResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    provider: str | None = None
    retrieved_chunks_count: int = Field(ge=0)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

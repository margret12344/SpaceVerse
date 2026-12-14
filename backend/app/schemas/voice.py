from pydantic import BaseModel, ConfigDict, Field, field_validator


class SpeechToTextResponse(BaseModel):
    text: str
    language: str | None = None
    duration_seconds: float | None = Field(default=None, ge=0)


class TextToSpeechRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(..., min_length=1, max_length=4000)
    language: str = Field(default="en", pattern="^(en|ar)$")

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value:
            raise ValueError("Text cannot be empty.")
        return value


class TextToSpeechResponse(BaseModel):
    audio_url: str | None = None
    audio_format: str = "wav"
    duration_seconds: float | None = Field(default=None, ge=0)

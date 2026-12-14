from pydantic import BaseModel, Field


class SourceResponse(BaseModel):
    document_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    source_url: str | None = None
    pdf_url: str | None = None
    pages: list[int] = Field(default_factory=list)
    published_at: str | None = None
    license: str | None = None
    license_url: str | None = None


class SourceListResponse(BaseModel):
    total: int = Field(ge=0)
    sources: list[SourceResponse] = Field(default_factory=list)

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.api.dependencies import get_rag_service
from backend.app.core.exceptions import SpaceVerseException
from backend.app.schemas.source import SourceListResponse, SourceResponse
from backend.app.services.rag.citations import build_citations
from backend.app.services.rag.rag_service import RAGService

router = APIRouter(prefix="/sources", tags=["Sources"])


def normalize_authors(authors: str | list[str] | None) -> list[str]:
    if authors is None:
        return []

    if isinstance(authors, str):
        return [authors] if authors.strip() else []

    if isinstance(authors, list):
        return authors

    return []


@router.get("/", response_model=SourceListResponse)
def get_sources(
    question: str = Query(..., min_length=1, max_length=4000),
    top_k: int = Query(default=5, ge=1, le=20),
    topic: str | None = Query(default=None),
    language: str | None = Query(default=None, pattern="^(en|ar)$"),
    content_type: str | None = Query(default=None),
    rag_service: RAGService = Depends(get_rag_service),
) -> SourceListResponse:
    try:
        chunks = rag_service.retriever.retrieve(
            query=question.strip(),
            top_k=top_k,
            topic=topic,
            language=language,
            content_type=content_type,
        )

        citations = build_citations(chunks)

        sources = [
            SourceResponse(
                document_id=citation["document_id"],
                title=citation.get("title") or "Untitled",
                authors=normalize_authors(citation.get("authors")),
                source_url=citation.get("source_url"),
                pdf_url=citation.get("pdf_url"),
                pages=citation.get("pages", []),
                published_at=citation.get("published_at"),
                license=citation.get("license"),
                license_url=citation.get("license_url"),
            )
            for citation in citations
        ]

        return SourceListResponse(
            total=len(sources),
            sources=sources,
        )

    except SpaceVerseException as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while retrieving sources.",
        ) from exc

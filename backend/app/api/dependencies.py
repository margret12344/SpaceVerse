from functools import lru_cache

from backend.app.services.rag.rag_service import RAGService


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    return RAGService()

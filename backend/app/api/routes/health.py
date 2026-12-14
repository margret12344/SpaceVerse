from fastapi import APIRouter

from backend.app.database.connection import get_vector_store_info

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check() -> dict:
    try:
        vector_store_info = get_vector_store_info()

        return {
            "status": "healthy",
            "vector_store": "connected",
            "collection": vector_store_info["collection_name"],
            "vector_count": vector_store_info["vector_count"],
        }

    except Exception:
        return {
            "status": "unhealthy",
            "vector_store": "unavailable",
        }

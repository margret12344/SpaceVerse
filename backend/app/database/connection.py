import chromadb

from backend.app.core.config import settings
from backend.app.core.exceptions import ConfigurationError
from backend.app.core.logging import get_logger


logger = get_logger(__name__)

_client = None
_collection = None


def get_chroma_client():
    global _client

    if _client is None:
        try:
            chroma_path = settings.chroma_absolute_path

            if not chroma_path.exists():
                raise ConfigurationError(
                    f"ChromaDB directory does not exist: {chroma_path}"
                )

            _client = chromadb.PersistentClient(
                path=str(chroma_path)
            )

            logger.info(
                "Connected to ChromaDB at %s",
                chroma_path,
            )

        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("Failed to connect to ChromaDB")
            raise ConfigurationError(
                "Could not establish ChromaDB connection."
            ) from exc

    return _client


def get_collection():
    global _collection

    if _collection is None:
        client = get_chroma_client()

        try:
            _collection = client.get_collection(
                name=settings.chroma_collection
            )

            logger.info(
                "Loaded collection '%s' with %s vectors",
                settings.chroma_collection,
                _collection.count(),
            )

        except Exception as exc:
            logger.exception("Failed to load ChromaDB collection")
            raise ConfigurationError(
                f"Could not load collection: "
                f"{settings.chroma_collection}"
            ) from exc

    return _collection


def get_vector_store_info() -> dict:
    collection = get_collection()

    return {
        "collection_name": collection.name,
        "vector_count": collection.count(),
        "embedding_dimensions": settings.embedding_dimensions,
        "distance_metric": "cosine",
        "persist_directory": str(settings.chroma_absolute_path),
    }

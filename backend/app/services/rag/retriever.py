from functools import lru_cache
from typing import Any

from fastembed import TextEmbedding

from backend.app.core.config import settings
from backend.app.core.logging import get_logger
from backend.app.database.connection import get_collection


logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    logger.info(
        "Loading embedding model: %s",
        settings.embedding_model,
    )
    return TextEmbedding(model_name=settings.embedding_model)


class Retriever:

    def __init__(self) -> None:
        self.collection = get_collection()
        self.embedding_model = get_embedding_model()

    def embed_query(self, query: str) -> list[float]:
        prefixed_query = (
            settings.embedding_query_prefix + query.strip()
        )

        embeddings = list(
            self.embedding_model.query_embed([prefixed_query])
        )

        if not embeddings:
            raise ValueError("Query embedding generation failed.")

        vector = embeddings[0].tolist()

        if len(vector) != settings.embedding_dimensions:
            raise ValueError(
                f"Expected {settings.embedding_dimensions} dimensions, "
                f"received {len(vector)}."
            )

        return vector

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        topic: str | None = None,
        content_type: str | None = None,
        language: str | None = None,
    ) -> list[dict[str, Any]]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        query_vector = self.embed_query(query)

        filters = []

        if topic:
            filters.append({"topic": topic})

        if content_type:
            filters.append({"content_type": content_type})

        if language:
            filters.append({"language": language})

        search_args: dict[str, Any] = {
            "query_embeddings": [query_vector],
            "n_results": top_k,
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if len(filters) == 1:
            search_args["where"] = filters[0]
        elif len(filters) > 1:
            search_args["where"] = {"$and": filters}

        results = self.collection.query(**search_args)

        retrieved = []

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]
        ids = results.get("ids") or [[]]

        for doc_id, document, metadata, distance in zip(
            ids[0],
            documents[0],
            metadatas[0],
            distances[0],
        ):
            retrieved.append({
                "chunk_id": doc_id,
                "text": document,
                "metadata": metadata or {},
                "distance": float(distance),
            })

        logger.info(
            "Retrieved %s chunks (topic=%s, content_type=%s, language=%s)",
            len(retrieved),
            topic,
            content_type,
            language,
        )

        return retrieved


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()

from typing import Any

from backend.app.core.logging import get_logger
from backend.app.services.llm.llm_router import LLMRouter
from backend.app.services.rag.citations import build_citations
from backend.app.services.rag.prompt_builder import build_messages


logger = get_logger(__name__)


class Generator:

    def __init__(
        self,
        llm_router: LLMRouter | None = None,
    ) -> None:
        self.llm_router = llm_router or LLMRouter()

    async def generate(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        preferred_provider: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not retrieved_chunks:
            logger.warning(
                "No retrieved context available for question."
            )

            return {
                "answer": (
                    "I could not find sufficient scientific information "
                    "in the knowledge base to answer this question reliably."
                ),
                "citations": [],
                "provider": None,
            }

        messages = build_messages(
            question=question,
            retrieved_chunks=retrieved_chunks,
            conversation_history=conversation_history,
        )

        answer, actual_provider = await self.llm_router.generate(
            messages=messages,
            preferred_provider=preferred_provider,
        )

        citations = build_citations(retrieved_chunks)

        logger.info(
            "Answer generated successfully with %s citations using %s.",
            len(citations),
            actual_provider,
        )

        return {
            "answer": answer,
            "citations": citations,
            "provider": actual_provider,
        }

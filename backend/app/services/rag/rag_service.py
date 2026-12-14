from typing import Any

from backend.app.core.logging import get_logger
from backend.app.services.rag.generator import Generator
from backend.app.services.rag.retriever import get_retriever


logger = get_logger(__name__)


class RAGService:
    """Coordinates retrieval, answer generation, and citations."""

    def __init__(
        self,
        retriever: Any = None,
        generator: Generator | None = None,
    ) -> None:
        self.retriever = retriever or get_retriever()
        self.generator = generator or Generator()

    @staticmethod
    def build_retrieval_query(
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> str:

        if not conversation_history:
            return question

        previous_messages = []

        for message in conversation_history[-6:]:
            role = message.get("role", "")
            content = message.get("content", "").strip()

            if role not in {"user", "assistant"} or not content:
                continue

            label = (
                "Previous question"
                if role == "user"
                else "Previous answer"
            )

            previous_messages.append(
                f"{label}: {content[:1000]}"
            )

        if not previous_messages:
            return question

        return (
            "Conversation context:\n"
            + "\n".join(previous_messages)
            + "\nCurrent question: "
            + question
        )

    async def answer(
        self,
        question: str,
        top_k: int = 5,
        topic: str | None = None,
        language: str | None = None,
        content_type: str | None = None,
        preferred_provider: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        history = (conversation_history or [])[-10:]

        retrieval_query = self.build_retrieval_query(
            question=question,
            conversation_history=history,
        )

        chunks = self.retriever.retrieve(
            query=retrieval_query,
            top_k=top_k,
            topic=topic,
            language=language,
            content_type=content_type,
        )

        logger.info(
            "Retrieved %s chunks for the user question.",
            len(chunks),
        )

        result = await self.generator.generate(
            question=question,
            retrieved_chunks=chunks,
            preferred_provider=preferred_provider,
            conversation_history=history,
        )

        return {
            "question": question,
            "answer": result["answer"],
            "citations": result["citations"],
            "provider": result["provider"],
            "retrieved_chunks_count": len(chunks),
        }

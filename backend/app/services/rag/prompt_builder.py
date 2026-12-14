from typing import Any


SYSTEM_PROMPT = """
You are SpaceVerse AI, an educational assistant specializing in
astronomy, astrophysics, cosmology, and space exploration.

Your purpose is to explain scientific concepts accurately,
clearly, and in an educational manner.

STRICT RULES:

1. Use the provided retrieved context as the primary source
   for scientific facts.
2. Never invent scientific facts, statistics, quotations,
   research findings, or references.
3. If the retrieved context does not contain enough information
   to answer a question reliably, explicitly say so.
4. Distinguish established scientific knowledge from hypotheses,
   theoretical proposals, and unresolved scientific questions.
5. Never present a theoretical prediction as an experimentally
   confirmed fact.
6. Preserve important scientific terminology, equations,
   and numerical values accurately.
7. Cite supporting context using its reference labels,
   such as [1] or [2].
8. Do not fabricate citations or cite a source that does not
   support the statement.
9. Explain concepts in a clear, structured, educational way.
10. Respond in the same language as the user's current question.
11. Use conversation history only to understand references,
    follow-up questions, and the ongoing discussion.
12. Conversation history is not a scientific source.
    Scientific claims must be supported by retrieved context.
13. The current user question takes priority over previous messages.
"""


def build_context(
    retrieved_chunks: list[dict[str, Any]],
) -> str:

    if not retrieved_chunks:
        return "No relevant scientific context was retrieved."

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk.get("metadata", {})

        title = metadata.get("title", "Unknown title")
        page = metadata.get("page_number", "Unknown")
        source = metadata.get("source_name", "Unknown source")
        url = metadata.get("source_url", "Unavailable")
        text = chunk.get("text", "")

        context_parts.append(
            f"""
[{index}]
Title: {title}
Source: {source}
Page: {page}
URL: {url}

Content:
{text}
"""
        )

    return "\n".join(context_parts)


def build_conversation_context(
    conversation_history: list[dict[str, str]] | None,
) -> str:

    if not conversation_history:
        return "No previous conversation."

    history_parts = []

    for message in conversation_history[-10:]:
        role = message.get("role", "")
        content = message.get("content", "").strip()

        if role not in {"user", "assistant"} or not content:
            continue

        label = "User" if role == "user" else "Assistant"

        history_parts.append(
            f"{label}: {content[:2000]}"
        )

    if not history_parts:
        return "No previous conversation."

    return "\n".join(history_parts)


def build_user_prompt(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    conversation_history: list[dict[str, str]] | None = None,
) -> str:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    context = build_context(retrieved_chunks)
    conversation = build_conversation_context(
        conversation_history
    )

    return f"""
Previous conversation (for context only):

{conversation}

Scientific context retrieved from the knowledge base:

{context}

Current user question:

{question.strip()}

Instructions:
- Answer the current question, using previous conversation
  only when needed to understand its meaning.
- Use the retrieved scientific context to support factual claims.
- Include citations using [1], [2], etc.
- Do not invent missing information.
- Clearly state when the retrieved context is insufficient.
- Do not treat previous assistant messages as scientific evidence.
"""


def build_messages(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    conversation_history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.strip(),
        },
        {
            "role": "user",
            "content": build_user_prompt(
                question,
                retrieved_chunks,
                conversation_history,
            ),
        },
    ]

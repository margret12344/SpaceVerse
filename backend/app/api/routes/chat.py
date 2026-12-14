from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.dependencies import get_rag_service
from backend.app.core.exceptions import SpaceVerseException
from backend.app.schemas.chat import ChatRequest, ChatResponse
from backend.app.services.rag.rag_service import RAGService


router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    try:
        result = await rag_service.answer(
            question=request.question,
            topic=request.topic,
            language=request.language,
            content_type=request.content_type,
            preferred_provider=request.preferred_provider,
            conversation_history=[
                message.model_dump()
                for message in request.conversation_history
            ],
        )

        return ChatResponse(**result)

    except SpaceVerseException as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the question.",
        ) from exc

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from backend.app.api.routes import chat, health, sources, voice
from backend.app.core.config import settings
from backend.app.core.exceptions import SpaceVerseException
from backend.app.core.logging import get_logger


logger = get_logger(__name__)

app = FastAPI(
    title=settings.app_name,
    description="Educational AI chatbot for space science.",
    version="1.0.0",
    debug=settings.debug,
)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(sources.router)
app.include_router(voice.router)


@app.exception_handler(SpaceVerseException)
async def spaceverse_exception_handler(request, exc: SpaceVerseException):
    logger.error("Application error: %s", exc.message)

    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message},
    )


@app.get("/", tags=["Root"])
async def root() -> dict:
    return {
        "name": settings.app_name,
        "status": "running",
        "docs": "/docs",
    }

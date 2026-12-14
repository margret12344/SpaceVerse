
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from backend.app.schemas.voice import (
    SpeechToTextResponse,
    TextToSpeechRequest,
    TextToSpeechResponse,
)
from backend.app.services.voice.speech_to_text import transcribe_audio


router = APIRouter(prefix="/voice", tags=["Voice"])

ALLOWED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".webm",
    ".ogg",
}

MAX_AUDIO_SIZE = 20 * 1024 * 1024


@router.post(
    "/speech-to-text",
    response_model=SpeechToTextResponse,
)
async def speech_to_text(
    file: UploadFile = File(...),
) -> SpeechToTextResponse:
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported audio format.",
        )

    audio_data = await file.read(MAX_AUDIO_SIZE + 1)

    if not audio_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio file is empty.",
        )

    if len(audio_data) > MAX_AUDIO_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Audio file exceeds the 20 MB limit.",
        )

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_file.write(audio_data)
            temporary_path = Path(temporary_file.name)

        try:
            result = transcribe_audio(temporary_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        if not result["text"]:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No speech was detected in the audio.",
            )

        return SpeechToTextResponse(**result)

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Speech recognition failed.",
        ) from exc

    finally:
        await file.close()


@router.post(
    "/text-to-speech",
    response_model=TextToSpeechResponse,
)
async def text_to_speech(
    request: TextToSpeechRequest,
) -> TextToSpeechResponse:
    raise HTTPException(
        status_code=501,
        detail="Text-to-speech service is not implemented yet.",
    )

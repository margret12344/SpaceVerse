from functools import lru_cache
from pathlib import Path

from faster_whisper import WhisperModel

from backend.app.core.config import PROJECT_ROOT


MODEL_PATH = PROJECT_ROOT / "models" / "whisper"


@lru_cache(maxsize=1)
def get_whisper_model() -> WhisperModel:
    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8",
        download_root=str(MODEL_PATH),
        local_files_only=True,
    )


def transcribe_audio(audio_path: str | Path) -> dict:
    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError("Audio file was not found.")

    model = get_whisper_model()

    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,
        vad_filter=True,
    )

    text = " ".join(
        segment.text.strip()
        for segment in segments
        if segment.text.strip()
    ).strip()

    return {
        "text": text,
        "language": info.language,
        "duration_seconds": round(info.duration, 2),
    }

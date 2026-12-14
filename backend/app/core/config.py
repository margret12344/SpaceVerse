from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SETTINGS_FILE = PROJECT_ROOT / "config" / "settings.yaml"


def load_yaml_settings() -> dict[str, Any]:
    if not SETTINGS_FILE.exists():
        raise FileNotFoundError(
            f"Settings file not found: {SETTINGS_FILE}"
        )

    with SETTINGS_FILE.open("r", encoding="utf-8-sig") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise ValueError("settings.yaml must contain a YAML mapping.")

    return data


_yaml_settings = load_yaml_settings()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(
        default="SpaceVerse AI",
        validation_alias="APP_NAME",
    )
    app_env: str = Field(
        default="development",
        validation_alias="APP_ENV",
    )
    debug: bool = Field(
        default=True,
        validation_alias="DEBUG",
    )

    database_url: str = Field(
        default="sqlite:///./spaceverse.db",
        validation_alias="DATABASE_URL",
    )

    chroma_path: str = Field(
        default="vector_store/chroma",
        validation_alias="CHROMA_PATH",
    )
    chroma_collection: str = "spaceverse_knowledge"

    embedding_provider: str = "fastembed"
    embedding_model: str = "google/embeddinggemma-300m"
    embedding_dimensions: int = 768
    embedding_query_prefix: str = "task: search result | query: "
    embedding_document_prefix: str = "title: {title} | text: "

    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    openrouter_api_key: str | None = None

    @property
    def chroma_absolute_path(self) -> Path:
        path = Path(self.chroma_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()


def create_settings() -> Settings:
    app = _yaml_settings.get("app", {})
    database = _yaml_settings.get("database", {})
    vector_store = _yaml_settings.get("vector_store", {})
    embeddings = _yaml_settings.get("embeddings", {})

    defaults = {
        "app_name": app.get("name", "SpaceVerse AI"),
        "app_env": app.get("environment", "development"),
        "debug": app.get("debug", True),
        "database_url": database.get(
            "url", "sqlite:///./spaceverse.db"
        ),
        "chroma_path": vector_store.get(
            "path", "vector_store/chroma"
        ),
        "chroma_collection": vector_store.get(
            "collection_name", "spaceverse_knowledge"
        ),
        "embedding_provider": embeddings.get(
            "provider", "fastembed"
        ),
        "embedding_model": embeddings.get(
            "model_name", "google/embeddinggemma-300m"
        ),
        "embedding_dimensions": embeddings.get("dimensions", 768),
        "embedding_query_prefix": embeddings.get(
            "query_prefix", "task: search result | query: "
        ),
        "embedding_document_prefix": embeddings.get(
            "document_prefix", "title: {title} | text: "
        ),
    }

    return Settings(**defaults)


settings = create_settings()

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from `JASS_*` environment variables (or `.env`)."""

    model_config = SettingsConfigDict(env_prefix="JASS_", env_file=".env", extra="ignore")

    model_backend: Literal["auto", "template", "yolo", "dummy"] = "template"
    model_path: Path = Path("models/best.pt")
    template_dir: Path = Path("data/cards")
    device: str = "cpu"
    iou_threshold: float = 0.45
    # Keep classifier inference aligned with the 224px training and validation resolution.
    img_size: int = 224
    max_upload_mb: int = 10
    api_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()

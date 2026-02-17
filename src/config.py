from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    raw_data: Path = Path("data/raw")
    processed_data: Path = Path("data/processed")
    images_official: Path = Path("data/raw/images/official")
    images_user: Path = Path("data/raw/images/user")
    reports: Path = Path("data/reports")


@dataclass(frozen=True)
class ModelConfig:
    clip_model_name: str = "openai/clip-vit-base-patch32"
    sentiment_model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"
    topic_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class ScraperConfig:
    base_url: str = "https://www.makemytrip.com/hotels/"
    implicit_wait_seconds: int = 8
    page_load_timeout_seconds: int = 40
    action_delay_min: float = 1.5
    action_delay_max: float = 3.5
    scroll_pause_seconds: float = 2.0

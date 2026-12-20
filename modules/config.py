"""Application configuration."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "tubeshield.db"
THUMBNAIL_CACHE_DIR = DATA_DIR / "thumbnails"

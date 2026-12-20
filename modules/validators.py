"""Input validation helpers."""

from urllib.parse import urlparse


def is_youtube_channel_url(value: str) -> bool:
    """Return whether a value looks like a YouTube channel or user URL."""
    if not value or not value.strip():
        return False

    parsed = urlparse(value.strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.hostname not in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        return False

    path = parsed.path.rstrip("/").lower()
    return any(path.startswith(prefix) for prefix in ("/channel/", "/c/", "/@", "/user/"))

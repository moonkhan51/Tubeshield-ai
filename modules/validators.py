"""Input validation helpers."""

import re
from urllib.parse import urlparse


CHANNEL_ID_PATTERN = re.compile(r"^UC[\w-]{20,}$")
HANDLE_PATTERN = re.compile(r"^@[A-Za-z0-9._-]{3,}$")


def normalize_channel_input(value: str) -> str:
    """Turn a channel URL or plain identifier into a lookup value."""
    value = (value or "").strip()
    if not value:
        return ""

    parsed = urlparse(value)
    if parsed.hostname:
        if parsed.hostname not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
            return ""

        path_parts = [part for part in parsed.path.split("/") if part]
        if len(path_parts) >= 2 and path_parts[0].lower() in {"channel", "c", "user"}:
            return path_parts[1]
        if path_parts and path_parts[0].startswith("@"):
            return path_parts[0]

    if value.startswith("@"):
        return value
    if CHANNEL_ID_PATTERN.match(value):
        return value
    if re.match(r"^[A-Za-z0-9._-]{3,}$", value):
        return "@" + value

    return ""

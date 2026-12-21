"""Public and manually supplied transcript collection."""

import re
from dataclasses import dataclass


@dataclass
class TranscriptSegment:
    start: float
    duration: float
    text: str


class TranscriptUnavailableError(RuntimeError):
    """Raised when no permitted transcript is available."""


def fetch_public_transcript(
    video_id: str,
    languages: tuple[str, ...] = ("en", "en-US", "en-GB", "en-CA", "en-AU"),
    allow_fallback_language: bool = True,
) -> list[TranscriptSegment]:
    """Fetch a public transcript while preserving segment timestamps."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        raise TranscriptUnavailableError("Transcript support is not installed.") from exc

    fetched = None
    primary_exc: Exception | None = None
    try:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=list(languages))
    except AttributeError:
        try:
            fetched = YouTubeTranscriptApi().get_transcript(
                video_id,
                languages=list(languages),
            )
        except Exception as exc:
            primary_exc = exc
    except Exception as exc:
        primary_exc = exc

    if fetched is None and allow_fallback_language:
        try:
            api = YouTubeTranscriptApi()
            if hasattr(api, "list"):
                transcript_list = list(api.list(video_id))
            else:
                transcript_list = list(YouTubeTranscriptApi.list_transcripts(video_id))
            if transcript_list:
                preferred_prefixes = tuple(lang.lower().split("-")[0] for lang in languages)
                selected = next(
                    (
                        t
                        for t in transcript_list
                        if str(getattr(t, "language_code", "")).lower().startswith(preferred_prefixes)
                        and not getattr(t, "is_generated", False)
                    ),
                    None,
                ) or next(
                    (
                        t
                        for t in transcript_list
                        if str(getattr(t, "language_code", "")).lower().startswith(preferred_prefixes)
                    ),
                    transcript_list[0],
                )
                fetched = selected.fetch()
        except Exception:
            fetched = None

    if fetched is None:
        raise TranscriptUnavailableError(
            "No public transcript is available for this video, or access is restricted."
        ) from primary_exc

    segments = []
    for item in fetched:
        if isinstance(item, dict):
            segments.append(
                TranscriptSegment(
                    start=float(item.get("start", 0)),
                    duration=float(item.get("duration", 0)),
                    text=str(item.get("text", "")).strip(),
                )
            )
        else:
            segments.append(
                TranscriptSegment(
                    start=float(getattr(item, "start", 0)),
                    duration=float(getattr(item, "duration", 0)),
                    text=str(getattr(item, "text", "")).strip(),
                )
            )
    return segments


def parse_vtt_or_srt(filename: str, content: bytes) -> list[TranscriptSegment]:
    """Parse uploaded WebVTT or SRT text and preserve timestamps."""
    text = content.decode("utf-8-sig", errors="replace")
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if extension not in {"vtt", "srt"}:
        raise ValueError("Upload a .vtt or .srt transcript file.")

    timestamp_pattern = re.compile(
        r"(?:\d{2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*"
        r"(?:\d{2}:)?\d{2}:\d{2}[.,]\d{3}"
    )
    blocks = re.split(
        r"\n\s*\n",
        text.replace("\r\n", "\n").replace("\r", "\n"),
    )
    segments = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        timestamp_line = next(
            (line for line in lines if timestamp_pattern.search(line)),
            None,
        )
        if not timestamp_line:
            continue
        times = re.findall(
            r"(?:\d{2}:)?\d{2}:\d{2}[.,]\d{3}",
            timestamp_line,
        )
        if len(times) != 2:
            continue
        start = _parse_timestamp(times[0])
        end = _parse_timestamp(times[1])
        timestamp_index = lines.index(timestamp_line)
        caption = " ".join(lines[timestamp_index + 1:])
        if caption:
            segments.append(
                TranscriptSegment(
                    start=start,
                    duration=max(0.0, end - start),
                    text=caption,
                )
            )

    if not segments:
        raise ValueError("No timestamped transcript segments were found.")
    return segments


def segments_to_text(segments: list[TranscriptSegment]) -> str:
    """Convert timestamped segments into readable text."""
    return "\n".join(
        f"[{_format_timestamp(segment.start)}] {segment.text}"
        for segment in segments
    )


def _parse_timestamp(value: str) -> float:
    value = value.replace(",", ".")
    parts = value.split(":")
    return sum(
        float(part) * (60 ** index)
        for index, part in enumerate(reversed(parts))
    )


def _format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

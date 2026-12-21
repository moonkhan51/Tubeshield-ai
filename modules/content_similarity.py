"""Explainable transcript structure and similarity analysis."""

from dataclasses import asdict, dataclass
import re
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.transcripts import TranscriptSegment


@dataclass
class VideoContentProfile:
    video_id: str
    title: str
    full_text: str
    hook_text: str
    middle_text: str
    ending_text: str
    section_method: str
    hook_type: str


@dataclass
class PairComparison:
    video_a: str
    video_b: str
    hook_similarity: float
    middle_similarity: float
    ending_similarity: float
    full_similarity: float
    hook_excerpt_a: str
    hook_excerpt_b: str
    ending_excerpt_a: str
    ending_excerpt_b: str
    video_a_id: str
    video_b_id: str
    middle_excerpt_a: str
    middle_excerpt_b: str
    full_excerpt_a: str
    full_excerpt_b: str


def clean_text(text: str) -> str:
    """Normalize whitespace and remove subtitle clutter."""
    text = re.sub(r"\[[^\]]*\]", " ", text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sections(
    segments: list[TranscriptSegment],
) -> tuple[str, str, str, str]:
    """Split a transcript into hook, middle and ending sections."""
    if not segments:
        return "", "", "", "unavailable"

    text_segments = [segment for segment in segments if clean_text(segment.text)]
    if not text_segments:
        return "", "", "", "unavailable"

    timestamped = any(
        segment.start > 0 or segment.duration > 0
        for segment in text_segments
    )

    if timestamped:
        hook_segments = [
            segment for segment in text_segments
            if segment.start <= 30.0
        ]
        estimated_end = max(
            segment.start + segment.duration
            for segment in text_segments
        )
        ending_start = max(0.0, estimated_end - 30.0)
        ending_segments = [
            segment for segment in text_segments
            if segment.start >= ending_start
        ]
        ending_ids = {id(segment) for segment in ending_segments}
        hook_ids = {id(segment) for segment in hook_segments}
        middle_segments = [
            segment for segment in text_segments
            if id(segment) not in ending_ids
            and id(segment) not in hook_ids
        ]
        hook = clean_text(" ".join(segment.text for segment in hook_segments))
        middle = clean_text(" ".join(segment.text for segment in middle_segments))
        ending = clean_text(" ".join(segment.text for segment in ending_segments))
        return hook, middle, ending, "timestamped first/last 30 seconds"

    full_text = clean_text(" ".join(segment.text for segment in text_segments))
    if len(full_text) <= 600:
        return full_text, "", full_text, "untimestamped short-transcript estimate"

    opening_chars = max(120, int(len(full_text) * 0.20))
    ending_chars = max(120, int(len(full_text) * 0.20))
    hook = full_text[:opening_chars]
    ending = full_text[-ending_chars:]
    middle_start = opening_chars
    middle_end = len(full_text) - ending_chars
    middle = full_text[middle_start:middle_end] if middle_end > middle_start else ""
    return hook, middle, ending, "untimestamped proportional estimate"


def classify_hook(hook_text: str) -> str:
    """Classify a hook using transparent wording patterns."""
    text = clean_text(hook_text).lower()
    if not text:
        return "unavailable"
    if "?" in text:
        return "question"
    if re.search(r"\b(stop|wait|watch|imagine|did you know|what if)\b", text):
        return "curiosity or call-to-pause"
    if re.search(
        r"\b(shocking|unbelievable|secret|mistake|never|huge|insane|worst|best)\b",
        text,
    ):
        return "attention or claim"
    if re.search(r"\b(this is|today i|in this video|i tried|i was)\b", text):
        return "story or introduction"
    return "direct introduction"


def build_profile(
    video_id: str,
    title: str,
    segments: list[TranscriptSegment],
) -> VideoContentProfile:
    """Build a single video's explainable content profile."""
    hook, middle, ending, section_method = split_sections(segments)
    full_text = clean_text(" ".join(segment.text for segment in segments))
    return VideoContentProfile(
        video_id=video_id,
        title=title,
        full_text=full_text,
        hook_text=hook,
        middle_text=middle,
        ending_text=ending,
        section_method=section_method,
        hook_type=classify_hook(hook),
    )


def tfidf_similarity(text_a: str, text_b: str) -> float:
    """Return TF-IDF cosine similarity for two transcripts."""
    texts = [clean_text(text_a), clean_text(text_b)]
    if not all(texts):
        return 0.0
    if texts[0] == texts[1]:
        return 1.0

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            lowercase=True,
        )
        matrix = vectorizer.fit_transform(texts)
        score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return round(float(score), 4)
    except ValueError:
        return 0.0


def shared_ngram_excerpt(text_a: str, text_b: str, n: int = 5) -> str:
    """Find an exact shared n-gram phrase, if one exists."""
    words_a = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", clean_text(text_a).lower())
    words_b = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", clean_text(text_b).lower())
    if len(words_a) < n or len(words_b) < n:
        return ""

    phrases_b = set(
        " ".join(words_b[index:index + n])
        for index in range(len(words_b) - n + 1)
    )
    for index in range(len(words_a) - n + 1):
        phrase = " ".join(words_a[index:index + n])
        if phrase in phrases_b:
            return clean_text(phrase)
    return ""


def repeated_phrases(
    profiles: Iterable[VideoContentProfile],
    section: str,
    n: int = 5,
) -> list[dict]:
    """Find exact repeated phrases across at least two videos."""
    by_phrase: dict[str, dict[str, dict[str, str]]] = {}
    excerpt_by_phrase: dict[str, str] = {}

    for profile_index, profile in enumerate(profiles):
        text = getattr(profile, section)
        words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", clean_text(text).lower())
        seen = set()
        profile_key = profile.video_id or f"profile-{profile_index}"
        for index in range(len(words) - n + 1):
            phrase = " ".join(words[index:index + n])
            if len(phrase) < 20 or phrase in seen:
                continue
            seen.add(phrase)
            by_phrase.setdefault(phrase, {})[profile_key] = {
                "video_id": profile.video_id,
                "video_title": profile.title,
            }
            excerpt_by_phrase.setdefault(
                phrase,
                _phrase_evidence(clean_text(text), phrase),
            )

    findings = [
        {
            "phrase": phrase,
            "video_ids": sorted(
                {
                    item["video_id"]
                    for item in profiles_by_key.values()
                    if item["video_id"]
                }
            ),
            "video_titles": sorted(
                {item["video_title"] for item in profiles_by_key.values()}
            ),
            "video_count": len(profiles_by_key),
            "evidence_excerpt": excerpt_by_phrase[phrase],
        }
        for phrase, profiles_by_key in by_phrase.items()
        if len(profiles_by_key) >= 2
    ]
    return sorted(findings, key=lambda finding: finding["video_count"], reverse=True)[:10]


def _phrase_evidence(text: str, phrase: str) -> str:
    """Extract a short excerpt centered on an actual repeated phrase."""
    normalized = clean_text(text)
    position = normalized.lower().find(phrase.lower())
    if position < 0:
        return normalized[:500]
    start = max(0, position - 100)
    end = min(len(normalized), position + len(phrase) + 140)
    excerpt = normalized[start:end].strip()
    if start > 0:
        excerpt = "..." + excerpt
    if end < len(normalized):
        excerpt = excerpt + "..."
    return excerpt


def analyze_channel_content(
    videos: list[dict],
) -> dict:
    """Analyze transcript-bearing videos and return an explainable report."""
    profiles = []
    missing = []

    for video in videos:
        segments = video.get("segments")
        title = video.get("title") or video.get("video_id") or "Untitled video"
        if not segments:
            missing.append(title)
            continue
        profiles.append(
            build_profile(
                video_id=video.get("video_id", ""),
                title=title,
                segments=segments,
            )
        )

    pairwise = []
    for index, profile_a in enumerate(profiles):
        for profile_b in profiles[index + 1:]:
            pairwise.append(
                asdict(
                    PairComparison(
                        video_a=profile_a.title,
                        video_b=profile_b.title,
                        hook_similarity=tfidf_similarity(
                            profile_a.hook_text,
                            profile_b.hook_text,
                        ),
                        middle_similarity=tfidf_similarity(
                            profile_a.middle_text,
                            profile_b.middle_text,
                        ),
                        ending_similarity=tfidf_similarity(
                            profile_a.ending_text,
                            profile_b.ending_text,
                        ),
                        full_similarity=tfidf_similarity(
                            profile_a.full_text,
                            profile_b.full_text,
                        ),
                        hook_excerpt_a=profile_a.hook_text[:300],
                        hook_excerpt_b=profile_b.hook_text[:300],
                        ending_excerpt_a=profile_a.ending_text[:300],
                        ending_excerpt_b=profile_b.ending_text[:300],
                        video_a_id=profile_a.video_id,
                        video_b_id=profile_b.video_id,
                        middle_excerpt_a=profile_a.middle_text[:300],
                        middle_excerpt_b=profile_b.middle_text[:300],
                        full_excerpt_a=profile_a.full_text[:300],
                        full_excerpt_b=profile_b.full_text[:300],
                    )
                )
            )

    repeated_openings = repeated_phrases(profiles, "hook_text")
    repeated_endings = repeated_phrases(profiles, "ending_text")
    repeated_middle = repeated_phrases(profiles, "middle_text")
    hook_types = {}
    for profile in profiles:
        hook_types[profile.hook_type] = hook_types.get(profile.hook_type, 0) + 1

    ending_promise_resolution = []
    for profile in profiles:
        overlap = tfidf_similarity(profile.hook_text, profile.ending_text)
        ending_promise_resolution.append(
            {
                "video_title": profile.title,
                "opening_excerpt": profile.hook_text[:300],
                "ending_excerpt": profile.ending_text[:300],
                "text_overlap_score": overlap,
                "interpretation": (
                    "Possible textual overlap; it does not prove that the "
                    "opening promise was resolved."
                ),
            }
        )

    recommendations = []
    if repeated_openings:
        recommendations.append(
            "Use a wider range of opening questions, introductions or story setups "
            "instead of repeating the same phrase."
        )
    if repeated_middle:
        recommendations.append(
            "Review repeated middle passages and replace recycled explanations or "
            "examples with video-specific evidence."
        )
    if repeated_endings:
        recommendations.append(
            "Create distinct closes and calls to action while keeping the ending "
            "consistent with the promise made in the opening."
        )
    if not repeated_openings and not repeated_middle and not repeated_endings:
        recommendations.append(
            "No strong repeated transcript passage was detected. Continue reviewing "
            "meaningful originality, visuals and topic-specific contribution."
        )

    return {
        "videos_analyzed": len(profiles),
        "missing_transcripts": missing,
        "hook_types": hook_types,
        "repeated_openings": repeated_openings,
        "repeated_middle": repeated_middle,
        "repeated_endings": repeated_endings,
        "pairwise": pairwise,
        "ending_promise_resolution": ending_promise_resolution,
        "recommendations": recommendations,
        "caution": (
            "Text similarity is descriptive evidence only. It does not prove "
            "copied content, policy infringement or monetization outcome."
        ),
    }

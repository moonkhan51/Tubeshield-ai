"""Channel metadata, format, Shorts, and upload-cadence intelligence."""

from datetime import datetime, timezone
from hashlib import sha256
import re
from typing import Any
from urllib.parse import urlsplit

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "your", "have", "what",
    "when", "where", "which", "about", "into", "over", "after", "before", "will",
    "just", "more", "some", "than", "them", "then", "they", "their", "there",
    "these", "those", "very", "also", "been", "being", "does", "doing", "done",
    "here", "how", "like", "make", "only", "other", "such", "were", "while",
    "would", "could", "should", "video", "youtube", "shorts", "watch", "know",
    "want", "need", "best", "ever", "most", "much", "many", "really",
}
_URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_HASHTAG_PATTERN = re.compile(r"(?<!\w)#([A-Za-z0-9_]+)")
_PUNCT_BURST_PATTERN = re.compile(r"(?:!{3,}|\?{3,}|\?!+|!\?+)")

_HIGH_SIGNAL_TYPES = {
    "excessive_hashtags",
    "description_keyword_stuffing",
    "repeated_title_pattern",
    "repeated_title_prefix",
    "title_transcript_mismatch",
}

_ATTRIBUTION_OR_SOCIAL_DOMAINS = {
    "creativecommons.org",
    "commons.wikimedia.org",
    "wikimedia.org",
    "wikipedia.org",
    "en.wikipedia.org",
    "nasa.gov",
    "doi.org",
    "arxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "nature.com",
    "science.org",
    "youtube.com",
    "www.youtube.com",
    "youtu.be",
    "twitter.com",
    "x.com",
    "instagram.com",
    "www.instagram.com",
    "facebook.com",
    "www.facebook.com",
    "tiktok.com",
    "www.tiktok.com",
    "patreon.com",
    "www.patreon.com",
    "spotify.com",
    "open.spotify.com",
    "podcasts.apple.com",
    "github.com",
}

_CREDIT_HEADER_PATTERN = re.compile(
    r"\b(?:patron|patreon|supporter|supporters|credits|special thanks|"
    r"thank you to|thanks to|sources|references|music by|stock footage)\b",
    re.IGNORECASE,
)


def _evidence_id(kind: str, identity: tuple[str, ...]) -> str:
    value = "|".join(("metadata", kind, *identity))
    digest = sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"metadata-{digest}"


def _parse_published_at(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _tfidf_pairs(texts: list[str], threshold: float) -> list[tuple[int, int, float]]:
    if len(texts) < 2:
        return []
    cleaned = [re.sub(r"\s+", " ", (t or "").strip()) for t in texts]
    non_empty_indices = [i for i, t in enumerate(cleaned) if t]
    if len(non_empty_indices) < 2:
        return []

    sub_texts = [cleaned[i] for i in non_empty_indices]
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            lowercase=True,
        )
        matrix = vectorizer.fit_transform(sub_texts)
        sim = cosine_similarity(matrix)
    except ValueError:
        return []

    results: list[tuple[int, int, float]] = []
    for a_pos in range(len(non_empty_indices)):
        for b_pos in range(a_pos + 1, len(non_empty_indices)):
            score = float(sim[a_pos, b_pos])
            if score >= threshold:
                results.append(
                    (non_empty_indices[a_pos], non_empty_indices[b_pos], round(score, 4))
                )
    return results


def _transcript_text_map(transcript_videos: list[dict] | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not transcript_videos:
        return mapping
    for item in transcript_videos:
        video_id = str(item.get("video_id") or "")
        if not video_id:
            continue
        segments = item.get("segments") or []
        parts = []
        for seg in segments:
            if isinstance(seg, dict):
                parts.append(str(seg.get("text", "")))
            else:
                parts.append(str(getattr(seg, "text", "")))
        joined = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if joined:
            mapping[video_id] = joined
    return mapping


def _extract_keywords(text: str, min_len: int = 4) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {
        tok
        for tok in tokens
        if len(tok) >= min_len and tok not in _STOP_WORDS and not tok.isdigit()
    }


def _is_proper_name_list(parts: list[str]) -> bool:
    """Return True when comma-separated items look like human credit/supporter names."""
    name_like = 0
    for part in parts:
        tokens = part.split()
        if 2 <= len(tokens) <= 4 and all(
            token[0].isupper() and any(ch.isalpha() for ch in token)
            for token in tokens
        ):
            name_like += 1
    return bool(parts) and (name_like / len(parts)) >= 0.55


def _detect_keyword_stuffing(description: str) -> str | None:
    lines = (description or "").splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        prev_context = " ".join(lines[max(0, idx - 2):idx + 1])
        for sep in (",", "|"):
            parts = [p.strip() for p in stripped.split(sep) if p.strip()]
            if len(parts) >= 12:
                short_terms = sum(1 for p in parts if len(p.split()) <= 4)
                if short_terms / len(parts) >= 0.75:
                    if _is_proper_name_list(parts) or _CREDIT_HEADER_PATTERN.search(prev_context):
                        continue
                    return stripped[:240]
    return None


def _clean_external_urls(description: str) -> list[str]:
    """Extract cleaned external URLs excluding standard attribution/citation/social domains."""
    cleaned: list[str] = []
    for raw in _URL_PATTERN.findall(description or ""):
        url = raw.rstrip(".,;:)]}'\"")
        host = (urlsplit(url).hostname or "").lower()
        if any(
            host == domain or host.endswith("." + domain)
            for domain in _ATTRIBUTION_OR_SOCIAL_DOMAINS
        ):
            continue
        cleaned.append(url)
    return cleaned


def _is_sensational_title(title: str) -> tuple[bool, dict[str, Any]]:
    alpha_words = re.findall(r"[A-Za-z]{2,}", title or "")
    upper_words = [w for w in alpha_words if w.isupper()]
    caps_ratio = (len(upper_words) / len(alpha_words)) if alpha_words else 0.0
    has_burst = bool(_PUNCT_BURST_PATTERN.search(title or ""))
    excessive_caps = len(alpha_words) >= 4 and caps_ratio >= 0.50
    return (excessive_caps or has_burst), {
        "caps_ratio": round(caps_ratio, 3),
        "has_punctuation_burst": has_burst,
    }


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def _format_and_cadence_summary(videos: list[dict]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    shorts_count = 0
    long_form_count = 0
    unknown_duration_count = 0
    made_for_kids_count = 0
    durations: list[int] = []
    timestamps: list[tuple[datetime, dict]] = []

    for video in videos:
        duration = video.get("duration_seconds")
        is_short = video.get("is_short")
        if is_short is True:
            shorts_count += 1
        elif duration is None:
            unknown_duration_count += 1
        else:
            long_form_count += 1

        if isinstance(duration, (int, float)) and duration > 0:
            durations.append(int(duration))

        if video.get("made_for_kids") is True:
            made_for_kids_count += 1

        dt = _parse_published_at(video.get("published_at"))
        if dt is not None:
            timestamps.append((dt, video))

    total = len(videos)
    shorts_ratio = round(shorts_count / total, 3) if total else 0.0
    avg_duration = round(sum(durations) / len(durations), 1) if durations else None

    max_in_24h = 0
    burst_videos: list[dict] = []
    avg_per_day: float | None = None

    if timestamps:
        timestamps.sort(key=lambda pair: pair[0])
        if len(timestamps) >= 2:
            span_days = max(
                (timestamps[-1][0] - timestamps[0][0]).total_seconds() / 86400.0,
                1.0,
            )
            avg_per_day = round(len(timestamps) / span_days, 2)
        for start_idx, (start_dt, _) in enumerate(timestamps):
            window = [
                pair[1]
                for pair in timestamps[start_idx:]
                if (pair[0] - start_dt).total_seconds() <= 86400.0
            ]
            if len(window) > max_in_24h:
                max_in_24h = len(window)
                burst_videos = window

    summary = {
        "shorts_count": shorts_count,
        "long_form_count": long_form_count,
        "unknown_duration_count": unknown_duration_count,
        "shorts_ratio": shorts_ratio,
        "made_for_kids_count": made_for_kids_count,
        "avg_duration_seconds": avg_duration,
        "max_uploads_in_24h": max_in_24h,
        "avg_uploads_per_day": avg_per_day,
    }

    burst_evidence = None
    if max_in_24h >= 4 or (avg_per_day is not None and avg_per_day >= 3.0 and len(timestamps) >= 4):
        target_videos = burst_videos if max_in_24h >= 4 else [v for _, v in timestamps]
        ids = sorted({str(v.get("video_id") or "") for v in target_videos if v.get("video_id")})
        titles = sorted({str(v.get("title") or "") for v in target_videos if v.get("title")})
        burst_evidence = {
            "evidence_id": _evidence_id("upload-cadence", tuple(ids) or tuple(titles)),
            "category": "metadata",
            "type": "high_upload_cadence",
            "video_ids": ids,
            "video_titles": titles,
            "excerpts": [
                {
                    "section": "publish_schedule",
                    "text": (
                        f"Peak {max_in_24h} uploads within 24 hours"
                        + (f" (sample average {avg_per_day}/day)." if avg_per_day is not None else ".")
                    ),
                }
            ],
            "metrics": {
                "max_uploads_in_24h": max_in_24h,
                "avg_uploads_per_day": avg_per_day,
            },
            "confidence": "Low",
            "why_it_matters": (
                "High-frequency upload bursts can resemble automated or mass-produced "
                "publishing, though news, live-clip, and Shorts channels often post "
                "frequently for legitimate reasons."
            ),
        }

    return summary, burst_evidence


def analyze_channel_metadata(
    videos: list[dict],
    transcript_videos: list[dict] | None = None,
) -> dict:
    """Analyze titles, descriptions, tags, format mix, and upload cadence."""
    if not videos:
        return {
            "videos_analyzed": 0,
            "status": "NOT ASSESSED",
            "level": "NOT ASSESSED",
            "format_summary": {
                "shorts_count": 0,
                "long_form_count": 0,
                "unknown_duration_count": 0,
                "shorts_ratio": 0.0,
                "made_for_kids_count": 0,
                "avg_duration_seconds": None,
                "max_uploads_in_24h": 0,
                "avg_uploads_per_day": None,
            },
            "evidence": [],
            "recommendations": [],
            "caution": (
                "Metadata indicators are advisory review cues only. They do not "
                "prove spam, deception, or a YouTube policy violation."
            ),
        }

    evidence: list[dict] = []
    video_ids_all = [str(v.get("video_id") or f"video-{i}") for i, v in enumerate(videos)]
    titles_all = [str(v.get("title") or "") for v in videos]
    descriptions_all = [str(v.get("description") or "") for v in videos]

    # 1a. Pairwise title similarity
    for idx_a, idx_b, score in _tfidf_pairs(titles_all, threshold=0.72):
        ids = sorted({video_ids_all[idx_a], video_ids_all[idx_b]})
        titles = sorted({titles_all[idx_a], titles_all[idx_b]})
        evidence.append(
            {
                "evidence_id": _evidence_id("title-pair", tuple(ids)),
                "category": "metadata",
                "type": "repeated_title_pattern",
                "video_ids": ids,
                "video_titles": titles,
                "excerpts": [
                    {"section": "title", "text": titles_all[idx_a]},
                    {"section": "title", "text": titles_all[idx_b]},
                ],
                "metrics": {"title_similarity": score},
                "confidence": "Moderate" if score >= 0.85 else "Low",
                "why_it_matters": (
                    "Very similar video titles across uploads can signal a templated "
                    "series or repetitive packaging; verify whether each video delivers "
                    "distinct value."
                ),
            }
        )

    # 1b. Repeated 4+ word title prefix across >= 3 videos
    prefix_groups: dict[str, list[int]] = {}
    for idx, title in enumerate(titles_all):
        words = re.findall(r"[A-Za-z0-9']+", title.lower())
        if len(words) >= 4:
            prefix = " ".join(words[:4])
            prefix_groups.setdefault(prefix, []).append(idx)
    for prefix, indices in prefix_groups.items():
        if len(indices) >= 3:
            ids = sorted({video_ids_all[i] for i in indices})
            titles = sorted({titles_all[i] for i in indices})
            evidence.append(
                {
                    "evidence_id": _evidence_id("title-prefix", (prefix, *ids)),
                    "category": "metadata",
                    "type": "repeated_title_prefix",
                    "video_ids": ids,
                    "video_titles": titles,
                    "excerpts": [{"section": "title_prefix", "text": prefix}],
                    "metrics": {"video_count": len(indices)},
                    "confidence": "Moderate",
                    "why_it_matters": (
                        "Three or more videos share the exact same opening title formula. "
                        "Recurring series titles are common, but overly uniform packaging "
                        "should be reviewed alongside content originality."
                    ),
                }
            )

    # 1c. Sensationalism / clickbait formatting cues
    sensational_videos: list[tuple[int, dict[str, Any]]] = []
    for idx, title in enumerate(titles_all):
        flagged, metrics = _is_sensational_title(title)
        if flagged:
            sensational_videos.append((idx, metrics))
    if sensational_videos:
        ids = sorted({video_ids_all[i] for i, _ in sensational_videos})
        titles = sorted({titles_all[i] for i, _ in sensational_videos})
        evidence.append(
            {
                "evidence_id": _evidence_id("sensational-titles", tuple(ids)),
                "category": "metadata",
                "type": "sensational_title_formatting",
                "video_ids": ids,
                "video_titles": titles,
                "excerpts": [
                    {"section": "title", "text": titles_all[i]}
                    for i, _ in sensational_videos[:5]
                ],
                "metrics": {
                    "flagged_count": len(sensational_videos),
                    "total_videos": len(videos),
                },
                "confidence": "Low",
                "why_it_matters": (
                    "Heavy ALL-CAPS or repeated exclamation/question bursts can look "
                    "like clickbait packaging; ensure the video delivers accurately on "
                    "the promise in the title."
                ),
            }
        )

    # 2. Title-to-transcript mismatch cue
    transcripts_by_id = _transcript_text_map(transcript_videos)
    for idx, video in enumerate(videos):
        vid = video_ids_all[idx]
        transcript_text = transcripts_by_id.get(vid, "")
        if not transcript_text:
            continue
        transcript_words = re.findall(r"[A-Za-z0-9']+", transcript_text.lower())
        if len(transcript_words) < 50:
            continue
        title_keywords = _extract_keywords(titles_all[idx])
        if len(title_keywords) < 3:
            continue
        transcript_word_set = set(transcript_words)
        overlap = title_keywords & transcript_word_set
        if not overlap:
            evidence.append(
                {
                    "evidence_id": _evidence_id("title-mismatch", (vid,)),
                    "category": "metadata",
                    "type": "title_transcript_mismatch",
                    "video_ids": [vid],
                    "video_titles": [titles_all[idx]],
                    "excerpts": [
                        {"section": "title", "text": titles_all[idx]},
                        {"section": "transcript_start", "text": transcript_text[:220]},
                    ],
                    "metrics": {
                        "title_keywords_checked": len(title_keywords),
                        "matched_keywords": 0,
                        "transcript_word_count": len(transcript_words),
                    },
                    "confidence": "Low",
                    "why_it_matters": (
                        "Possible metadata-vs-content mismatch review cue: none of the "
                        "main title keywords appeared in the available transcript. "
                        "Synonyms, visual context, or auto-caption errors can explain this."
                    ),
                }
            )

    # 3a. Boilerplate descriptions (grouped into one channel-level observation)
    boilerplate_pairs = [
        (idx_a, idx_b, score)
        for idx_a, idx_b, score in _tfidf_pairs(descriptions_all, threshold=0.80)
        if len(descriptions_all[idx_a].strip()) >= 40
        and len(descriptions_all[idx_b].strip()) >= 40
    ]
    if boilerplate_pairs:
        bp_indices = sorted({i for pair in boilerplate_pairs for i in pair[:2]})
        ids = sorted({video_ids_all[i] for i in bp_indices})
        titles = sorted({titles_all[i] for i in bp_indices})
        max_sim = max(score for _, _, score in boilerplate_pairs)
        evidence.append(
            {
                "evidence_id": _evidence_id("description-boilerplate", tuple(ids)),
                "category": "metadata",
                "type": "boilerplate_description",
                "video_ids": ids,
                "video_titles": titles,
                "excerpts": [
                    {"section": "description", "text": descriptions_all[bp_indices[0]][:220]},
                ],
                "metrics": {
                    "matched_pairs": len(boilerplate_pairs),
                    "affected_videos": len(bp_indices),
                    "max_description_similarity": max_sim,
                },
                "confidence": "Low",
                "why_it_matters": (
                    "Highly similar descriptions can reflect standard channel links, "
                    "credits, and disclaimers, or copy-pasted video packaging lacking "
                    "video-specific detail."
                ),
            }
        )

    # 3b/3c/3d. Hashtags (>15), keyword stuffing, non-attribution external link density (>=8)
    high_link_indices: list[tuple[int, list[str]]] = []
    for idx, desc in enumerate(descriptions_all):
        if not desc:
            continue
        vid = video_ids_all[idx]
        title = titles_all[idx]

        hashtags = _HASHTAG_PATTERN.findall(desc)
        if len(hashtags) > 15:
            evidence.append(
                {
                    "evidence_id": _evidence_id("excessive-hashtags", (vid,)),
                    "category": "metadata",
                    "type": "excessive_hashtags",
                    "video_ids": [vid],
                    "video_titles": [title],
                    "excerpts": [
                        {
                            "section": "hashtags",
                            "text": " ".join(f"#{tag}" for tag in hashtags[:20]),
                        }
                    ],
                    "metrics": {"hashtag_count": len(hashtags)},
                    "confidence": "High",
                    "why_it_matters": (
                        "YouTube's spam policy states that adding more than 15 hashtags "
                        "to a video causes all hashtags on that video to be ignored and may "
                        "trigger spam review."
                    ),
                }
            )

        stuffed_line = _detect_keyword_stuffing(desc)
        if stuffed_line:
            evidence.append(
                {
                    "evidence_id": _evidence_id("keyword-stuffing", (vid,)),
                    "category": "metadata",
                    "type": "description_keyword_stuffing",
                    "video_ids": [vid],
                    "video_titles": [title],
                    "excerpts": [{"section": "description", "text": stuffed_line}],
                    "metrics": {"detected": 1},
                    "confidence": "Moderate",
                    "why_it_matters": (
                        "Long comma- or pipe-separated keyword lists inside a description "
                        "can look like tag stuffing, which YouTube discourages under its "
                        "spam and misleading metadata policies."
                    ),
                }
            )

        urls = _clean_external_urls(desc)
        if len(urls) >= 8:
            high_link_indices.append((idx, urls))

    if high_link_indices:
        ids = sorted({video_ids_all[i] for i, _ in high_link_indices})
        titles = sorted({titles_all[i] for i, _ in high_link_indices})
        max_urls = max(len(u) for _, u in high_link_indices)
        sample_urls = high_link_indices[0][1][:5]
        evidence.append(
            {
                "evidence_id": _evidence_id("link-density", tuple(ids)),
                "category": "metadata",
                "type": "high_external_link_density",
                "video_ids": ids,
                "video_titles": titles,
                "excerpts": [{"section": "links", "text": ", ".join(sample_urls)}],
                "metrics": {
                    "affected_videos": len(high_link_indices),
                    "max_url_count": max_urls,
                },
                "confidence": "Low",
                "why_it_matters": (
                    "A high number of non-attribution external links can draw affiliate "
                    "or link-spam scrutiny; confirm every destination is legitimate and relevant."
                ),
            }
        )

    # 4. Tag hygiene (grouped per channel to avoid per-video inflation)
    tag_sets: list[tuple[int, set[str]]] = []
    excessive_tag_indices: list[tuple[int, list[str]]] = []
    for idx, video in enumerate(videos):
        raw_tags = video.get("tags") or []
        if not isinstance(raw_tags, list):
            continue
        tags_clean = [str(t).strip() for t in raw_tags if str(t).strip()]
        if len(tags_clean) >= 30:
            excessive_tag_indices.append((idx, tags_clean))
        if tags_clean:
            tag_sets.append((idx, {t.lower() for t in tags_clean}))

    if excessive_tag_indices:
        ids = sorted({video_ids_all[i] for i, _ in excessive_tag_indices})
        titles = sorted({titles_all[i] for i, _ in excessive_tag_indices})
        evidence.append(
            {
                "evidence_id": _evidence_id("excessive-tags", tuple(ids)),
                "category": "metadata",
                "type": "excessive_tags",
                "video_ids": ids,
                "video_titles": titles,
                "excerpts": [
                    {"section": "tags", "text": ", ".join(excessive_tag_indices[0][1][:20])}
                ],
                "metrics": {
                    "affected_videos": len(excessive_tag_indices),
                    "max_tag_count": max(len(t) for _, t in excessive_tag_indices),
                },
                "confidence": "Low",
                "why_it_matters": (
                    "A large number of tags increases the chance of irrelevant or "
                    "repetitive tags. Keep tags accurate and directly tied to the video."
                ),
            }
        )

    # Near-identical tag lists across >= 3 videos (Jaccard >= 0.85)
    tag_clusters: list[list[int]] = []
    for idx, tset in tag_sets:
        placed = False
        for cluster in tag_clusters:
            rep_set = next(s for i, s in tag_sets if i == cluster[0])
            if _jaccard(tset, rep_set) >= 0.85:
                cluster.append(idx)
                placed = True
                break
        if not placed:
            tag_clusters.append([idx])
    for cluster in tag_clusters:
        if len(cluster) >= 3:
            ids = sorted({video_ids_all[i] for i in cluster})
            titles = sorted({titles_all[i] for i in cluster})
            evidence.append(
                {
                    "evidence_id": _evidence_id("repeated-tags", tuple(ids)),
                    "category": "metadata",
                    "type": "repeated_tag_lists",
                    "video_ids": ids,
                    "video_titles": titles,
                    "excerpts": [
                        {
                            "section": "tags",
                            "text": ", ".join(sorted(next(s for i, s in tag_sets if i == cluster[0]))[:15]),
                        }
                    ],
                    "metrics": {"video_count": len(cluster)},
                    "confidence": "Low",
                    "why_it_matters": (
                        "Near-identical tag lists across three or more uploads can reflect "
                        "copy-pasted templates rather than video-specific metadata."
                    ),
                }
            )

    # 5. Format, Shorts, and upload cadence
    format_summary, burst_evidence = _format_and_cadence_summary(videos)
    if burst_evidence:
        evidence.append(burst_evidence)

    # Qualitative indicator level: only high-signal spam/template cues can elevate
    high_signal_types_present = {
        item["type"] for item in evidence if item["type"] in _HIGH_SIGNAL_TYPES
    }
    high_signal_count = sum(1 for item in evidence if item["type"] in _HIGH_SIGNAL_TYPES)
    if high_signal_count >= 2 or len(high_signal_types_present) >= 2:
        level = "Elevated"
    elif high_signal_count == 1:
        level = "Moderate"
    else:
        level = "Low"

    status = (
        "METADATA PATTERNS OBSERVED"
        if evidence
        else "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
    )

    recommendations = _build_recommendations(evidence)

    return {
        "videos_analyzed": len(videos),
        "status": status,
        "level": level,
        "format_summary": format_summary,
        "evidence": evidence,
        "recommendations": recommendations,
        "caution": (
            "Metadata indicators are advisory review cues only. They do not "
            "prove spam, deception, or a YouTube policy violation."
        ),
    }


def _build_recommendations(evidence: list[dict]) -> list[dict]:
    recommendations_by_text: dict[str, dict] = {}
    mapping = {
        "repeated_title_pattern": "Differentiate titles so each video clearly reflects its unique angle or subject.",
        "repeated_title_prefix": "Vary opening title phrasing when videos cover distinct topics rather than using one rigid template.",
        "sensational_title_formatting": "Tone down excessive ALL-CAPS or punctuation bursts and verify titles accurately match the video content.",
        "title_transcript_mismatch": "Review flagged title/transcript pairs to ensure titles accurately describe the spoken content.",
        "boilerplate_description": "Add video-specific summaries and context above any reusable channel links or boilerplate.",
        "excessive_hashtags": "Reduce hashtags to 15 or fewer relevant tags per video to align with YouTube's hashtag spam guidance.",
        "description_keyword_stuffing": "Replace comma- or pipe-separated keyword blocks with natural, readable video descriptions.",
        "high_external_link_density": "Trim unnecessary external links and keep only relevant, trustworthy destinations.",
        "excessive_tags": "Focus video tags on a concise set of accurate terms that directly describe the video.",
        "repeated_tag_lists": "Tailor tags per video instead of reusing nearly identical tag lists across uploads.",
        "high_upload_cadence": "Review rapid upload bursts to confirm each video has distinct original value and quality.",
    }
    for item in evidence:
        text = mapping.get(item["type"])
        if not text:
            continue
        entry = recommendations_by_text.setdefault(
            text, {"text": text, "evidence_ids": [], "video_ids": []}
        )
        entry["evidence_ids"].append(item["evidence_id"])
        entry["video_ids"] = sorted(set(entry["video_ids"]) | set(item["video_ids"]))
    return list(recommendations_by_text.values())

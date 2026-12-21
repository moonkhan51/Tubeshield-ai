"""Semantic similarity, paraphrased-template detection, and script uniformity cues."""

from hashlib import sha256
import math
import os
import re
from typing import Any

import numpy as np
import requests
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_LISTICLE_PATTERN = re.compile(
    r"\b(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|fourth|fifth|number one|number two|"
    r"number three|step one|step two|step three|next up|next|finally|lastly|"
    r"in conclusion|to summarize|to wrap up)\b",
    re.IGNORECASE,
)

_TRANSITION_PATTERN = re.compile(
    r"\b(?:however|moreover|furthermore|therefore|additionally|meanwhile|consequently|"
    r"for example|for instance|on the other hand|in fact|as a result)\b",
    re.IGNORECASE,
)

_AI_CLICHES = (
    "in today's fast-paced world",
    "let's dive right in",
    "delve into",
    "without further ado",
    "in this video we will explore",
    "make sure to stay until the end",
    "buckle up",
    "game changer",
    "it's important to note",
)


def _evidence_id(kind: str, identity: tuple[str, ...]) -> str:
    value = "|".join(("semantic", kind, *identity))
    digest = sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"semantic-{digest}"


def _segments_to_full_text(segments: list[Any]) -> str:
    parts = []
    for seg in segments:
        if isinstance(seg, dict):
            parts.append(str(seg.get("text", "")))
        else:
            parts.append(str(getattr(seg, "text", "")))
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", (text or "").lower())


def _structural_features(text: str) -> tuple[np.ndarray, int]:
    """Compute a normalized rhetorical/structural vector and template-marker count."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    sentences = [s.strip() for s in re.split(r"[.!?]+", cleaned) if s.strip()]
    sent_lengths = [len(_words(s)) for s in sentences] or [0]
    word_list = _words(cleaned)
    word_count = max(len(word_list), 1)
    sent_count = max(len(sentences), 1)

    mean_len = float(np.mean(sent_lengths))
    std_len = float(np.std(sent_lengths))
    question_ratio = cleaned.count("?") / sent_count
    listicle_hits = len(_LISTICLE_PATTERN.findall(cleaned))
    listicle_density = listicle_hits / sent_count
    transition_hits = len(_TRANSITION_PATTERN.findall(cleaned))
    transition_density = transition_hits / word_count
    lexical_diversity = len(set(word_list)) / word_count

    vector = np.array(
        [
            min(len(sentences) / 20.0, 2.0),
            min(mean_len / 20.0, 2.0),
            min(std_len / 10.0, 2.0),
            min(question_ratio * 2.0, 2.0),
            min(listicle_density * 3.0, 3.0),
            min(transition_density * 20.0, 2.0),
            lexical_diversity * 2.0,
        ],
        dtype=float,
    )
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector, listicle_hits + transition_hits


def _exact_word_jaccard(text_a: str, text_b: str) -> float:
    set_a = set(_words(text_a))
    set_b = set(_words(text_b))
    union = set_a | set_b
    if not union:
        return 0.0
    return round(len(set_a & set_b) / len(union), 4)


def _local_lsa_similarity_matrix(texts: list[str]) -> np.ndarray:
    n_docs = len(texts)
    if n_docs < 2:
        return np.ones((n_docs, n_docs), dtype=float)

    try:
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=3000,
            lowercase=True,
        )
        word_vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=3000,
            lowercase=True,
        )
        char_mat = char_vec.fit_transform(texts)
        word_mat = word_vec.fit_transform(texts)
        combined = hstack([char_mat, word_mat]).tocsr()

        n_features = combined.shape[1]
        if n_docs >= 3 and n_features >= 3:
            n_components = min(32, n_docs - 1, n_features - 1)
            if n_components >= 1:
                svd = TruncatedSVD(n_components=n_components, random_state=42)
                reduced = svd.fit_transform(combined)
                sim = cosine_similarity(reduced)
                return np.clip(sim, 0.0, 1.0)
        sim = cosine_similarity(combined)
        return np.clip(sim, 0.0, 1.0)
    except ValueError:
        return np.zeros((n_docs, n_docs), dtype=float)


def _gemini_embedding_similarity_matrix(
    texts: list[str],
    api_key: str,
) -> np.ndarray | None:
    if not api_key or len(texts) < 2:
        return None
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "text-embedding-004:batchEmbedContents"
    )
    requests_payload = [
        {
            "model": "models/text-embedding-004",
            "content": {"parts": [{"text": t[:4000]}]},
        }
        for t in texts
    ]
    try:
        response = requests.post(
            url,
            params={"key": api_key},
            json={"requests": requests_payload},
            timeout=25,
        )
        response.raise_for_status()
        data = response.json()
        embeddings = [item["values"] for item in data.get("embeddings", [])]
        if len(embeddings) != len(texts):
            return None
        matrix = np.array(embeddings, dtype=float)
        return np.clip(cosine_similarity(matrix), 0.0, 1.0)
    except Exception:
        return None


def _speaking_rate_cv(segments: list[Any]) -> float | None:
    rates = []
    for seg in segments:
        if isinstance(seg, dict):
            duration = float(seg.get("duration", 0) or 0)
            text = str(seg.get("text", ""))
        else:
            duration = float(getattr(seg, "duration", 0) or 0)
            text = str(getattr(seg, "text", ""))
        if duration <= 0.2:
            continue
        w_count = len(_words(text))
        if w_count > 0:
            rates.append(w_count / duration)
    if len(rates) < 6:
        return None
    mean_rate = float(np.mean(rates))
    if mean_rate <= 0:
        return None
    return round(float(np.std(rates) / mean_rate), 4)


def analyze_semantic_similarity(
    transcript_videos: list[dict],
    api_key: str | None = None,
) -> dict:
    """Detect paraphrased/templated scripts and AI/TTS-like uniformity cues."""
    usable = []
    for idx, video in enumerate(transcript_videos or []):
        segments = video.get("segments") or []
        if not segments:
            continue
        text = _segments_to_full_text(segments)
        if not text:
            continue
        usable.append(
            {
                "video_id": str(video.get("video_id") or f"video-{idx}"),
                "title": str(video.get("title") or video.get("video_id") or f"Video {idx + 1}"),
                "text": text,
                "segments": segments,
                "words": _words(text),
            }
        )

    if len(usable) < 2:
        return {
            "videos_analyzed": len(usable),
            "status": "NOT ASSESSED",
            "level": "NOT ASSESSED",
            "embedding_method": "unavailable",
            "pairwise": [],
            "uniformity_cues": {
                "uniform_speaking_cadence_videos": [],
                "ai_cliche_hits": [],
                "avg_lexical_diversity": None,
                "low_lexical_diversity": False,
            },
            "evidence": [],
            "recommendations": [],
            "caution": (
                "Semantic and pacing indicators are heuristic review cues only. "
                "Raw audio waveforms and video frames are NOT ASSESSED; these signals "
                "do not prove AI script generation or TTS narration."
            ),
        }

    texts = [item["text"] for item in usable]
    resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
    sim_matrix = _gemini_embedding_similarity_matrix(texts, resolved_key) if resolved_key else None
    if sim_matrix is not None:
        embedding_method = "gemini_embeddings"
    else:
        sim_matrix = _local_lsa_similarity_matrix(texts)
        embedding_method = "local_lsa_and_structural"

    struct_vectors = []
    template_marker_counts = []
    for item in usable:
        vec, marker_count = _structural_features(item["text"])
        struct_vectors.append(vec)
        template_marker_counts.append(marker_count)

    pairwise = []
    evidence = []
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            a = usable[i]
            b = usable[j]
            semantic_sim = round(float(sim_matrix[i, j]), 4)
            if not math.isfinite(semantic_sim):
                semantic_sim = 0.0
            structural_sim = round(
                float(np.clip(np.dot(struct_vectors[i], struct_vectors[j]), 0.0, 1.0)),
                4,
            )
            exact_word_sim = _exact_word_jaccard(a["text"], b["text"])
            shared_template_markers = (
                template_marker_counts[i] >= 2 and template_marker_counts[j] >= 2
            )
            is_paraphrased_template = bool(
                structural_sim >= 0.85
                and (
                    semantic_sim >= 0.55
                    or (exact_word_sim < 0.40 and shared_template_markers)
                )
            )
            pair_record = {
                "video_a_id": a["video_id"],
                "video_b_id": b["video_id"],
                "video_a": a["title"],
                "video_b": b["title"],
                "semantic_similarity": semantic_sim,
                "structural_similarity": structural_sim,
                "exact_word_similarity": exact_word_sim,
                "shared_template_markers": shared_template_markers,
                "paraphrased_template_cue": is_paraphrased_template,
            }
            pairwise.append(pair_record)

            if is_paraphrased_template:
                ids = sorted({a["video_id"], b["video_id"]})
                titles = sorted({a["title"], b["title"]})
                evidence.append(
                    {
                        "evidence_id": _evidence_id("paraphrased-template", tuple(ids)),
                        "category": "semantic",
                        "type": "paraphrased_or_templated_structure",
                        "video_ids": ids,
                        "video_titles": titles,
                        "excerpts": [
                            {"video_id": a["video_id"], "video_title": a["title"], "section": "transcript_start", "text": a["text"][:220]},
                            {"video_id": b["video_id"], "video_title": b["title"], "section": "transcript_start", "text": b["text"][:220]},
                        ],
                        "similarity_metrics": {
                            "semantic_similarity": semantic_sim,
                            "structural_similarity": structural_sim,
                            "exact_word_similarity": exact_word_sim,
                        },
                        "confidence": "Moderate" if semantic_sim >= 0.65 else "Low",
                        "why_it_matters": (
                            "These scripts share a closely matching rhetorical structure "
                            "even with different wording — a common pattern in reworded or "
                            "templated faceless scripts. Review whether the underlying substance differs."
                        ),
                    }
                )

    # Speaking-rate uniformity cues
    uniform_cadence_videos = []
    for item in usable:
        cv = _speaking_rate_cv(item["segments"])
        if cv is not None and cv < 0.18:
            uniform_cadence_videos.append(
                {
                    "video_id": item["video_id"],
                    "title": item["title"],
                    "speaking_rate_cv": cv,
                }
            )
    if len(uniform_cadence_videos) >= 2:
        ids = sorted({v["video_id"] for v in uniform_cadence_videos})
        titles = sorted({v["title"] for v in uniform_cadence_videos})
        evidence.append(
            {
                "evidence_id": _evidence_id("uniform-cadence", tuple(ids)),
                "category": "semantic",
                "type": "uniform_speaking_cadence",
                "video_ids": ids,
                "video_titles": titles,
                "excerpts": [
                    {
                        "section": "cadence",
                        "text": f"{len(uniform_cadence_videos)} videos show unusually uniform words-per-second pacing (CV < 0.18).",
                    }
                ],
                "similarity_metrics": {
                    "avg_speaking_rate_cv": round(
                        float(np.mean([v["speaking_rate_cv"] for v in uniform_cadence_videos])),
                        4,
                    )
                },
                "confidence": "Low",
                "why_it_matters": (
                    "Very even speaking speed across segments can be a cue for TTS "
                    "narration or tight teleprompter reading. Raw audio is NOT ASSESSED."
                ),
            }
        )

    # AI / template cliché density
    cliche_hits = []
    for item in usable:
        lower = item["text"].lower()
        found = [phrase for phrase in _AI_CLICHES if phrase in lower]
        if found:
            cliche_hits.append(
                {
                    "video_id": item["video_id"],
                    "title": item["title"],
                    "phrases": found,
                }
            )
    total_cliche_phrases = sum(len(h["phrases"]) for h in cliche_hits)
    if total_cliche_phrases >= 2:
        ids = sorted({h["video_id"] for h in cliche_hits})
        titles = sorted({h["title"] for h in cliche_hits})
        all_phrases = sorted({p for h in cliche_hits for p in h["phrases"]})
        evidence.append(
            {
                "evidence_id": _evidence_id("ai-cliches", tuple(ids)),
                "category": "semantic",
                "type": "generic_script_cliches",
                "video_ids": ids,
                "video_titles": titles,
                "excerpts": [{"section": "cliches", "text": ", ".join(all_phrases)}],
                "similarity_metrics": {"cliche_hit_count": total_cliche_phrases},
                "confidence": "Low",
                "why_it_matters": (
                    "Recurring generic filler phrases often appear in mass-produced or "
                    "AI-drafted scripts. They do not prove AI authorship on their own."
                ),
            }
        )

    # Lexical diversity across transcripts >= 100 words
    long_diversities = [
        len(set(item["words"])) / len(item["words"])
        for item in usable
        if len(item["words"]) >= 100
    ]
    avg_lex_div = round(float(np.mean(long_diversities)), 4) if long_diversities else None
    low_lex_div = bool(avg_lex_div is not None and avg_lex_div < 0.35)
    if low_lex_div:
        ids = sorted({item["video_id"] for item in usable if len(item["words"]) >= 100})
        titles = sorted({item["title"] for item in usable if len(item["words"]) >= 100})
        evidence.append(
            {
                "evidence_id": _evidence_id("low-lexical-diversity", tuple(ids)),
                "category": "semantic",
                "type": "low_lexical_diversity",
                "video_ids": ids,
                "video_titles": titles,
                "excerpts": [
                    {
                        "section": "lexical_diversity",
                        "text": f"Average type-token ratio is {avg_lex_div:.2f} (< 0.35) across transcripts >= 100 words.",
                    }
                ],
                "similarity_metrics": {"avg_lexical_diversity": avg_lex_div},
                "confidence": "Low",
                "why_it_matters": (
                    "Low vocabulary variety can indicate repetitive phrasing or "
                    "formulaic scripts; review whether explanations feel recycled."
                ),
            }
        )

    template_pair_count = sum(
        1 for item in evidence if item["type"] == "paraphrased_or_templated_structure"
    )
    if template_pair_count >= 2 or (template_pair_count >= 1 and len(evidence) >= 3):
        level = "Elevated"
    elif template_pair_count >= 1 or len(evidence) >= 2:
        level = "Moderate"
    else:
        level = "Low"

    status = (
        "SEMANTIC OR TEMPLATE PATTERNS OBSERVED"
        if evidence
        else "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
    )

    recommendations = _build_recommendations(evidence)

    return {
        "videos_analyzed": len(usable),
        "status": status,
        "level": level,
        "embedding_method": embedding_method,
        "pairwise": pairwise,
        "uniformity_cues": {
            "uniform_speaking_cadence_videos": uniform_cadence_videos,
            "ai_cliche_hits": cliche_hits,
            "avg_lexical_diversity": avg_lex_div,
            "low_lexical_diversity": low_lex_div,
        },
        "evidence": evidence,
        "recommendations": recommendations,
        "caution": (
            "Semantic and pacing indicators are heuristic review cues only. "
            "Raw audio waveforms and video frames are NOT ASSESSED; these signals "
            "do not prove AI script generation or TTS narration."
        ),
    }


def _build_recommendations(evidence: list[dict]) -> list[dict]:
    grouped: dict[str, dict] = {}
    guidance = {
        "paraphrased_or_templated_structure": (
            "Vary the narrative structure and sequence of points across videos so "
            "scripts do not read like reworded versions of the same template."
        ),
        "uniform_speaking_cadence": (
            "Add natural pacing variation, emphasis, and personal commentary to avoid "
            "monotone delivery cues."
        ),
        "generic_script_cliches": (
            "Replace generic filler transitions with concrete, topic-specific openings "
            "and explanations."
        ),
        "low_lexical_diversity": (
            "Expand examples, terminology, and concrete details so scripts offer richer "
            "and less repetitive substance."
        ),
    }
    for item in evidence:
        text = guidance.get(item["type"])
        if not text:
            continue
        entry = grouped.setdefault(
            text, {"text": text, "evidence_ids": [], "video_ids": []}
        )
        entry["evidence_ids"].append(item["evidence_id"])
        entry["video_ids"] = sorted(set(entry["video_ids"]) | set(item["video_ids"]))
    return list(grouped.values())

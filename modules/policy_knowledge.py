"""YouTube policy knowledge catalog, deterministic signal scanner, and optional AI review."""

from hashlib import sha256
import json
import os
import re
from typing import Any

import requests

REVIEWED_ON = "2026-12-21"

POLICY_CATALOG: dict[str, dict[str, str]] = {
    "inauthentic_content": {
        "title": "YouTube Channel Monetization Policies — Inauthentic Content",
        "url": "https://support.google.com/youtube/answer/1311392?hl=en",
        "reviewed_on": REVIEWED_ON,
        "official_summary": (
            "Content must be original and authentic. Mass-produced, generic, or "
            "highly templated content that offers little unique value across videos "
            "may be ineligible for monetization."
        ),
        "application_note": (
            "TubeShield AI surfaces transcript, semantic/template, metadata, and "
            "thumbnail repetition cues for human review. It cannot decide monetization eligibility."
        ),
    },
    "reused_content": {
        "title": "YouTube Channel Monetization Policies — Reused Content",
        "url": "https://support.google.com/youtube/answer/1311392?hl=en",
        "reviewed_on": REVIEWED_ON,
        "official_summary": (
            "Repurposing someone else's content without adding significant original "
            "commentary, educational value, or transformation may violate reused-content guidelines."
        ),
        "application_note": (
            "External source provenance and transformation cannot be established from "
            "within-channel comparisons alone. Reused content remains NOT ASSESSED."
        ),
    },
    "spam_deceptive_practices": {
        "title": "Spam, Deceptive Practices & Scams Policies",
        "url": "https://support.google.com/youtube/answer/2801973?hl=en",
        "reviewed_on": REVIEWED_ON,
        "official_summary": (
            "Prohibits misleading metadata, keyword/hashtag stuffing, scams, "
            "deceptive promises, and artificial engagement manipulation."
        ),
        "application_note": (
            "Checks titles, descriptions, hashtags, and scam/engagement-bait phrasing "
            "as advisory review cues only."
        ),
    },
    "advertiser_friendly": {
        "title": "Advertiser-Friendly Content Guidelines",
        "url": "https://support.google.com/youtube/answer/6162278?hl=en",
        "reviewed_on": REVIEWED_ON,
        "official_summary": (
            "Videos containing strong profanity (especially in titles, thumbnails, or "
            "the opening seconds), graphic violence, drugs, or sensitive shocking events "
            "may receive limited or no ads."
        ),
        "application_note": (
            "Keyword matches cannot assess comedic, educational, news, or documentary "
            "context. Always review flagged passages manually."
        ),
    },
    "community_guidelines": {
        "title": "YouTube Community Guidelines",
        "url": "https://support.google.com/youtube/answer/9288567?hl=en",
        "reviewed_on": REVIEWED_ON,
        "official_summary": (
            "Sets baseline safety rules covering harmful or dangerous acts, hate speech, "
            "harassment, violent/graphic content, misinformation, and child safety."
        ),
        "application_note": (
            "Automated regex cues highlight language worth reviewing for safety context; "
            "they are never a violation verdict."
        ),
    },
    "copyright_and_ai_disclosure": {
        "title": "Altered or Synthetic Content Disclosure & Copyright Basics",
        "url": "https://support.google.com/youtube/answer/14328491?hl=en",
        "reviewed_on": REVIEWED_ON,
        "official_summary": (
            "Creators must disclose realistic altered or synthetic media in YouTube Studio, "
            "and must hold rights or valid permission/fair-use basis for third-party material."
        ),
        "application_note": (
            "Flags explicit reupload/disclaimer phrases and synthetic-media references "
            "in text metadata. Audio/video tracks are not inspected."
        ),
    },
}

_STRONG_PROFANITY = re.compile(
    r"\b(?:fuck(?:ing|ed|er|ers|s)?|shit(?:ty|ting|s)?|motherfuck(?:er|ing|ers)?|"
    r"bitch(?:es|ing)?|asshole(?:s)?|bastard(?:s)?|cunt(?:s)?)\b",
    re.IGNORECASE,
)

_SENSITIVE_AD_KEYWORDS = re.compile(
    r"\b(?:bloodbath|decapitat(?:e|ed|ion)|graphic violence|hard drugs|cocaine|heroin|"
    r"methamphetamine|mass shooting|gore|brutal murder|suicide bombing)\b",
    re.IGNORECASE,
)

_SCAM_PHRASES = re.compile(
    r"\b(?:guaranteed profit(?:s)?|guaranteed return(?:s)?|double your crypto|"
    r"double your bitcoin|double your money|risk[- ]free investment|get rich quick|"
    r"instant millionaire|send me (?:crypto|bitcoin|eth)|100% guaranteed income|"
    r"secret money loophole)\b",
    re.IGNORECASE,
)

_ENGAGEMENT_BAIT = re.compile(
    r"\b(?:sub\s*4\s*sub|sub4sub|subscribe for subscribe|like and subscribe to win|"
    r"fake giveaway|free robux|free vbucks|free iphone giveaway|comment your password)\b",
    re.IGNORECASE,
)

_DANGEROUS_HARM_CUES = re.compile(
    r"\b(?:dangerous challenge|blackout challenge|choking challenge|how to hurt yourself|"
    r"how to commit suicide|self[- ]harm tutorial|drink bleach|eat tide pod(?:s)?|"
    r"how to make a bomb|make explosives at home)\b",
    re.IGNORECASE,
)

_MEDICAL_MISINFO_CUES = re.compile(
    r"\b(?:cures? cancer overnight|doctors don't want you to know this cure|"
    r"miracle cure|100% cure for (?:cancer|diabetes|aids|hiv)|"
    r"big pharma hides this cure|replace your chemo(?:therapy)?)\b",
    re.IGNORECASE,
)

_HATE_DEHUMANIZING_CUES = re.compile(
    r"\b(?:subhuman scum|go back to where you came from|should all be eliminated|"
    r"inferior race|genocide is good)\b",
    re.IGNORECASE,
)

_COPYRIGHT_AI_CUES = re.compile(
    r"\b(?:no copyright infringement intended|all rights belong to (?:their|the) respective|"
    r"i do not own (?:the )?(?:music|audio|video|clips)|reupload(?:ed)? from|"
    r"credit to the original owner|ai[- ]generated deepfake|voice clone of)\b",
    re.IGNORECASE,
)

_SEVERITY_RANK = {"Low": 0, "Moderate": 1, "Elevated": 2}


def _evidence_id(kind: str, identity: tuple[str, ...]) -> str:
    value = "|".join(("policy", kind, *identity))
    digest = sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"policy-{digest}"


def _excerpt_around(text: str, start: int, end: int) -> str:
    cleaned = re.sub(r"\s+", " ", text or "")
    left = max(0, start - 60)
    right = min(len(cleaned), end + 80)
    snippet = cleaned[left:right].strip()
    if left > 0:
        snippet = "..." + snippet
    if right < len(cleaned):
        snippet = snippet + "..."
    return snippet


def _video_transcript_parts(transcript_videos: list[dict] | None) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    if not transcript_videos:
        return result
    for item in transcript_videos:
        vid = str(item.get("video_id") or "")
        if not vid:
            continue
        segments = item.get("segments") or []
        full_parts = []
        opening_parts = []
        for seg in segments:
            if isinstance(seg, dict):
                start = float(seg.get("start", 0) or 0)
                text = str(seg.get("text", ""))
            else:
                start = float(getattr(seg, "start", 0) or 0)
                text = str(getattr(seg, "text", ""))
            if text.strip():
                full_parts.append(text.strip())
                if start <= 30.0:
                    opening_parts.append(text.strip())
        result[vid] = {
            "full": " ".join(full_parts),
            "opening": " ".join(opening_parts),
        }
    return result


def _make_finding(
    kind: str,
    policy_key: str,
    video_ids: list[str],
    video_titles: list[str],
    matched_signals: list[str],
    excerpts: list[dict[str, str]],
    severity_cue: str,
    confidence: str,
    why_it_matters: str,
    context_caveat: str,
) -> dict[str, Any]:
    policy = POLICY_CATALOG[policy_key]
    ids = sorted({v for v in video_ids if v})
    titles = sorted({t for t in video_titles if t})
    return {
        "evidence_id": _evidence_id(kind, (*ids, policy_key)),
        "category": "policy",
        "type": kind,
        "policy_key": policy_key,
        "policy_title": policy["title"],
        "policy_url": policy["url"],
        "policy_reviewed_on": policy["reviewed_on"],
        "video_ids": ids,
        "video_titles": titles,
        "matched_signals": sorted(set(matched_signals)),
        "excerpts": excerpts[:6],
        "severity_cue": severity_cue,
        "confidence": confidence,
        "why_it_matters": why_it_matters,
        "context_caveat": context_caveat,
    }


def analyze_policy_signals(
    videos: list[dict],
    transcript_videos: list[dict] | None = None,
    metadata_report: dict | None = None,
) -> dict:
    """Scan metadata and transcripts for advisory YouTube policy signals."""
    if not videos:
        return {
            "videos_analyzed": 0,
            "status": "NOT ASSESSED",
            "level": "NOT ASSESSED",
            "categories_summary": [
                {
                    "policy_key": key,
                    "title": meta["title"],
                    "url": meta["url"],
                    "reviewed_on": meta["reviewed_on"],
                    "status": "NOT ASSESSED",
                    "finding_count": 0,
                }
                for key, meta in POLICY_CATALOG.items()
            ],
            "evidence": [],
            "recommendations": [],
            "policy_catalog_reviewed_on": REVIEWED_ON,
            "caution": (
                "Policy signal scanning is advisory only. It cannot predict YouTube "
                "strikes, age restrictions, demonetization, or enforcement decisions."
            ),
        }

    transcripts_by_id = _video_transcript_parts(transcript_videos)
    evidence: list[dict] = []

    profanity_video_ids: list[str] = []
    profanity_video_titles: list[str] = []
    profanity_excerpts: list[dict[str, str]] = []
    profanity_total_hits = 0
    profanity_opening_hits = 0

    sensitive_video_ids: list[str] = []
    sensitive_video_titles: list[str] = []
    sensitive_terms: list[str] = []
    sensitive_excerpts: list[dict[str, str]] = []

    scam_video_ids: list[str] = []
    scam_video_titles: list[str] = []
    scam_terms: list[str] = []
    scam_excerpts: list[dict[str, str]] = []

    bait_video_ids: list[str] = []
    bait_video_titles: list[str] = []
    bait_terms: list[str] = []
    bait_excerpts: list[dict[str, str]] = []

    harm_video_ids: list[str] = []
    harm_video_titles: list[str] = []
    harm_terms: list[str] = []
    harm_excerpts: list[dict[str, str]] = []

    misinfo_video_ids: list[str] = []
    misinfo_video_titles: list[str] = []
    misinfo_terms: list[str] = []
    misinfo_excerpts: list[dict[str, str]] = []

    hate_video_ids: list[str] = []
    hate_video_titles: list[str] = []
    hate_terms: list[str] = []
    hate_excerpts: list[dict[str, str]] = []

    copyright_video_ids: list[str] = []
    copyright_video_titles: list[str] = []
    copyright_terms: list[str] = []
    copyright_excerpts: list[dict[str, str]] = []

    for idx, video in enumerate(videos):
        vid = str(video.get("video_id") or f"video-{idx}")
        title = str(video.get("title") or "")
        desc = str(video.get("description") or "")
        tags_text = " ".join(str(t) for t in (video.get("tags") or []) if isinstance(t, str))
        t_parts = transcripts_by_id.get(vid, {"full": "", "opening": ""})
        combined = "\n".join(filter(None, [title, desc, tags_text, t_parts["full"]]))

        # Profanity
        prof_matches = list(_STRONG_PROFANITY.finditer(combined))
        opening_prof = list(_STRONG_PROFANITY.finditer(title + " " + t_parts["opening"]))
        if prof_matches:
            profanity_video_ids.append(vid)
            profanity_video_titles.append(title)
            profanity_total_hits += len(prof_matches)
            profanity_opening_hits += len(opening_prof)
            first = prof_matches[0]
            profanity_excerpts.append(
                {
                    "video_id": vid,
                    "video_title": title,
                    "section": "opening_or_title" if opening_prof else "transcript_or_metadata",
                    "text": _excerpt_around(combined, first.start(), first.end()),
                }
            )

        # Sensitive ad keywords
        sens_matches = list(_SENSITIVE_AD_KEYWORDS.finditer(combined))
        if sens_matches:
            sensitive_video_ids.append(vid)
            sensitive_video_titles.append(title)
            sensitive_terms.extend(m.group(0).lower() for m in sens_matches)
            first = sens_matches[0]
            sensitive_excerpts.append(
                {
                    "video_id": vid,
                    "video_title": title,
                    "section": "transcript_or_metadata",
                    "text": _excerpt_around(combined, first.start(), first.end()),
                }
            )

        # Scam / deceptive income
        scam_matches = list(_SCAM_PHRASES.finditer(combined))
        if scam_matches:
            scam_video_ids.append(vid)
            scam_video_titles.append(title)
            scam_terms.extend(m.group(0).lower() for m in scam_matches)
            first = scam_matches[0]
            scam_excerpts.append(
                {
                    "video_id": vid,
                    "video_title": title,
                    "section": "transcript_or_metadata",
                    "text": _excerpt_around(combined, first.start(), first.end()),
                }
            )

        # Engagement bait
        bait_matches = list(_ENGAGEMENT_BAIT.finditer(combined))
        if bait_matches:
            bait_video_ids.append(vid)
            bait_video_titles.append(title)
            bait_terms.extend(m.group(0).lower() for m in bait_matches)
            first = bait_matches[0]
            bait_excerpts.append(
                {
                    "video_id": vid,
                    "video_title": title,
                    "section": "transcript_or_metadata",
                    "text": _excerpt_around(combined, first.start(), first.end()),
                }
            )

        # Dangerous acts / self-harm
        harm_matches = list(_DANGEROUS_HARM_CUES.finditer(combined))
        if harm_matches:
            harm_video_ids.append(vid)
            harm_video_titles.append(title)
            harm_terms.extend(m.group(0).lower() for m in harm_matches)
            first = harm_matches[0]
            harm_excerpts.append(
                {
                    "video_id": vid,
                    "video_title": title,
                    "section": "transcript_or_metadata",
                    "text": _excerpt_around(combined, first.start(), first.end()),
                }
            )

        # Medical misinformation
        misinfo_matches = list(_MEDICAL_MISINFO_CUES.finditer(combined))
        if misinfo_matches:
            misinfo_video_ids.append(vid)
            misinfo_video_titles.append(title)
            misinfo_terms.extend(m.group(0).lower() for m in misinfo_matches)
            first = misinfo_matches[0]
            misinfo_excerpts.append(
                {
                    "video_id": vid,
                    "video_title": title,
                    "section": "transcript_or_metadata",
                    "text": _excerpt_around(combined, first.start(), first.end()),
                }
            )

        # Hate / dehumanizing cues
        hate_matches = list(_HATE_DEHUMANIZING_CUES.finditer(combined))
        if hate_matches:
            hate_video_ids.append(vid)
            hate_video_titles.append(title)
            hate_terms.extend(m.group(0).lower() for m in hate_matches)
            first = hate_matches[0]
            hate_excerpts.append(
                {
                    "video_id": vid,
                    "video_title": title,
                    "section": "transcript_or_metadata",
                    "text": _excerpt_around(combined, first.start(), first.end()),
                }
            )

        # Copyright / reupload / AI disclosure cues
        copy_matches = list(_COPYRIGHT_AI_CUES.finditer(combined))
        if copy_matches:
            copyright_video_ids.append(vid)
            copyright_video_titles.append(title)
            copyright_terms.extend(m.group(0).lower() for m in copy_matches)
            first = copy_matches[0]
            copyright_excerpts.append(
                {
                    "video_id": vid,
                    "video_title": title,
                    "section": "transcript_or_metadata",
                    "text": _excerpt_around(combined, first.start(), first.end()),
                }
            )

    if profanity_video_ids:
        if len(set(profanity_video_ids)) >= 2 or profanity_total_hits >= 5:
            severity = "Elevated"
        elif profanity_opening_hits >= 1 or profanity_total_hits >= 2:
            severity = "Moderate"
        else:
            severity = "Low"
        evidence.append(
            _make_finding(
                kind="strong_profanity_signal",
                policy_key="advertiser_friendly",
                video_ids=profanity_video_ids,
                video_titles=profanity_video_titles,
                matched_signals=[
                    "opening_or_title_profanity" if profanity_opening_hits else "profanity_detected",
                    f"occurrences:{profanity_total_hits}",
                ],
                excerpts=profanity_excerpts,
                severity_cue=severity,
                confidence="Moderate",
                why_it_matters=(
                    "Strong profanity — especially in titles, thumbnails, or the opening "
                    "seconds — can lead to limited or no ads under YouTube's advertiser-friendly guidelines."
                ),
                context_caveat=(
                    "Educational, dramatic, or comedic context can affect ad suitability; "
                    "review the flagged clips manually."
                ),
            )
        )

    if sensitive_video_ids:
        evidence.append(
            _make_finding(
                kind="sensitive_topic_signal",
                policy_key="advertiser_friendly",
                video_ids=sensitive_video_ids,
                video_titles=sensitive_video_titles,
                matched_signals=sensitive_terms,
                excerpts=sensitive_excerpts,
                severity_cue="Moderate" if len(set(sensitive_video_ids)) >= 2 else "Low",
                confidence="Low",
                why_it_matters=(
                    "Graphic violence, hard drugs, or shocking event phrasing can reduce "
                    "ad suitability under YouTube's advertiser-friendly guidelines."
                ),
                context_caveat=(
                    "News reporting, historical commentary, and educational discussions "
                    "frequently mention sensitive terms legitimately."
                ),
            )
        )

    if scam_video_ids:
        evidence.append(
            _make_finding(
                kind="scam_or_deceptive_income_signal",
                policy_key="spam_deceptive_practices",
                video_ids=scam_video_ids,
                video_titles=scam_video_titles,
                matched_signals=scam_terms,
                excerpts=scam_excerpts,
                severity_cue="Elevated",
                confidence="Moderate",
                why_it_matters=(
                    "Phrases promising guaranteed returns, risk-free profits, or doubled "
                    "crypto closely match patterns targeted by YouTube's spam and scams policy."
                ),
                context_caveat=(
                    "If the video is debunking or warning viewers about scams, confirm "
                    "that framing is clear in the title and opening."
                ),
            )
        )

    if bait_video_ids:
        evidence.append(
            _make_finding(
                kind="engagement_bait_signal",
                policy_key="spam_deceptive_practices",
                video_ids=bait_video_ids,
                video_titles=bait_video_titles,
                matched_signals=bait_terms,
                excerpts=bait_excerpts,
                severity_cue="Moderate",
                confidence="Moderate",
                why_it_matters=(
                    "Sub4sub or deceptive giveaway prompts can trigger spam or incentive "
                    "manipulation review."
                ),
                context_caveat="Review whether the phrasing is literal or sarcastic/critical.",
            )
        )

    if harm_video_ids:
        evidence.append(
            _make_finding(
                kind="harmful_or_dangerous_act_signal",
                policy_key="community_guidelines",
                video_ids=harm_video_ids,
                video_titles=harm_video_titles,
                matched_signals=harm_terms,
                excerpts=harm_excerpts,
                severity_cue="Elevated",
                confidence="Moderate",
                why_it_matters=(
                    "References to dangerous challenges, self-harm, or explosive creation "
                    "warrant careful review against YouTube's harmful/dangerous content rules."
                ),
                context_caveat=(
                    "Educational, safety, or news framing may apply; automated keyword "
                    "matching cannot determine intent."
                ),
            )
        )

    if misinfo_video_ids:
        evidence.append(
            _make_finding(
                kind="medical_misinformation_signal",
                policy_key="community_guidelines",
                video_ids=misinfo_video_ids,
                video_titles=misinfo_video_titles,
                matched_signals=misinfo_terms,
                excerpts=misinfo_excerpts,
                severity_cue="Elevated",
                confidence="Moderate",
                why_it_matters=(
                    "Miracle-cure claims contradicting established medical guidance are "
                    "heavily scrutinized under YouTube's Community Guidelines."
                ),
                context_caveat=(
                    "Confirm whether the video promotes or debunks the quoted claim."
                ),
            )
        )

    if hate_video_ids:
        evidence.append(
            _make_finding(
                kind="hate_or_harassment_signal",
                policy_key="community_guidelines",
                video_ids=hate_video_ids,
                video_titles=hate_video_titles,
                matched_signals=hate_terms,
                excerpts=hate_excerpts,
                severity_cue="Elevated",
                confidence="Low",
                why_it_matters=(
                    "Dehumanizing or hateful phrasing warrants urgent manual review under "
                    "YouTube's hate-speech and harassment policies."
                ),
                context_caveat="Quoted commentary or historical reporting may trigger this cue.",
            )
        )

    if copyright_video_ids:
        evidence.append(
            _make_finding(
                kind="copyright_or_ai_disclosure_signal",
                policy_key="copyright_and_ai_disclosure",
                video_ids=copyright_video_ids,
                video_titles=copyright_video_titles,
                matched_signals=copyright_terms,
                excerpts=copyright_excerpts,
                severity_cue="Moderate",
                confidence="Low",
                why_it_matters=(
                    "Disclaimers like 'no copyright infringement intended' or 'reupload' do "
                    "not grant permission and often appear on unlicensed clips. Synthetic "
                    "voice/deepfake references also warrant checking YouTube's disclosure setting."
                ),
                context_caveat=(
                    "Fair use, licensed assets, and disclosed synthetic media cannot be "
                    "verified from text alone."
                ),
            )
        )

    # Link spam/stuffing metadata findings into spam_deceptive_practices
    if metadata_report:
        for m_item in metadata_report.get("evidence", []) or []:
            if m_item.get("type") in {"excessive_hashtags", "description_keyword_stuffing"}:
                evidence.append(
                    _make_finding(
                        kind=f"metadata_linked_{m_item['type']}",
                        policy_key="spam_deceptive_practices",
                        video_ids=m_item.get("video_ids", []),
                        video_titles=m_item.get("video_titles", []),
                        matched_signals=[m_item["type"]],
                        excerpts=m_item.get("excerpts", []),
                        severity_cue="Moderate",
                        confidence=m_item.get("confidence", "Moderate"),
                        why_it_matters=m_item.get(
                            "why_it_matters",
                            "Misleading or stuffed metadata may draw spam review.",
                        ),
                        context_caveat="Linked from metadata intelligence analysis.",
                    )
                )

    # Category summary
    counts_by_policy: dict[str, int] = {key: 0 for key in POLICY_CATALOG}
    for item in evidence:
        p_key = item["policy_key"]
        counts_by_policy[p_key] = counts_by_policy.get(p_key, 0) + 1

    categories_summary = []
    for key, meta in POLICY_CATALOG.items():
        count = counts_by_policy.get(key, 0)
        if key == "reused_content":
            cat_status = "NOT ASSESSED"
        elif count > 0:
            cat_status = "SIGNALS OBSERVED"
        else:
            cat_status = "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
        categories_summary.append(
            {
                "policy_key": key,
                "title": meta["title"],
                "url": meta["url"],
                "reviewed_on": meta["reviewed_on"],
                "status": cat_status,
                "finding_count": count,
            }
        )

    if evidence:
        level = max(
            (item["severity_cue"] for item in evidence),
            key=_SEVERITY_RANK.__getitem__,
            default="Low",
        )
        status = "POLICY SIGNALS OBSERVED"
    else:
        level = "Low"
        status = "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"

    recommendations = _build_recommendations(evidence)

    return {
        "videos_analyzed": len(videos),
        "status": status,
        "level": level,
        "categories_summary": categories_summary,
        "evidence": evidence,
        "recommendations": recommendations,
        "policy_catalog_reviewed_on": REVIEWED_ON,
        "caution": (
            "Policy signal scanning is advisory only. It cannot predict YouTube "
            "strikes, age restrictions, demonetization, or enforcement decisions."
        ),
    }


def _build_recommendations(evidence: list[dict]) -> list[dict]:
    grouped: dict[str, dict] = {}
    guidance = {
        "advertiser_friendly": (
            "Review flagged profanity or sensitive wording (especially in titles and the "
            "first 30 seconds) against YouTube's advertiser-friendly guidelines."
        ),
        "spam_deceptive_practices": (
            "Remove misleading income promises, engagement bait, or stuffed hashtags/keywords "
            "and clearly frame any scam-debunking commentary."
        ),
        "community_guidelines": (
            "Manually verify flagged safety, medical, or hateful phrasing to ensure clear "
            "educational/documentary context and compliance with Community Guidelines."
        ),
        "copyright_and_ai_disclosure": (
            "Confirm you hold rights/licenses for third-party clips and apply YouTube's "
            "altered/synthetic content disclosure where required."
        ),
    }
    for item in evidence:
        p_key = item["policy_key"]
        text = guidance.get(
            p_key,
            f"Review flagged evidence against {item['policy_title']}.",
        )
        entry = grouped.setdefault(
            text,
            {
                "text": text,
                "policy_url": item["policy_url"],
                "evidence_ids": [],
                "video_ids": [],
            },
        )
        entry["evidence_ids"].append(item["evidence_id"])
        entry["video_ids"] = sorted(set(entry["video_ids"]) | set(item["video_ids"]))
    return list(grouped.values())


def run_optional_llm_policy_review(
    videos: list[dict],
    transcript_videos: list[dict] | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    """Optionally call Gemini REST API for contextual policy review if GEMINI_API_KEY is set."""
    resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
    if not resolved_key:
        return {
            "status": "NOT CONFIGURED",
            "provider": None,
            "findings": [],
            "note": (
                "Set GEMINI_API_KEY in .env to enable optional AI-assisted "
                "contextual policy review."
            ),
        }

    if not videos:
        return {
            "status": "NOT ASSESSED",
            "provider": "gemini",
            "findings": [],
            "note": "No videos available for AI-assisted contextual policy review.",
        }

    chosen_model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    transcripts_by_id = _video_transcript_parts(transcript_videos)

    compact_videos = []
    for video in videos[:10]:
        vid = str(video.get("video_id") or "")
        compact_videos.append(
            {
                "video_id": vid,
                "title": str(video.get("title") or "")[:160],
                "description_excerpt": str(video.get("description") or "")[:300],
                "transcript_excerpt": transcripts_by_id.get(vid, {}).get("full", "")[:500],
            }
        )

    prompt = (
        "You are an advisory YouTube policy reviewer. Never claim a definitive violation "
        "or predict enforcement. Review these video excerpts against these policy_key values: "
        + ", ".join(POLICY_CATALOG.keys())
        + ". Return JSON with a single key 'findings', which is a list of objects each having: "
        "policy_key, video_ids (list of strings), severity_cue ('Low'|'Moderate'|'Elevated'), "
        "rationale (string), and recommendation (string).\n\n"
        + json.dumps(compact_videos, ensure_ascii=False)
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{chosen_model}:generateContent"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }

    try:
        response = requests.post(
            url,
            params={"key": resolved_key},
            json=payload,
            timeout=25,
        )
        response.raise_for_status()
        data = response.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        findings = parsed.get("findings", []) if isinstance(parsed, dict) else []
        if not isinstance(findings, list):
            findings = []
        valid_findings = []
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            p_key = str(finding.get("policy_key") or "")
            if p_key not in POLICY_CATALOG:
                continue
            valid_findings.append(
                {
                    "policy_key": p_key,
                    "policy_url": POLICY_CATALOG[p_key]["url"],
                    "video_ids": [str(v) for v in finding.get("video_ids", []) if v],
                    "severity_cue": str(finding.get("severity_cue") or "Low"),
                    "rationale": str(finding.get("rationale") or ""),
                    "recommendation": str(finding.get("recommendation") or ""),
                }
            )
        return {
            "status": "ASSESSED",
            "provider": "gemini",
            "model": chosen_model,
            "findings": valid_findings,
            "note": "AI-assisted contextual review is advisory only and may make mistakes.",
        }
    except Exception as exc:
        return {
            "status": "UNAVAILABLE",
            "provider": "gemini",
            "model": chosen_model,
            "findings": [],
            "note": f"Optional AI review could not complete ({type(exc).__name__}).",
        }

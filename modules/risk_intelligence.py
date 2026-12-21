"""Evidence-linked, qualitative channel-level repetition intelligence."""

from hashlib import sha256
import math
import re

from modules.policy_knowledge import POLICY_CATALOG, REVIEWED_ON


_REPEATED_SECTIONS = (
    ("opening", "repeated_openings"),
    ("middle", "repeated_middle"),
    ("ending", "repeated_endings"),
)
_SECTION_THRESHOLDS = {
    "hook_similarity": 0.72,
    "middle_similarity": 0.68,
    "ending_similarity": 0.72,
}


def _normalize(value: str) -> str:
    return re.sub(r"\W+", " ", (value or "").lower()).strip()


def _as_strings(values) -> list[str]:
    if not isinstance(values, (list, tuple, set)):
        return []
    return sorted({str(value).strip() for value in values if str(value).strip()})


def _references(video_ids, video_titles) -> tuple[list[str], list[str], tuple[str, ...]]:
    ids = _as_strings(video_ids)
    titles = _as_strings(video_titles)
    identities = tuple(f"id:{video_id}" for video_id in ids)
    if not identities:
        identities = tuple(f"title:{title}" for title in titles)
    return ids, titles, identities


def _pair_key(video_ids, video_titles) -> tuple[str, ...]:
    ids, titles, _ = _references(video_ids, video_titles)
    if len(ids) >= 2:
        return tuple(sorted(ids))
    return tuple(sorted(titles))


def _evidence_id(category: str, kind: str, identity: tuple[str, ...]) -> str:
    value = "|".join((category, kind, *identity))
    digest = sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{category}-{digest}"


def _repeated_phrase_evidence(report: dict) -> list[dict]:
    grouped = {}
    for section, report_key in _REPEATED_SECTIONS:
        for finding in report.get(report_key, []) or []:
            if not isinstance(finding, dict):
                continue
            phrase = str(finding.get("phrase") or "").strip()
            normalized_phrase = _normalize(phrase)
            ids, titles, identities = _references(
                finding.get("video_ids"),
                finding.get("video_titles"),
            )
            if not normalized_phrase or len(identities) < 2:
                continue

            key = (normalized_phrase, identities)
            item = grouped.get(key)
            if item is None:
                item = {
                    "evidence_id": _evidence_id(
                        "transcript",
                        "repeated-phrase",
                        (*identities, normalized_phrase),
                    ),
                    "category": "transcript",
                    "type": "repeated_phrase",
                    "sections": [],
                    "video_ids": ids,
                    "video_titles": titles,
                    "phrase": phrase,
                    "excerpts": [],
                    "similarity_metrics": {},
                    "pairwise_metrics": [],
                    "correlated_signals": ["exact_ngram"],
                    "confidence": "Moderate" if section == "middle" else "Low",
                    "why_it_matters": "",
                    "_identities": identities,
                }
                grouped[key] = item

            section_label = {
                "opening": "opening",
                "middle": "middle",
                "ending": "ending",
            }[section]
            if section_label not in item["sections"]:
                item["sections"].append(section_label)
            excerpt = str(finding.get("evidence_excerpt") or "").strip()
            if excerpt and not any(
                entry["text"] == excerpt and entry["section"] == section_label
                for entry in item["excerpts"]
            ):
                item["excerpts"].append(
                    {"video_titles": titles, "section": section_label, "text": excerpt}
                )
            if section_label == "middle":
                item["confidence"] = "Moderate"

    evidence = list(grouped.values())
    for item in evidence:
        if "middle" in item["sections"]:
            item["why_it_matters"] = (
                "Repeated wording in the body may point to a recycled explanation; "
                "review the surrounding content and video-specific contribution."
            )
        else:
            item["why_it_matters"] = (
                "A repeated opening or sign-off can be legitimate branding. It is "
                "context only unless the substantive video content is also repeated."
            )
    return evidence


def _pairwise_transcript_evidence(report: dict, evidence: list[dict]) -> tuple[list[dict], list[dict]]:
    pair_evidence = []
    topic_context = []
    seen_pairs = set()

    for pair in report.get("pairwise", []) or []:
        if not isinstance(pair, dict):
            continue
        ids = [str(pair.get("video_a_id") or ""), str(pair.get("video_b_id") or "")]
        titles = [str(pair.get("video_a") or ""), str(pair.get("video_b") or "")]
        pair_key = _pair_key(ids, titles)
        if len(pair_key) < 2 or pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        measured_sections = [
            key
            for key, threshold in _SECTION_THRESHOLDS.items()
            if _number(pair.get(key)) >= threshold
        ]
        metrics = {
            key: _number(pair.get(key))
            for key in (
                "hook_similarity",
                "middle_similarity",
                "ending_similarity",
                "full_similarity",
            )
            if pair.get(key) is not None
        }

        if measured_sections:
            ids, titles, identities = _references(ids, titles)
            matching_phrase = next(
                (
                    item
                    for item in evidence
                    if set(identities).issubset(set(item.get("_identities", ())))
                    and any(
                        _section_metric(section) in item["sections"]
                        for section in measured_sections
                    )
                ),
                None,
            )
            excerpts = _pair_excerpts(pair, measured_sections)
            if matching_phrase:
                pair_metric = {
                    "video_ids": [
                        video_id
                        for video_id in (
                            str(pair.get("video_a_id") or ""),
                            str(pair.get("video_b_id") or ""),
                        )
                        if video_id
                    ],
                    "video_titles": [
                        title
                        for title in (
                            str(pair.get("video_a") or ""),
                            str(pair.get("video_b") or ""),
                        )
                        if title
                    ],
                    "videos": [
                        {
                            "video_id": str(pair.get("video_a_id") or ""),
                            "title": str(pair.get("video_a") or ""),
                        },
                        {
                            "video_id": str(pair.get("video_b_id") or ""),
                            "title": str(pair.get("video_b") or ""),
                        },
                    ],
                    "metrics": metrics,
                    "excerpts": excerpts,
                }
                matching_phrase["pairwise_metrics"].append(pair_metric)
                if len(matching_phrase["pairwise_metrics"]) == 1:
                    matching_phrase["similarity_metrics"] = metrics
                else:
                    matching_phrase["similarity_metrics"] = {}
                signal = "tfidf_section_similarity"
                if signal not in matching_phrase["correlated_signals"]:
                    matching_phrase["correlated_signals"].append(signal)
                for excerpt in excerpts:
                    if excerpt not in matching_phrase["excerpts"]:
                        matching_phrase["excerpts"].append(excerpt)
                continue

            all_sections_similar = len(measured_sections) == len(_SECTION_THRESHOLDS)
            kind = (
                "similar_narrative_structure"
                if all_sections_similar
                else (
                    "similar_middle_content"
                    if "middle_similarity" in measured_sections
                    else "similar_opening_or_ending"
                )
            )
            item = {
                "evidence_id": _evidence_id("transcript", kind, pair_key),
                "category": "transcript",
                "type": kind,
                "sections": [_section_metric(section) for section in measured_sections],
                "video_ids": ids,
                "video_titles": titles,
                "phrase": "",
                "excerpts": excerpts,
                "similarity_metrics": metrics,
                "correlated_signals": ["tfidf_section_similarity"],
                "confidence": "Low",
                "why_it_matters": (
                    "Section similarity can reflect a shared topic or format. "
                    "This is a review cue, not proof that the underlying substance is repeated."
                ),
            }
            pair_evidence.append(item)
            continue

        full_similarity = _number(pair.get("full_similarity"))
        if full_similarity < 0.15:
            continue
        ids, titles, identities = _references(ids, titles)
        if any(
            set(identities).issubset(set(item.get("_identities", ())))
            for item in evidence
        ):
            continue
        topic_context.append(
            {
                "video_ids": ids,
                "video_titles": titles,
                "full_similarity": full_similarity,
                "confidence": "Low",
                "excerpts": [
                    {
                        "video_title": str(pair.get(title_key) or ""),
                        "section": "full transcript",
                        "text": str(pair.get(field) or "").strip(),
                    }
                    for title_key, field in (
                        ("video_a", "full_excerpt_a"),
                        ("video_b", "full_excerpt_b"),
                    )
                    if str(pair.get(field) or "").strip()
                ],
                "interpretation": (
                    "Some transcript vocabulary overlaps, but no repeated passage "
                    "or high section match was identified. Shared topics are not "
                    "treated as a repetitive-content finding; material variation "
                    "and viewer value cannot be determined from this score."
                ),
            }
        )
    return pair_evidence, topic_context


def _section_metric(metric: str) -> str:
    return {
        "hook_similarity": "opening",
        "middle_similarity": "middle",
        "ending_similarity": "ending",
    }.get(metric, metric)


def _pair_excerpts(pair: dict, sections) -> list[dict]:
    section_fields = {
        "hook_similarity": ("opening", "hook_excerpt_a", "hook_excerpt_b"),
        "middle_similarity": ("middle", "middle_excerpt_a", "middle_excerpt_b"),
        "ending_similarity": ("ending", "ending_excerpt_a", "ending_excerpt_b"),
        "opening": ("opening", "hook_excerpt_a", "hook_excerpt_b"),
        "middle": ("middle", "middle_excerpt_a", "middle_excerpt_b"),
        "ending": ("ending", "ending_excerpt_a", "ending_excerpt_b"),
    }
    results = []
    for section in sections:
        label, field_a, field_b = section_fields.get(section, ("", "", ""))
        if not label:
            continue
        for title_key, id_key, field in (
            ("video_a", "video_a_id", field_a),
            ("video_b", "video_b_id", field_b),
        ):
            text = str(pair.get(field) or "").strip()
            if text:
                results.append(
                    {
                        "video_id": str(pair.get(id_key) or ""),
                        "video_title": str(pair.get(title_key) or ""),
                        "section": label,
                        "text": text,
                    }
                )
    return results


def _number(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number) or number < 0:
        return 0.0
    return min(number, 1.0)


def _count(value) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _visual_evidence(report: dict) -> list[dict]:
    evidence_by_pair = {}
    pairs = report.get("pairwise") or report.get("most_similar_pairs") or []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        ids = [str(pair.get("video_a_id") or ""), str(pair.get("video_b_id") or "")]
        titles = [str(pair.get("video_a") or ""), str(pair.get("video_b") or "")]
        pair_key = _pair_key(ids, titles)
        if len(pair_key) < 2:
            continue
        ids, titles, identities = _references(ids, titles)
        evidence_by_pair.setdefault(
            pair_key,
            {
                "evidence_id": _evidence_id(
                    "visual",
                    "thumbnail-pair",
                    pair_key,
                ),
                "category": "visual",
                "type": "similar_thumbnail_pattern",
                "sections": ["thumbnail"],
                "video_ids": ids,
                "video_titles": titles,
                "phrase": "",
                "excerpts": [],
                "similarity_metrics": {},
                "correlated_signals": [
                    "perceptual_hash",
                    "difference_hash",
                    "color",
                    "composition",
                ],
                "confidence": "Low",
                "why_it_matters": (
                    "A similar thumbnail pattern may be a recurring series style or "
                    "branding. Image metrics are correlated and are counted as one "
                    "pair-level observation."
                ),
                "_identities": identities,
                "_pair_key": pair_key,
            },
        )
        item = evidence_by_pair[pair_key]
        item["similarity_metrics"] = {
            key: _number(pair.get(key))
            for key in (
                "overall_similarity",
                "perceptual_similarity",
                "difference_hash_similarity",
                "color_similarity",
                "composition_similarity",
                "ocr_similarity",
                "ocr_placement_similarity",
            )
            if pair.get(key) is not None
        }
        if pair.get("evidence"):
            item["excerpts"].append(
                {"section": "thumbnail", "text": str(pair["evidence"])}
            )

    grouped_pairs = set()
    template_evidence = []
    for group in report.get("repeated_templates", []) or []:
        if isinstance(group, dict):
            ids = _as_strings(group.get("video_ids"))
            titles = _as_strings(group.get("video_titles"))
        elif isinstance(group, (list, tuple)):
            ids, titles = [], _as_strings(group)
        else:
            continue
        group_key = tuple(sorted(ids)) if len(ids) >= 2 else tuple(sorted(titles))
        if len(group_key) < 2:
            continue
        group_id = _evidence_id("visual", "template-group", group_key)
        affected_pair_keys = [
            pair_key
            for pair_key in evidence_by_pair
            if set(pair_key).issubset(set(group_key))
        ]
        if affected_pair_keys:
            grouped_pairs.update(affected_pair_keys)
            pair_items = [evidence_by_pair[key] for key in affected_pair_keys]
            template_evidence.append(
                {
                    "evidence_id": group_id,
                    "category": "visual",
                    "type": "similar_thumbnail_template_group",
                    "sections": ["thumbnail"],
                    "video_ids": ids,
                    "video_titles": titles,
                    "phrase": "",
                    "excerpts": [
                        excerpt
                        for item in pair_items
                        for excerpt in item["excerpts"]
                    ],
                    "similarity_metrics": {},
                    "pairwise_metrics": [
                        {
                            "video_ids": item["video_ids"],
                            "video_titles": item["video_titles"],
                            "metrics": item["similarity_metrics"],
                        }
                        for item in pair_items
                    ],
                    "correlated_signals": sorted(
                        {
                            signal
                            for item in pair_items
                            for signal in item["correlated_signals"]
                        }
                    ),
                    "confidence": "Low",
                    "why_it_matters": (
                        "A repeated visual template is descriptive evidence. Consistent "
                        "branding and recurring series formats may explain the pattern; "
                        "the measurements from its thumbnail pairs are grouped together."
                    ),
                    "_identities": tuple(f"id:{value}" for value in ids)
                    or tuple(f"title:{value}" for value in titles),
                    "_pair_key": group_key,
                }
            )
        else:
            item = {
                "evidence_id": group_id,
                "category": "visual",
                "type": "similar_thumbnail_template_group",
                "sections": ["thumbnail"],
                "video_ids": ids,
                "video_titles": titles,
                "phrase": "",
                "excerpts": [],
                "similarity_metrics": {},
                "correlated_signals": ["visual_template_cluster"],
                "confidence": "Low",
                "why_it_matters": (
                    "A repeated visual template is descriptive evidence. Consistent "
                    "branding and recurring series formats may explain the pattern."
                ),
                "_identities": tuple(f"id:{value}" for value in ids)
                or tuple(f"title:{value}" for value in titles),
                "_pair_key": group_key,
            }
            evidence_by_pair[group_key] = item

    evidence_by_pair = {
        key: item
        for key, item in evidence_by_pair.items()
        if key not in grouped_pairs
    }
    for item in template_evidence:
        evidence_by_pair[item["_pair_key"]] = item

    for finding in report.get("repeated_ocr_phrases", []) or []:
        if not isinstance(finding, dict):
            continue
        phrase = str(finding.get("phrase") or "").strip()
        ids, titles, _ = _references(
            finding.get("video_ids"),
            finding.get("video_titles"),
        )
        group_key = tuple(sorted(ids)) if len(ids) >= 2 else tuple(sorted(titles))
        if not phrase or len(group_key) < 2:
            continue
        phrase_norm = _normalize(phrase)
        matching = [
            item
            for item in evidence_by_pair.values()
            if set(item["_pair_key"]).issubset(set(group_key))
            or set(group_key).issubset(set(item["_pair_key"]))
        ]
        if matching:
            item = matching[0]
            if len(matching) > 1:
                matched_keys = [matched["_pair_key"] for matched in matching]
                pairwise_metrics = []
                excerpts = []
                signals = set()
                all_ids = set(ids)
                all_titles = set(titles)
                for matched in matching:
                    all_ids.update(matched["video_ids"])
                    all_titles.update(matched["video_titles"])
                    signals.update(matched["correlated_signals"])
                    excerpts.extend(matched["excerpts"])
                    if matched.get("pairwise_metrics"):
                        pairwise_metrics.extend(matched["pairwise_metrics"])
                    elif matched["similarity_metrics"]:
                        pairwise_metrics.append(
                            {
                                "video_ids": matched["video_ids"],
                                "video_titles": matched["video_titles"],
                                "metrics": matched["similarity_metrics"],
                            }
                        )
                item.update(
                    {
                        "evidence_id": _evidence_id(
                            "visual",
                            "thumbnail-pattern-group",
                            group_key,
                        ),
                        "type": "similar_thumbnail_pattern_group",
                        "video_ids": sorted(all_ids),
                        "video_titles": sorted(all_titles),
                        "excerpts": list(
                            {
                                (excerpt.get("section"), excerpt.get("text")): excerpt
                                for excerpt in excerpts
                            }.values()
                        ),
                        "similarity_metrics": {},
                        "pairwise_metrics": pairwise_metrics,
                        "correlated_signals": sorted(signals),
                        "_identities": tuple(f"id:{value}" for value in all_ids)
                        or tuple(f"title:{value}" for value in all_titles),
                        "_pair_key": group_key,
                    }
                )
                for matched_key in matched_keys:
                    evidence_by_pair.pop(matched_key, None)
                evidence_by_pair[group_key] = item
            item.setdefault("repeated_ocr_phrases", [])
            if phrase not in item["repeated_ocr_phrases"]:
                item["repeated_ocr_phrases"].append(phrase)
            continue
        evidence_by_pair[group_key] = {
            "evidence_id": _evidence_id(
                "visual",
                "repeated-ocr",
                (*group_key, phrase_norm),
            ),
            "category": "visual",
            "type": "repeated_thumbnail_text",
            "sections": ["thumbnail_text"],
            "video_ids": ids,
            "video_titles": titles,
            "phrase": phrase,
            "excerpts": [{"section": "thumbnail_text", "text": phrase}],
            "similarity_metrics": {},
            "correlated_signals": ["ocr_text"],
            "confidence": "Low",
            "why_it_matters": (
                "Repeated thumbnail wording may be a branded series label or "
                "headline template; it is not counted separately from matching visual evidence."
            ),
            "_identities": tuple(f"id:{value}" for value in ids)
            or tuple(f"title:{value}" for value in titles),
            "_pair_key": group_key,
        }

    evidence = [
        item
        for item in evidence_by_pair.values()
        if _number(item["similarity_metrics"].get("overall_similarity")) >= 0.78
        or item.get("repeated_ocr_phrases")
        or item.get("pairwise_metrics")
        or item["type"] == "repeated_thumbnail_text"
        or item["type"] == "similar_thumbnail_template_group"
    ]
    for item in evidence:
        item.pop("_identities", None)
        item.pop("_pair_key", None)
    return evidence


def _middle_finding_count(evidence: list[dict]) -> int:
    finding_ids = set()
    for item in evidence:
        if (
            item["category"] != "transcript"
            or "middle" not in item["sections"]
            or item["type"] != "repeated_phrase"
        ):
            continue
        finding_ids.add(item["evidence_id"])
    return len(finding_ids)


def _transcript_level(evidence: list[dict]) -> str:
    middle_findings = _middle_finding_count(evidence)
    if middle_findings >= 3:
        return "Elevated"
    if middle_findings:
        return "Moderate"

    structured_pairs = {
        _pair_key(item.get("video_ids"), item.get("video_titles"))
        for item in evidence
        if item["category"] == "transcript"
        and item["type"] == "similar_narrative_structure"
    }
    if len(structured_pairs) >= 3:
        return "Moderate"
    return "Low"


def _indicator(
    status: str,
    level: str,
    finding_count: int,
    summary: str,
    confidence: str = "Low",
) -> dict:
    return {
        "status": status,
        "level": level,
        "finding_count": finding_count,
        "confidence": confidence if status != "NOT ASSESSED" else "NOT ASSESSED",
        "summary": summary,
    }


def _normalize_external_evidence(item: dict) -> dict:
    """Normalize evidence from metadata, policy, or semantic analyzers."""
    sections = item.get("sections")
    if not sections:
        sections = [item.get("category", "general")]
    return {
        **item,
        "sections": sections,
        "video_ids": _as_strings(item.get("video_ids")),
        "video_titles": _as_strings(item.get("video_titles")),
        "excerpts": list(item.get("excerpts") or []),
        "similarity_metrics": dict(item.get("similarity_metrics") or item.get("metrics") or {}),
        "confidence": item.get("confidence") or "Low",
        "why_it_matters": item.get("why_it_matters") or "",
    }


def _recommendations(evidence: list[dict]) -> list[dict]:
    grouped = {}
    for item in evidence:
        category = item.get("category")
        if category == "transcript" and "middle" in item["sections"]:
            text = (
                "Review the repeated body passage and replace recycled explanation "
                "with video-specific examples or analysis."
            )
        elif category == "transcript" and "opening" in item["sections"]:
            text = (
                "Review whether repeated openings also repeat the substantive setup; "
                "a consistent greeting alone can be retained."
            )
        elif category == "transcript" and "ending" in item["sections"]:
            text = (
                "A consistent sign-off can be retained; check that each video's "
                "main explanation and conclusion remain specific to its subject."
            )
        elif category == "transcript":
            text = (
                "Review the similar transcript sections and vary the explanation, "
                "examples, or narrative progression where the substance is repeated."
            )
        elif category == "metadata":
            text = (
                "Review flagged titles, descriptions, tags, or upload bursts to ensure "
                "packaging is accurate, distinct, and free of hashtag/keyword stuffing."
            )
        elif category == "policy":
            policy_url = item.get("policy_url", "")
            policy_title = item.get("policy_title", "official YouTube policy")
            suffix = f" ({policy_url})" if policy_url else ""
            text = (
                f"Manually review flagged text against {policy_title}{suffix} "
                "to confirm proper framing, rights, or disclosures."
            )
        elif category == "semantic":
            text = (
                "Vary script structure, transitions, and phrasing so videos do not "
                "read like paraphrased versions of the same template."
            )
        else:
            text = (
                "Keep recognizable channel branding if useful, while varying "
                "thumbnail composition or headline when the videos have different focuses."
            )
        recommendation = grouped.setdefault(
            text,
            {"text": text, "evidence_ids": [], "video_ids": []},
        )
        recommendation["evidence_ids"].append(item["evidence_id"])
        recommendation["video_ids"] = sorted(
            set(recommendation["video_ids"]) | set(item["video_ids"])
        )
    return list(grouped.values())


def analyze_channel_risk(
    transcript_report: dict | None,
    visual_report: dict | None,
    metadata_report: dict | None = None,
    policy_report: dict | None = None,
    semantic_report: dict | None = None,
) -> dict:
    """Combine existing reports without treating similarity as a policy verdict."""
    transcript_report = transcript_report or {}
    visual_report = visual_report or {}
    transcript_video_count = _count(transcript_report.get("videos_analyzed"))
    thumbnail_count = _count(visual_report.get("thumbnails_analyzed"))
    transcript_assessed = transcript_video_count >= 2
    visual_assessed = thumbnail_count >= 2

    if transcript_assessed:
        transcript_evidence = _repeated_phrase_evidence(transcript_report)
        pair_evidence, topic_context = _pairwise_transcript_evidence(
            transcript_report,
            transcript_evidence,
        )
        for item in transcript_evidence:
            item.pop("_identities", None)
        transcript_evidence.extend(pair_evidence)
    else:
        transcript_evidence = []
        topic_context = []
    visual_evidence = _visual_evidence(visual_report) if visual_assessed else []

    metadata_assessed = bool(
        metadata_report
        and _count(metadata_report.get("videos_analyzed")) >= 1
        and metadata_report.get("status") != "NOT ASSESSED"
    )
    metadata_evidence = (
        [_normalize_external_evidence(item) for item in (metadata_report.get("evidence") or [])]
        if metadata_assessed
        else []
    )

    policy_assessed = bool(
        policy_report
        and _count(policy_report.get("videos_analyzed")) >= 1
        and policy_report.get("status") != "NOT ASSESSED"
    )
    policy_evidence = (
        [_normalize_external_evidence(item) for item in (policy_report.get("evidence") or [])]
        if policy_assessed
        else []
    )

    semantic_assessed = bool(
        semantic_report
        and _count(semantic_report.get("videos_analyzed")) >= 2
        and semantic_report.get("status") != "NOT ASSESSED"
    )
    semantic_evidence = (
        [_normalize_external_evidence(item) for item in (semantic_report.get("evidence") or [])]
        if semantic_assessed
        else []
    )

    seen_ids: set[str] = set()
    evidence: list[dict] = []
    for item in (
        transcript_evidence
        + visual_evidence
        + metadata_evidence
        + policy_evidence
        + semantic_evidence
    ):
        ev_id = item.get("evidence_id")
        if ev_id and ev_id in seen_ids:
            continue
        if ev_id:
            seen_ids.add(ev_id)
        evidence.append(item)

    transcript_level = (
        _transcript_level(transcript_evidence)
        if transcript_assessed
        else "NOT ASSESSED"
    )
    if transcript_assessed:
        transcript_status = (
            "PATTERN INDICATORS OBSERVED"
            if transcript_evidence
            else "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
        )
        transcript_summary = (
            "Transcript patterns are review cues only; repeated openings or endings "
            "are not treated as problems without substantive overlap."
            if transcript_evidence
            else "No repeated transcript pattern was detected in the available transcripts."
        )
    else:
        transcript_status = "NOT ASSESSED"
        transcript_summary = "No usable transcript analysis was available."

    visual_level = "NOT ASSESSED"
    if visual_assessed:
        visual_level = (
            "Moderate"
            if len(visual_evidence) >= 3
            else "Low"
        )
        visual_status = (
            "VISUAL PATTERN OBSERVED (CONTEXT ONLY)"
            if visual_evidence
            else "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
        )
        visual_summary = (
            "Visual patterns are descriptive and may reflect branding or recurring "
            "series formats; image measurements are grouped as one observation per pair."
            if visual_evidence
            else "No repeated thumbnail pattern was detected in the available images."
        )
    else:
        visual_status = "NOT ASSESSED"
        visual_summary = "No valid thumbnail analysis was available."

    if metadata_assessed:
        metadata_level = str(metadata_report.get("level") or "Low")
        metadata_status = str(
            metadata_report.get("status")
            or (
                "METADATA PATTERNS OBSERVED"
                if metadata_evidence
                else "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
            )
        )
        metadata_summary = (
            "Metadata review cues cover titles, descriptions, hashtags, tags, format "
            "mix, and upload cadence; they do not prove spam or policy violations."
            if metadata_evidence
            else "No metadata repetition or spam cue was detected in available metadata."
        )
    else:
        metadata_level = "NOT ASSESSED"
        metadata_status = "NOT ASSESSED"
        metadata_summary = "No metadata analysis was provided."

    if policy_assessed:
        policy_level = str(policy_report.get("level") or "Low")
        policy_status = str(
            policy_report.get("status")
            or (
                "POLICY SIGNALS OBSERVED"
                if policy_evidence
                else "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
            )
        )
        policy_summary = (
            "Advisory keyword and metadata signals linked to official YouTube policies. "
            "Context cannot be verified automatically; review flagged items manually."
            if policy_evidence
            else "No policy-risk signal was detected in available text evidence."
        )
    else:
        policy_level = "NOT ASSESSED"
        policy_status = "NOT ASSESSED"
        policy_summary = "No policy signal scan was provided."

    if semantic_assessed:
        semantic_level = str(semantic_report.get("level") or "Low")
        semantic_status = str(
            semantic_report.get("status")
            or (
                "SEMANTIC OR TEMPLATE PATTERNS OBSERVED"
                if semantic_evidence
                else "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
            )
        )
        semantic_summary = (
            "Semantic and structural cues highlight possible paraphrased templates or "
            "uniform script pacing; raw audio and video frames are not assessed."
            if semantic_evidence
            else "No paraphrased-template or pacing uniformity cue was detected."
        )
    else:
        semantic_level = "NOT ASSESSED"
        semantic_status = "NOT ASSESSED"
        semantic_summary = "At least two transcripts are needed for semantic comparison."

    # Visual-only similarity never raises the overall channel indicator.
    assessed_levels = [
        level
        for level in (
            transcript_level,
            semantic_level,
            metadata_level,
            policy_level,
            "Low" if visual_assessed else "NOT ASSESSED",
        )
        if level != "NOT ASSESSED"
    ]
    overall_level = max(
        assessed_levels,
        key={"Low": 0, "Moderate": 1, "Elevated": 2}.__getitem__,
        default="NOT ASSESSED",
    )
    any_assessed = any(
        (
            transcript_assessed,
            visual_assessed,
            metadata_assessed,
            policy_assessed,
            semantic_assessed,
        )
    )
    overall_status = (
        "ASSESSED"
        if any_assessed
        else "NOT ASSESSED"
    )
    overall_summary = (
        "Qualitative pattern indicators combine available transcript, semantic, metadata, "
        "policy-signal, and thumbnail evidence; they do not predict or determine YouTube "
        "decisions. Visual-only similarity does not raise the overall channel indicator."
        if any_assessed
        else "There is not enough transcript, metadata, or thumbnail evidence to assess this channel."
    )

    has_moderate_evidence = any(
        item["type"] == "repeated_phrase" and "middle" in item["sections"]
        for item in transcript_evidence
    ) or any(
        item.get("confidence") in {"Moderate", "High"}
        for item in (metadata_evidence + policy_evidence + semantic_evidence)
    )

    recommendations = _recommendations(evidence)
    dimension_breakdown = [
        {
            "dimension": "Transcript Repetition",
            "status": transcript_status,
            "level": transcript_level,
            "findings": len(transcript_evidence),
            "notes": transcript_summary,
        },
        {
            "dimension": "Semantic & Template Structure",
            "status": semantic_status,
            "level": semantic_level,
            "findings": len(semantic_evidence),
            "notes": semantic_summary,
        },
        {
            "dimension": "Visual Repetition",
            "status": visual_status,
            "level": visual_level,
            "findings": len(visual_evidence),
            "notes": visual_summary,
        },
        {
            "dimension": "Metadata Hygiene",
            "status": metadata_status,
            "level": metadata_level,
            "findings": len(metadata_evidence),
            "notes": metadata_summary,
        },
        {
            "dimension": "Policy Signals",
            "status": policy_status,
            "level": policy_level,
            "findings": len(policy_evidence),
            "notes": policy_summary,
        },
        {
            "dimension": "Reused Content",
            "status": "NOT ASSESSED",
            "level": "NOT ASSESSED",
            "findings": 0,
            "notes": "Requires external source provenance and transformation evidence.",
        },
    ]
    policy_references = [
        {
            "policy_key": key,
            "title": meta["title"],
            "url": meta["url"],
            "reviewed_on": meta["reviewed_on"],
        }
        for key, meta in POLICY_CATALOG.items()
    ]

    return {
        "summary": {
            "status": overall_status,
            "level": overall_level,
            "text": overall_summary,
            "confidence": (
                "Moderate"
                if has_moderate_evidence
                else ("Low" if any_assessed else "NOT ASSESSED")
            ),
        },
        "indicators": {
            "transcript": _indicator(
                transcript_status,
                transcript_level,
                len(transcript_evidence),
                transcript_summary,
                (
                    "Moderate"
                    if any(
                        item["type"] == "repeated_phrase"
                        and "middle" in item["sections"]
                        for item in transcript_evidence
                    )
                    else "Low"
                ),
            ),
            "visual": _indicator(
                visual_status,
                visual_level,
                len(visual_evidence),
                visual_summary,
                "Low",
            ),
            "metadata": _indicator(
                metadata_status,
                metadata_level,
                len(metadata_evidence),
                metadata_summary,
                (
                    "Moderate"
                    if any(
                        item.get("confidence") in {"Moderate", "High"}
                        for item in metadata_evidence
                    )
                    else "Low"
                ),
            ),
            "policy": _indicator(
                policy_status,
                policy_level,
                len(policy_evidence),
                policy_summary,
                (
                    "Moderate"
                    if any(
                        item.get("confidence") in {"Moderate", "High"}
                        for item in policy_evidence
                    )
                    else "Low"
                ),
            ),
            "semantic": _indicator(
                semantic_status,
                semantic_level,
                len(semantic_evidence),
                semantic_summary,
                (
                    "Moderate"
                    if any(
                        item.get("confidence") in {"Moderate", "High"}
                        for item in semantic_evidence
                    )
                    else "Low"
                ),
            ),
        },
        "dimension_breakdown": dimension_breakdown,
        "repetitive_content": {
            "status": transcript_status,
            "level": transcript_level,
            "interpretation": (
                "Transcript and structure patterns are review cues. They do not "
                "establish generic or mass-produced content, viewer value, or a "
                "YouTube policy decision."
            ),
        },
        "reused_content": {
            "status": "NOT ASSESSED",
            "reason": (
                "The available reports compare videos within this channel but do not "
                "establish external source provenance, ownership, or the creator's "
                "commentary and transformation."
            ),
        },
        "branding_and_recurring_formats": {
            "interpretation": (
                "Consistent branding, shared intros/outros, and recurring formats "
                "are not findings by themselves. Review whether the substantive "
                "content differs meaningfully."
            )
        },
        "shared_topic_context": topic_context,
        "evidence": evidence,
        "recommendations": recommendations,
        "coverage": {
            "transcripts": {
                "status": "ASSESSED" if transcript_assessed else "NOT ASSESSED",
                "videos_analyzed": transcript_video_count,
                "missing_transcripts": _as_strings(
                    transcript_report.get("missing_transcripts")
                ),
            },
            "visual": {
                "status": "ASSESSED" if visual_assessed else "NOT ASSESSED",
                "thumbnails_analyzed": thumbnail_count,
                "missing_thumbnails": _as_strings(
                    visual_report.get("missing_thumbnails")
                ),
            },
            "metadata": {
                "status": "ASSESSED" if metadata_assessed else "NOT ASSESSED",
                "videos_analyzed": _count(metadata_report.get("videos_analyzed"))
                if metadata_report
                else 0,
            },
            "policy": {
                "status": "ASSESSED" if policy_assessed else "NOT ASSESSED",
                "videos_analyzed": _count(policy_report.get("videos_analyzed"))
                if policy_report
                else 0,
            },
            "semantic": {
                "status": "ASSESSED" if semantic_assessed else "NOT ASSESSED",
                "videos_analyzed": _count(semantic_report.get("videos_analyzed"))
                if semantic_report
                else 0,
            },
            "reused_content": "NOT ASSESSED",
        },
        "limitations": [
            "Similarity values and keyword matches are descriptive heuristics, not probabilities or policy determinations.",
            "Topic overlap, consistent branding, and recurring formats can produce similarity findings.",
            "The available reports do not establish original-source provenance or audience value.",
            "Raw video frames and audio tracks (such as footage reuse or TTS waveforms) are not assessed.",
            "Only the analyzed public videos and available metadata, transcripts, and thumbnails are covered.",
        ],
        "policy_reference": {
            "url": "https://support.google.com/youtube/answer/1311392?hl=en",
            "reviewed_on": REVIEWED_ON,
        },
        "policy_references": policy_references,
    }

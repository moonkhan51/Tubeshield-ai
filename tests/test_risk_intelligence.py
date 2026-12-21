from modules.risk_intelligence import analyze_channel_risk


def transcript_report(**overrides):
    report = {
        "videos_analyzed": 2,
        "missing_transcripts": [],
        "repeated_openings": [],
        "repeated_middle": [],
        "repeated_endings": [],
        "pairwise": [],
    }
    report.update(overrides)
    return report


def visual_report(**overrides):
    report = {
        "thumbnails_analyzed": 0,
        "missing_thumbnails": [],
        "pairwise": [],
        "most_similar_pairs": [],
        "repeated_templates": [],
        "repeated_ocr_phrases": [],
    }
    report.update(overrides)
    return report


def test_repeated_hooks_are_evidence_but_not_automatically_elevated():
    risk = analyze_channel_risk(
        transcript_report(
            repeated_openings=[
                {
                    "phrase": "Welcome back to our channel",
                    "video_ids": ["video-a", "video-b"],
                    "video_titles": ["Video A", "Video B"],
                    "evidence_excerpt": "Welcome back to our channel.",
                }
            ]
        ),
        visual_report(),
    )

    evidence = risk["evidence"][0]
    assert evidence["sections"] == ["opening"]
    assert evidence["video_ids"] == ["video-a", "video-b"]
    assert risk["indicators"]["transcript"]["level"] == "Low"
    assert "greeting alone" in risk["recommendations"][0]["text"]


def test_repeated_endings_are_contextualized_as_possible_sign_offs():
    risk = analyze_channel_risk(
        transcript_report(
            repeated_endings=[
                {
                    "phrase": "Thanks for watching and subscribe",
                    "video_ids": ["video-a", "video-b"],
                    "video_titles": ["Video A", "Video B"],
                    "evidence_excerpt": "Thanks for watching and subscribe.",
                }
            ]
        ),
        visual_report(),
    )

    assert risk["evidence"][0]["sections"] == ["ending"]
    assert "consistent sign-off" in risk["recommendations"][0]["text"]
    assert risk["indicators"]["transcript"]["level"] == "Low"


def test_one_repeated_middle_finding_across_three_videos_is_not_counted_per_pair():
    finding = {
        "phrase": "The repeated explanation gives the same instructions",
        "video_ids": ["video-a", "video-b", "video-c"],
        "video_titles": ["Video A", "Video B", "Video C"],
        "evidence_excerpt": "The repeated explanation gives the same instructions.",
    }
    risk = analyze_channel_risk(
        transcript_report(repeated_middle=[finding]),
        visual_report(),
    )

    assert len(risk["evidence"]) == 1
    assert risk["evidence"][0]["sections"] == ["middle"]
    assert risk["indicators"]["transcript"]["level"] == "Moderate"
    assert risk["recommendations"][0]["evidence_ids"] == [
        risk["evidence"][0]["evidence_id"]
    ]


def test_distinct_repeated_middle_findings_can_raise_transcript_indicator():
    findings = [
        {
            "phrase": phrase,
            "video_ids": ["video-a", "video-b", "video-c"],
            "video_titles": ["Video A", "Video B", "Video C"],
            "evidence_excerpt": phrase + ".",
        }
        for phrase in (
            "The first repeated explanation has unique substance",
            "The second repeated example has separate supporting details",
            "The third recycled sequence has its own distinct information",
        )
    ]
    risk = analyze_channel_risk(
        transcript_report(repeated_middle=findings),
        visual_report(),
    )

    assert len(risk["evidence"]) == 3
    assert risk["indicators"]["transcript"]["level"] == "Elevated"


def test_tfidf_and_exact_phrase_for_same_middle_passage_are_deduplicated():
    report = transcript_report(
        repeated_middle=[
            {
                "phrase": "The same middle explanation is repeated",
                "video_ids": ["video-a", "video-b"],
                "video_titles": ["Video A", "Video B"],
                "evidence_excerpt": "The same middle explanation is repeated.",
            }
        ],
        pairwise=[
            {
                "video_a_id": "video-a",
                "video_b_id": "video-b",
                "video_a": "Video A",
                "video_b": "Video B",
                "middle_similarity": 0.91,
                "middle_excerpt_a": "The same middle explanation is repeated.",
                "middle_excerpt_b": "The same middle explanation is repeated.",
            }
        ],
    )

    risk = analyze_channel_risk(report, visual_report())

    assert len(risk["evidence"]) == 1
    assert "exact_ngram" in risk["evidence"][0]["correlated_signals"]
    assert "tfidf_section_similarity" in risk["evidence"][0]["correlated_signals"]
    assert risk["evidence"][0]["similarity_metrics"]["middle_similarity"] == 0.91
    assert risk["evidence"][0]["pairwise_metrics"][0]["video_ids"] == [
        "video-a",
        "video-b",
    ]
    assert {
        excerpt["video_id"]
        for excerpt in risk["evidence"][0]["pairwise_metrics"][0]["excerpts"]
    } == {"video-a", "video-b"}


def test_repeated_phrase_preserves_each_pair_score_and_excerpt_video_association():
    report = transcript_report(
        videos_analyzed=3,
        repeated_middle=[
            {
                "phrase": "A repeated phrase across three videos has clear evidence",
                "video_ids": ["video-a", "video-b", "video-c"],
                "video_titles": ["Video A", "Video B", "Video C"],
                "evidence_excerpt": "A repeated phrase across three videos has clear evidence.",
            }
        ],
        pairwise=[
            {
                "video_a_id": "video-c",
                "video_b_id": "video-a",
                "video_a": "Alpha title",
                "video_b": "Zulu title",
                "middle_similarity": 0.72,
                "middle_excerpt_a": "Pair excerpt from video-c.",
                "middle_excerpt_b": "Pair excerpt from video-a.",
            },
            {
                "video_a_id": "video-a",
                "video_b_id": "video-b",
                "video_a": "Video A",
                "video_b": "Video B",
                "middle_similarity": 0.83,
                "middle_excerpt_a": "Pair excerpt from Video A.",
                "middle_excerpt_b": "Pair excerpt from Video B.",
            },
            {
                "video_a_id": "video-b",
                "video_b_id": "video-c",
                "video_a": "Video B",
                "video_b": "Video C",
                "middle_similarity": 0.96,
                "middle_excerpt_a": "Pair excerpt from Video B.",
                "middle_excerpt_b": "Pair excerpt from Video C.",
            },
        ],
    )
    risk = analyze_channel_risk(report, visual_report())
    evidence = next(item for item in risk["evidence"] if item["type"] == "repeated_phrase")

    pair_metrics = {
        frozenset(pair["video_ids"]): pair
        for pair in evidence["pairwise_metrics"]
    }
    assert (
        pair_metrics[frozenset({"video-c", "video-a"})]["metrics"]["middle_similarity"]
        == 0.72
    )
    assert (
        pair_metrics[frozenset({"video-a", "video-b"})]["metrics"]["middle_similarity"]
        == 0.83
    )
    assert (
        pair_metrics[frozenset({"video-b", "video-c"})]["metrics"]["middle_similarity"]
        == 0.96
    )
    assert evidence["similarity_metrics"] == {}

    for pair in pair_metrics.values():
        expected = {
            video["video_id"]: video["title"]
            for video in pair["videos"]
        }
        assert all(
            expected[excerpt["video_id"]] == excerpt["video_title"]
            for excerpt in pair["excerpts"]
        )
        assert {
            excerpt["video_id"] for excerpt in pair["excerpts"]
        } == set(pair["video_ids"])


def test_repeated_narrative_structure_is_one_finding_per_video_pair():
    pairs = []
    for left, right in (
        ("video-a", "video-b"),
        ("video-a", "video-c"),
        ("video-b", "video-c"),
    ):
        pairs.append(
            {
                "video_a_id": left,
                "video_b_id": right,
                "video_a": left,
                "video_b": right,
                "hook_similarity": 0.82,
                "middle_similarity": 0.79,
                "ending_similarity": 0.81,
                "full_similarity": 0.80,
                "hook_excerpt_a": "A shared opening setup.",
                "hook_excerpt_b": "A shared opening setup.",
                "middle_excerpt_a": "A similar sequence of explanation.",
                "middle_excerpt_b": "A similar sequence of explanation.",
                "ending_excerpt_a": "The same style of conclusion.",
                "ending_excerpt_b": "The same style of conclusion.",
            }
        )

    risk = analyze_channel_risk(
        transcript_report(videos_analyzed=3, pairwise=pairs),
        visual_report(),
    )

    assert len(risk["evidence"]) == 3
    assert all(
        item["type"] == "similar_narrative_structure"
        for item in risk["evidence"]
    )
    assert risk["indicators"]["transcript"]["level"] == "Moderate"


def test_similar_topics_without_repeated_passages_are_context_not_risk():
    risk = analyze_channel_risk(
        transcript_report(
            pairwise=[
                {
                    "video_a_id": "video-a",
                    "video_b_id": "video-b",
                    "video_a": "Tomato guide",
                    "video_b": "Tomato garden update",
                    "full_similarity": 0.34,
                    "hook_similarity": 0.12,
                    "middle_similarity": 0.18,
                    "ending_similarity": 0.10,
                    "full_excerpt_a": "Growing tomatoes in a small garden.",
                    "full_excerpt_b": "Tomato plants need different care in winter.",
                }
            ]
        ),
        visual_report(),
    )

    assert risk["shared_topic_context"][0]["video_ids"] == ["video-a", "video-b"]
    assert risk["evidence"] == []
    assert risk["indicators"]["transcript"]["level"] == "Low"
    assert risk["recommendations"] == []


def test_visual_pair_template_and_ocr_signals_form_one_evidence_cluster():
    risk = analyze_channel_risk(
        transcript_report(videos_analyzed=0),
        visual_report(
            thumbnails_analyzed=2,
            pairwise=[
                {
                    "video_a_id": "video-a",
                    "video_b_id": "video-b",
                    "video_a": "Video A",
                    "video_b": "Video B",
                    "overall_similarity": 0.88,
                    "perceptual_similarity": 0.9,
                    "difference_hash_similarity": 0.84,
                    "color_similarity": 0.92,
                    "composition_similarity": 0.87,
                    "ocr_similarity": 0.9,
                    "ocr_placement_similarity": 0.95,
                    "evidence": "pHash=0.90; OCR=0.90",
                }
            ],
            repeated_templates=[
                {"video_ids": ["video-a", "video-b"], "video_titles": ["Video A", "Video B"]}
            ],
            repeated_ocr_phrases=[
                {
                    "phrase": "Big update now",
                    "video_ids": ["video-a", "video-b"],
                    "video_titles": ["Video A", "Video B"],
                }
            ],
        ),
    )

    visual_evidence = [item for item in risk["evidence"] if item["category"] == "visual"]
    assert len(visual_evidence) == 1
    assert visual_evidence[0]["video_ids"] == ["video-a", "video-b"]
    assert visual_evidence[0]["repeated_ocr_phrases"] == ["Big update now"]
    assert len(visual_evidence[0]["pairwise_metrics"]) == 1


def test_visual_similarity_pairs_inside_one_template_group_are_deduplicated():
    pairs = []
    for left, right in (
        ("video-a", "video-b"),
        ("video-a", "video-c"),
        ("video-b", "video-c"),
    ):
        pairs.append(
            {
                "video_a_id": left,
                "video_b_id": right,
                "video_a": left,
                "video_b": right,
                "overall_similarity": 0.82,
                "perceptual_similarity": 0.8,
                "difference_hash_similarity": 0.8,
                "color_similarity": 0.8,
                "composition_similarity": 0.8,
            }
        )

    risk = analyze_channel_risk(
        transcript_report(videos_analyzed=0),
        visual_report(
            thumbnails_analyzed=3,
            pairwise=pairs,
            repeated_templates=[
                {
                    "video_ids": ["video-a", "video-b", "video-c"],
                    "video_titles": ["video-a", "video-b", "video-c"],
                }
            ],
        ),
    )

    visual_evidence = [item for item in risk["evidence"] if item["category"] == "visual"]
    assert len(visual_evidence) == 1
    assert len(visual_evidence[0]["pairwise_metrics"]) == 3


def test_repeated_ocr_across_pairs_is_one_correlated_visual_finding():
    pairs = []
    for left, right in (
        ("video-a", "video-b"),
        ("video-a", "video-c"),
        ("video-b", "video-c"),
    ):
        pairs.append(
            {
                "video_a_id": left,
                "video_b_id": right,
                "video_a": left,
                "video_b": right,
                "overall_similarity": 0.7,
                "perceptual_similarity": 0.7,
            }
        )

    risk = analyze_channel_risk(
        transcript_report(videos_analyzed=0),
        visual_report(
            thumbnails_analyzed=3,
            pairwise=pairs,
            repeated_ocr_phrases=[
                {
                    "phrase": "Same series label",
                    "video_ids": ["video-a", "video-b", "video-c"],
                    "video_titles": ["video-a", "video-b", "video-c"],
                }
            ],
        ),
    )

    visual_evidence = [item for item in risk["evidence"] if item["category"] == "visual"]
    assert len(visual_evidence) == 1
    assert visual_evidence[0]["video_ids"] == ["video-a", "video-b", "video-c"]
    assert len(visual_evidence[0]["pairwise_metrics"]) == 3


def test_visual_branding_similarity_alone_does_not_elevate_channel_level():
    risk = analyze_channel_risk(
        transcript_report(videos_analyzed=0),
        visual_report(
            thumbnails_analyzed=2,
            pairwise=[
                {
                    "video_a_id": "video-a",
                    "video_b_id": "video-b",
                    "video_a": "Video A",
                    "video_b": "Video B",
                    "overall_similarity": 0.81,
                    "perceptual_similarity": 0.72,
                    "difference_hash_similarity": 0.70,
                    "color_similarity": 0.94,
                    "composition_similarity": 0.91,
                    "evidence": "Similar palette and composition.",
                }
            ],
            repeated_templates=[
                {"video_ids": ["video-a", "video-b"], "video_titles": ["Video A", "Video B"]}
            ],
        ),
    )

    assert risk["summary"]["level"] == "Low"
    assert risk["branding_and_recurring_formats"]["interpretation"]
    assert "branding" in risk["indicators"]["visual"]["summary"]


def test_missing_transcript_and_visual_data_are_not_assessed_not_no_issue():
    risk = analyze_channel_risk(
        transcript_report(videos_analyzed=0, missing_transcripts=["Video A"]),
        visual_report(thumbnails_analyzed=0, missing_thumbnails=["Video A"]),
    )

    assert risk["summary"]["status"] == "NOT ASSESSED"
    assert risk["indicators"]["transcript"]["status"] == "NOT ASSESSED"
    assert risk["indicators"]["visual"]["status"] == "NOT ASSESSED"
    assert risk["reused_content"]["status"] == "NOT ASSESSED"


def test_missing_video_ids_keep_title_evidence_without_fabricated_ids():
    risk = analyze_channel_risk(
        transcript_report(
            repeated_middle=[
                {
                    "phrase": "This phrase is repeated in the middle",
                    "video_titles": ["First video", "Second video"],
                    "evidence_excerpt": "This phrase is repeated in the middle.",
                }
            ]
        ),
        visual_report(),
    )

    assert risk["evidence"][0]["video_ids"] == []
    assert risk["evidence"][0]["video_titles"] == ["First video", "Second video"]


def test_reused_content_remains_not_assessed_even_when_patterns_are_found():
    risk = analyze_channel_risk(
        transcript_report(
            repeated_middle=[
                {
                    "phrase": "Repeated text is not source provenance",
                    "video_ids": ["video-a", "video-b"],
                    "video_titles": ["Video A", "Video B"],
                    "evidence_excerpt": "Repeated text is not source provenance.",
                }
            ]
        ),
        visual_report(),
    )

    assert risk["reused_content"]["status"] == "NOT ASSESSED"
    assert "source provenance" in risk["reused_content"]["reason"]


def test_recommendations_only_reference_detected_evidence():
    no_finding = analyze_channel_risk(
        transcript_report(),
        visual_report(thumbnails_analyzed=1),
    )
    middle_finding = analyze_channel_risk(
        transcript_report(
            repeated_middle=[
                {
                    "phrase": "An actual repeated middle explanation exists",
                    "video_ids": ["video-a", "video-b"],
                    "video_titles": ["Video A", "Video B"],
                    "evidence_excerpt": "An actual repeated middle explanation exists.",
                }
            ]
        ),
        visual_report(),
    )

    assert no_finding["recommendations"] == []
    assert len(middle_finding["recommendations"]) == 1
    assert "body passage" in middle_finding["recommendations"][0]["text"]
    assert middle_finding["recommendations"][0]["evidence_ids"] == [
        middle_finding["evidence"][0]["evidence_id"]
    ]

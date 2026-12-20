import pytest

from modules.content_similarity import (
    analyze_channel_content,
    build_profile,
    split_sections,
    tfidf_similarity,
)
from modules.transcripts import TranscriptSegment


def test_missing_transcripts_are_reported_not_fabricated():
    report = analyze_channel_content(
        [
            {"video_id": "a", "title": "Missing video", "segments": []},
        ]
    )

    assert report["videos_analyzed"] == 0
    assert report["missing_transcripts"] == ["Missing video"]
    assert "does not prove" in report["caution"]


def test_short_video_has_no_fake_middle_section():
    segments = [
        TranscriptSegment(start=0.0, duration=2.0, text="Welcome to my channel."),
        TranscriptSegment(start=2.0, duration=3.0, text="Thanks for watching."),
    ]

    hook, middle, ending, method = split_sections(segments)

    assert method.startswith("timestamped")
    assert "Welcome" in hook
    assert "Thanks" in ending
    assert middle == ""


def test_timestamped_sections_use_real_time_boundaries():
    segments = [
        TranscriptSegment(start=0.0, duration=5.0, text="Opening promise"),
        TranscriptSegment(start=40.0, duration=5.0, text="Main explanation"),
        TranscriptSegment(start=70.0, duration=5.0, text="Final call to action"),
    ]

    hook, middle, ending, method = split_sections(segments)

    assert method == "timestamped first/last 30 seconds"
    assert hook == "Opening promise"
    assert middle == "Main explanation"
    assert ending == "Final call to action"


def test_untimestamped_sections_remain_explicit_estimates():
    segments = [
        TranscriptSegment(start=0.0, duration=0.0, text="First part"),
        TranscriptSegment(start=0.0, duration=0.0, text="Middle part"),
        TranscriptSegment(start=0.0, duration=0.0, text="Final part"),
    ]

    _, _, _, method = split_sections(segments)

    assert "untimestamped" in method


def test_empty_input_returns_empty_profile_text():
    hook, middle, ending, method = split_sections([])

    assert hook == ""
    assert middle == ""
    assert ending == ""
    assert method == "unavailable"


def test_repeated_hooks_produce_evidence():
    repeated = "subscribe now and follow this exact step by step process"
    report = analyze_channel_content(
        [
            {
                "video_id": "1",
                "title": "Video 1",
                "segments": [
                    TranscriptSegment(start=0.0, duration=5.0, text=repeated),
                ],
            },
            {
                "video_id": "2",
                "title": "Video 2",
                "segments": [
                    TranscriptSegment(start=0.0, duration=5.0, text=repeated),
                ],
            },
        ]
    )

    assert report["videos_analyzed"] == 2
    assert report["repeated_openings"]
    assert report["repeated_openings"][0]["evidence_excerpt"]


def test_different_hooks_do_not_produce_exact_repetition():
    report = analyze_channel_content(
        [
            {
                "video_id": "1",
                "title": "Video 1",
                "segments": [
                    TranscriptSegment(
                        start=0.0,
                        duration=5.0,
                        text="A gardener explains composting.",
                    ),
                ],
            },
            {
                "video_id": "2",
                "title": "Video 2",
                "segments": [
                    TranscriptSegment(
                        start=0.0,
                        duration=5.0,
                        text="An astronomer describes a distant galaxy.",
                    ),
                ],
            },
        ]
    )

    assert not report["repeated_openings"]
    assert report["pairwise"][0]["hook_similarity"] < 0.5


def test_repeated_and_different_endings_are_distinguishable():
    repeated = "thank you for watching and subscribe for more useful videos"
    repeated_report = analyze_channel_content(
        [
            {
                "video_id": "1",
                "title": "Video 1",
                "segments": [
                    TranscriptSegment(start=0.0, duration=5.0, text=repeated),
                    TranscriptSegment(start=35.0, duration=5.0, text=repeated),
                ],
            },
            {
                "video_id": "2",
                "title": "Video 2",
                "segments": [
                    TranscriptSegment(start=0.0, duration=5.0, text=repeated),
                    TranscriptSegment(start=35.0, duration=5.0, text=repeated),
                ],
            },
        ]
    )
    assert repeated_report["repeated_endings"]

    different_report = analyze_channel_content(
        [
            {
                "video_id": "1",
                "title": "Video 1",
                "segments": [
                    TranscriptSegment(start=35.0, duration=5.0, text="Cook this recipe tonight."),
                ],
            },
            {
                "video_id": "2",
                "title": "Video 2",
                "segments": [
                    TranscriptSegment(start=35.0, duration=5.0, text="The telescope mission is complete."),
                ],
            },
        ]
    )
    assert not different_report["repeated_endings"]


def test_similar_and_unrelated_full_transcripts():
    similar = tfidf_similarity(
        "How to grow tomatoes in containers using healthy soil",
        "Grow tomatoes in containers with healthy soil and careful watering",
    )
    unrelated = tfidf_similarity(
        "Quantum telescope observations of distant galaxies",
        "Bake sourdough bread with flour and water",
    )

    assert similar > unrelated
    assert unrelated < 0.2


def test_profile_hook_classification_is_explainable():
    profile = build_profile(
        "video",
        "Title",
        [
            TranscriptSegment(
                start=0.0,
                duration=5.0,
                text="What if one small change could improve every day?",
            )
        ],
    )

    assert profile.hook_type == "question"


def test_repeated_phrase_evidence_is_centered_on_the_actual_phrase():
    unique_phrase = "subscribe now and follow this exact step by step process"
    repeated_text = (
        "An introductory sentence that does not contain the repeated phrase. "
        "The next sentence continues with background context. "
        + unique_phrase
        + ". This final sentence provides additional context."
    )
    report = analyze_channel_content(
        [
            {
                "video_id": "1",
                "title": "Video 1",
                "segments": [
                    TranscriptSegment(start=0.0, duration=5.0, text=repeated_text),
                ],
            },
            {
                "video_id": "2",
                "title": "Video 2",
                "segments": [
                    TranscriptSegment(start=0.0, duration=5.0, text=repeated_text),
                ],
            },
        ]
    )

    evidence = report["repeated_openings"][0]["evidence_excerpt"]
    assert "subscribe now" in evidence


def test_opening_ending_review_reports_textual_overlap_only():
    report = analyze_channel_content(
        [
            {
                "video_id": "1",
                "title": "Video 1",
                "segments": [
                    TranscriptSegment(
                        start=0.0,
                        duration=5.0,
                        text="Build a stronger tomato garden",
                    ),
                    TranscriptSegment(
                        start=70.0,
                        duration=5.0,
                        text="Build a stronger tomato garden",
                    ),
                ],
            }
        ]
    )

    review = report["ending_promise_resolution"][0]
    assert review["opening_excerpt"]
    assert review["ending_excerpt"]
    assert "does not prove" in review["interpretation"]

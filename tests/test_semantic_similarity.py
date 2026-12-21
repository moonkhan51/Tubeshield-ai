from modules.semantic_similarity import analyze_semantic_similarity
from modules.transcripts import TranscriptSegment


def test_single_video_returns_not_assessed():
    report = analyze_semantic_similarity(
        [
            {
                "video_id": "v1",
                "title": "Only Video",
                "segments": [TranscriptSegment(start=0.0, duration=5.0, text="Hello world.")],
            }
        ],
        api_key="",
    )
    assert report["status"] == "NOT ASSESSED"
    assert report["level"] == "NOT ASSESSED"


def test_detects_reworded_listicle_template_scripts():
    script_a = (
        "First, understand how morning habits shape your energy. "
        "However, most people ignore hydration right after waking. "
        "Second, step outside to catch bright daylight. "
        "Additionally, avoid checking emails immediately. "
        "Third, plan your top priority before noon. "
        "Finally, review your progress tonight. In conclusion, small routines compound."
    )
    script_b = (
        "First, recognize why evening rituals determine sleep quality. "
        "However, countless folks scroll phones right before bed. "
        "Second, dim overhead bulbs an hour prior. "
        "Additionally, keep bedroom temperature cool and quiet. "
        "Third, read a paperback chapter instead of screens. "
        "Finally, silence notifications overnight. In conclusion, steady habits pay off."
    )
    report = analyze_semantic_similarity(
        [
            {
                "video_id": "v1",
                "title": "Morning Routine",
                "segments": [TranscriptSegment(start=0.0, duration=20.0, text=script_a)],
            },
            {
                "video_id": "v2",
                "title": "Evening Routine",
                "segments": [TranscriptSegment(start=0.0, duration=20.0, text=script_b)],
            },
        ],
        api_key="",
    )
    assert report["embedding_method"] == "local_lsa_and_structural"
    assert any(p["paraphrased_template_cue"] for p in report["pairwise"])
    assert any(
        item["type"] == "paraphrased_or_templated_structure"
        for item in report["evidence"]
    )


def test_distinct_original_scripts_are_not_flagged_as_templates():
    script_a = (
        "When we rebuilt our wooden sailboat last autumn, the oak keel had swollen near the sternpost. "
        "We soaked hemp caulking inside pine tar before hammering seams tight with a mallet."
    )
    script_b = (
        "My grandmother taught me how roasted cardamom pods transform plain black tea. "
        "Wait until milk simmers gently? Yes! Then ladle aromatic chai into chilled clay cups."
    )
    report = analyze_semantic_similarity(
        [
            {
                "video_id": "v1",
                "title": "Boat Repair",
                "segments": [TranscriptSegment(start=0.0, duration=15.0, text=script_a)],
            },
            {
                "video_id": "v2",
                "title": "Chai Recipe",
                "segments": [TranscriptSegment(start=0.0, duration=15.0, text=script_b)],
            },
        ],
        api_key="",
    )
    assert report["level"] == "Low"
    assert not any(
        item["type"] == "paraphrased_or_templated_structure"
        for item in report["evidence"]
    )


def test_detects_uniform_cadence_and_ai_cliches():
    uniform_segments_a = [
        TranscriptSegment(
            start=float(i * 4),
            duration=4.0,
            text="In today's fast-paced world let's dive right in now",
        )
        for i in range(7)
    ]
    uniform_segments_b = [
        TranscriptSegment(
            start=float(i * 4),
            duration=4.0,
            text="Without further ado buckle up this game changer works",
        )
        for i in range(7)
    ]
    report = analyze_semantic_similarity(
        [
            {"video_id": "v1", "title": "A", "segments": uniform_segments_a},
            {"video_id": "v2", "title": "B", "segments": uniform_segments_b},
        ],
        api_key="",
    )
    types = {item["type"] for item in report["evidence"]}
    assert "uniform_speaking_cadence" in types
    assert "generic_script_cliches" in types
    assert report["uniformity_cues"]["low_lexical_diversity"] is False  # < 100 words

from unittest.mock import MagicMock

from modules.policy_knowledge import (
    POLICY_CATALOG,
    analyze_policy_signals,
    run_optional_llm_policy_review,
)
from modules.transcripts import TranscriptSegment


def _video(video_id: str, title: str, description: str = "", tags=None):
    return {
        "video_id": video_id,
        "title": title,
        "description": description,
        "tags": tags or [],
    }


def test_policy_catalog_contains_required_sources():
    assert set(POLICY_CATALOG.keys()) == {
        "inauthentic_content",
        "reused_content",
        "spam_deceptive_practices",
        "advertiser_friendly",
        "community_guidelines",
        "copyright_and_ai_disclosure",
    }
    for entry in POLICY_CATALOG.values():
        assert entry["url"].startswith("https://support.google.com/youtube/")
        assert entry["reviewed_on"]


def test_empty_videos_returns_not_assessed():
    report = analyze_policy_signals([])
    assert report["status"] == "NOT ASSESSED"
    assert report["level"] == "NOT ASSESSED"
    assert report["evidence"] == []


def test_clean_channel_has_no_policy_signals_and_reused_remains_not_assessed():
    videos = [
        _video("v1", "Sourdough Starter Tips", "Feed flour and water daily."),
        _video("v2", "Baking Crispy Crust", "Use a preheated Dutch oven."),
    ]
    report = analyze_policy_signals(videos)
    assert report["status"] == "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
    assert report["level"] == "Low"
    reused = next(c for c in report["categories_summary"] if c["policy_key"] == "reused_content")
    assert reused["status"] == "NOT ASSESSED"


def test_detects_profanity_scam_misinfo_and_copyright_disclaimer():
    videos = [
        _video(
            "v1",
            "This fucking coin gives guaranteed profit",
            "No copyright infringement intended. Reuploaded from original.",
        ),
        _video(
            "v2",
            "Miracle cure overnight",
            "This cures cancer overnight! Sub4sub to win a free giveaway!",
        ),
    ]
    transcripts = [
        {
            "video_id": "v1",
            "segments": [
                TranscriptSegment(start=0.0, duration=5.0, text="Double your crypto with guaranteed return today!")
            ],
        },
        {
            "video_id": "v2",
            "segments": [
                TranscriptSegment(start=0.0, duration=5.0, text="Shit happens when you ignore big pharma.")
            ],
        },
    ]
    metadata_report = {
        "evidence": [
            {
                "type": "excessive_hashtags",
                "video_ids": ["v1"],
                "video_titles": [videos[0]["title"]],
                "excerpts": [{"section": "hashtags", "text": "#a #b #c"}],
                "confidence": "High",
                "why_it_matters": "Over 15 hashtags.",
            }
        ]
    }
    report = analyze_policy_signals(videos, transcripts, metadata_report)
    types = {item["type"] for item in report["evidence"]}
    assert "strong_profanity_signal" in types
    assert "scam_or_deceptive_income_signal" in types
    assert "medical_misinformation_signal" in types
    assert "copyright_or_ai_disclosure_signal" in types
    assert "engagement_bait_signal" in types
    assert "metadata_linked_excessive_hashtags" in types
    assert report["level"] == "Elevated"
    assert all(item["policy_url"].startswith("https://") for item in report["evidence"])


def test_optional_llm_review_not_configured(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = run_optional_llm_policy_review([_video("v1", "Test")])
    assert result["status"] == "NOT CONFIGURED"
    assert result["findings"] == []


def test_optional_llm_review_success(monkeypatch):
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                '{"findings":[{"policy_key":"advertiser_friendly",'
                                '"video_ids":["v1"],"severity_cue":"Moderate",'
                                '"rationale":"Contains strong language.",'
                                '"recommendation":"Review opening."}]}'
                            )
                        }
                    ]
                }
            }
        ]
    }
    monkeypatch.setattr("modules.policy_knowledge.requests.post", lambda *a, **k: mock_response)
    result = run_optional_llm_policy_review([_video("v1", "Test")], api_key="fake-key")
    assert result["status"] == "ASSESSED"
    assert result["provider"] == "gemini"
    assert len(result["findings"]) == 1
    assert result["findings"][0]["policy_key"] == "advertiser_friendly"


def test_optional_llm_review_handles_network_error(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr("modules.policy_knowledge.requests.post", boom)
    result = run_optional_llm_policy_review([_video("v1", "Test")], api_key="fake-key")
    assert result["status"] == "UNAVAILABLE"
    assert result["findings"] == []
    assert "RuntimeError" in result["note"]

import json

from modules.report_exporter import export_report_json, export_report_markdown
from modules.risk_intelligence import analyze_channel_risk


def test_export_report_markdown_includes_required_sections():
    channel_info = {
        "title": "Sample Channel",
        "channel_id": "UC123456",
        "subscriber_count": 1200,
        "view_count": 50000,
    }
    transcript_report = {
        "videos_analyzed": 2,
        "missing_transcripts": [],
        "repeated_openings": [],
        "repeated_middle": [],
        "repeated_endings": [],
        "pairwise": [],
    }
    visual_report = {
        "thumbnails_analyzed": 0,
        "missing_thumbnails": [],
        "pairwise": [],
        "repeated_templates": [],
        "repeated_ocr_phrases": [],
    }
    policy_report = {
        "videos_analyzed": 2,
        "status": "POLICY SIGNALS OBSERVED",
        "level": "Moderate",
        "policy_catalog_reviewed_on": "2026-12-21",
        "evidence": [
            {
                "evidence_id": "policy-abc123def456",
                "category": "policy",
                "type": "strong_profanity_signal",
                "policy_key": "advertiser_friendly",
                "policy_title": "Advertiser-Friendly Content Guidelines",
                "policy_url": "https://support.google.com/youtube/answer/6162278?hl=en",
                "video_ids": ["v1"],
                "video_titles": ["Video One"],
                "excerpts": [{"video_title": "Video One", "text": "Sample excerpt"}],
                "confidence": "Moderate",
                "why_it_matters": "Strong profanity may limit ads.",
            }
        ],
    }
    risk_report = analyze_channel_risk(
        transcript_report,
        visual_report,
        policy_report=policy_report,
    )
    md = export_report_markdown(
        channel_info,
        risk_report,
        policy_report=policy_report,
    )
    assert "# TubeShield AI Report — Sample Channel" in md
    assert "Disclaimer:" in md
    assert "## Executive Dimension Breakdown" in md
    assert "policy-abc123def456" in md
    assert "## Official Policy References" in md
    assert "https://support.google.com/youtube/answer/6162278?hl=en" in md
    assert "## Coverage and Limitations" in md


def test_export_report_json_is_valid_and_complete():
    raw = export_report_json(
        channel_info={"title": "Sample", "channel_id": "UC123"},
        content_report={"videos_analyzed": 1},
        visual_report={"thumbnails_analyzed": 1},
        metadata_report={"videos_analyzed": 1, "level": "Low"},
        policy_report={"videos_analyzed": 1, "level": "Low"},
        semantic_report={"videos_analyzed": 1, "status": "NOT ASSESSED"},
        risk_report={"summary": {"level": "Low"}},
    )
    parsed = json.loads(raw)
    assert parsed["schema_version"] == "1.0"
    assert parsed["channel"]["channel_id"] == "UC123"
    assert parsed["metadata_intelligence"]["level"] == "Low"
    assert parsed["policy_intelligence"]["level"] == "Low"
    assert parsed["semantic_intelligence"]["status"] == "NOT ASSESSED"

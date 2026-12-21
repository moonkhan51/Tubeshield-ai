from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

import modules.thumbnail_intelligence as thumbnail_module
import modules.config as config_module
import modules.transcripts as transcript_module
import modules.youtube_fetcher as youtube_module
from modules.database import load_analysis_result, load_visual_analysis_result
from modules.thumbnail_intelligence import ThumbnailAnalysis
from modules.transcripts import TranscriptSegment


def test_homepage_renders_without_fake_results(monkeypatch, tmp_path):
    monkeypatch.setattr(config_module, "DATABASE_PATH", tmp_path / "homepage-test.db")
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(app_path, default_timeout=20).run(timeout=20)

    assert not app.exception
    assert app.button[0].label == "Analyze Channel"
    assert any(element.value == "Channel Risk Intelligence" for element in app.subheader) is False
    assert any(
        "Enter a YouTube channel above to run an advisory health, metadata" in element.value
        for element in app.markdown
    )


def test_channel_flow_renders_visual_dashboard_without_network(monkeypatch, tmp_path):
    monkeypatch.setattr(config_module, "DATABASE_PATH", tmp_path / "dashboard-test.db")
    channel = SimpleNamespace(
        title="Example Channel",
        channel_id="UC123",
        subscriber_count=100,
        view_count=1000,
        video_count=1,
        description="A test channel.",
    )
    videos = [
        {
            "video_id": "video1234567",
            "title": "Example Video",
            "description": "",
            "published_at": "2026-01-01T00:00:00Z",
            "thumbnail_url": "https://i.ytimg.com/vi/video1234567/hqdefault.jpg",
            "view_count": 50,
            "like_count": 2,
            "comment_count": 1,
        }
    ]

    monkeypatch.setattr(youtube_module.YouTubeFetcher, "__init__", lambda self: None)
    monkeypatch.setattr(
        youtube_module.YouTubeFetcher,
        "fetch_channel",
        lambda self, reference, video_limit: (channel, videos),
    )
    monkeypatch.setattr(
        transcript_module,
        "fetch_public_transcript",
        lambda video_id: [
            TranscriptSegment(start=0, duration=5, text="A real sample opening."),
        ],
    )
    monkeypatch.setattr(
        thumbnail_module,
        "collect_and_analyze_thumbnails",
        lambda videos, cache_dir: (
            [
                ThumbnailAnalysis(
                    video_id="video1234567",
                    title="Example Video",
                    source_url=videos[0]["thumbnail_url"],
                    cached_path="",
                    image_sha256="hash",
                    width=320,
                    height=180,
                    phash="0" * 16,
                    dhash="0" * 16,
                    dominant_colors=[],
                    color_histogram=[],
                    ocr_text="",
                    ocr_placement={"available": False},
                    composition={
                        "brightness": 0.5,
                        "contrast": 0.1,
                        "edge_density": 0.1,
                        "left_right_balance": 0.9,
                        "top_bottom_balance": 0.9,
                    },
                )
            ],
            [],
            [],
        ),
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(app_path, default_timeout=20).run(timeout=20)
    app.text_input[0].set_value("@example")
    app.button[0].click().run(timeout=20)

    assert not app.exception
    assert any(element.value == "Visual Thumbnail Intelligence" for element in app.subheader)
    assert any(element.value == "Channel Risk Intelligence" for element in app.subheader)
    assert any(element.value == "YouTube Policy Signal Review" for element in app.subheader)
    assert any(element.value == "Metadata & Format Intelligence" for element in app.subheader)
    assert any(element.value == "Semantic & Template Similarity" for element in app.subheader)
    assert any("SIGNAL INTELLIGENCE" in element.value for element in app.markdown)
    assert any("NO RISK DETECTED" in element.value for element in app.markdown)
    assert any(element.label == "Thumbnails analyzed" for element in app.metric)
    persisted_report = load_analysis_result(config_module.DATABASE_PATH, 1)
    persisted_visual = load_visual_analysis_result(config_module.DATABASE_PATH, 1)
    assert persisted_report["risk_intelligence"]["summary"]["status"] == "ASSESSED"
    assert persisted_report["metadata_intelligence"]["videos_analyzed"] == 1
    assert persisted_report["policy_intelligence"]["videos_analyzed"] == 1
    assert persisted_report["semantic_intelligence"]["status"] == "NOT ASSESSED"
    assert persisted_visual["thumbnails_analyzed"] == 1

from modules.metadata_intelligence import analyze_channel_metadata
from modules.transcripts import TranscriptSegment


def _video(video_id: str, title: str, description: str = "", **overrides):
    data = {
        "video_id": video_id,
        "title": title,
        "description": description,
        "published_at": "2026-01-01T12:00:00Z",
        "tags": ["gardening", "soil"],
        "duration_seconds": 300,
        "is_short": False,
        "made_for_kids": False,
    }
    data.update(overrides)
    return data


def test_empty_videos_returns_not_assessed():
    report = analyze_channel_metadata([])
    assert report["status"] == "NOT ASSESSED"
    assert report["level"] == "NOT ASSESSED"
    assert report["videos_analyzed"] == 0
    assert report["evidence"] == []


def test_clean_channel_metadata_stays_low():
    videos = [
        _video(
            "v1",
            "How to Build Raised Garden Beds",
            "Step-by-step cedar bed tutorial for beginners.",
            published_at="2026-01-01T12:00:00Z",
            tags=["gardening", "raised bed", "cedar"],
        ),
        _video(
            "v2",
            "Composting Kitchen Scraps Indoors",
            "Practical guide to odor-free worm bins in small apartments.",
            published_at="2026-01-08T12:00:00Z",
            tags=["compost", "indoor", "worms"],
        ),
    ]
    report = analyze_channel_metadata(videos)
    assert report["status"] == "NO ISSUE DETECTED IN AVAILABLE EVIDENCE"
    assert report["level"] == "Low"
    assert report["evidence"] == []


def test_excessive_hashtags_keyword_stuffing_and_duplicate_titles_elevate():
    many_hashtags = " ".join(f"#tag{i}" for i in range(20))
    stuffed_desc = (
        f"{many_hashtags}\n"
        "money, cash, crypto, trading, forex, stocks, wealth, income, passive, rich, profit, invest, finance"
    )
    videos = [
        _video("v1", "Best Secret Strategy For Beginners Today", stuffed_desc),
        _video("v2", "Best Secret Strategy For Beginners Now", stuffed_desc),
        _video("v3", "Best Secret Strategy For Beginners Fast", "Normal desc " + many_hashtags),
    ]
    report = analyze_channel_metadata(videos)
    types = {item["type"] for item in report["evidence"]}
    assert "excessive_hashtags" in types
    assert "description_keyword_stuffing" in types
    assert "repeated_title_pattern" in types
    assert "repeated_title_prefix" in types
    assert report["level"] == "Elevated"


def test_sensational_title_and_link_density_and_tag_hygiene():
    links = " ".join(f"https://example.com/p{i}" for i in range(10))
    shared_tags = [f"keyword{i}" for i in range(32)]
    videos = [
        _video("v1", "UNBELIEVABLE SHOCKING INSANE TRUTH!!!", links, tags=shared_tags),
        _video("v2", "Normal video two", "Clean description", tags=shared_tags),
        _video("v3", "Normal video three", "Another clean description", tags=shared_tags),
    ]
    report = analyze_channel_metadata(videos)
    types = {item["type"] for item in report["evidence"]}
    assert "sensational_title_formatting" in types
    assert "high_external_link_density" in types
    assert "excessive_tags" in types
    assert "repeated_tag_lists" in types


def test_title_transcript_mismatch_detected_when_zero_keyword_overlap():
    videos = [
        _video("v1", "Quantum Physics Black Hole Explained", "Space science"),
    ]
    long_gardening = " ".join(
        ["tomatoes", "compost", "soil", "watering", "garden", "mulch", "sunlight", "plants", "roots", "leaves"] * 7
    )
    transcript_videos = [
        {
            "video_id": "v1",
            "title": videos[0]["title"],
            "segments": [TranscriptSegment(start=0.0, duration=30.0, text=long_gardening)],
        }
    ]
    report = analyze_channel_metadata(videos, transcript_videos=transcript_videos)
    assert any(item["type"] == "title_transcript_mismatch" for item in report["evidence"])


def test_upload_cadence_burst_and_shorts_ratio():
    videos = [
        _video(
            f"v{i}",
            f"Unique Short Topic Number {i}",
            "Quick update.",
            published_at=f"2026-01-10T0{i}:00:00Z",
            duration_seconds=45,
            is_short=True,
            made_for_kids=True,
        )
        for i in range(4)
    ]
    report = analyze_channel_metadata(videos)
    assert report["format_summary"]["shorts_count"] == 4
    assert report["format_summary"]["shorts_ratio"] == 1.0
    assert report["format_summary"]["made_for_kids_count"] == 4
    assert report["format_summary"]["max_uploads_in_24h"] == 4
    assert any(item["type"] == "high_upload_cadence" for item in report["evidence"])


def test_patreon_supporter_credits_are_not_flagged_as_keyword_stuffing():
    credits = (
        "Support us on Patreon!\n"
        "Special thanks to our supporters:\n"
        "Arlo Stewart, Ben Sowerby, Brendon Toderian, Clara Jensen, Daniel Park, "
        "Elena Rossi, Felix Navarro, Grace Patel, Hannah Kim, Isaac Brooks, "
        "Julia Santos, Kevin Cho, Liam Turner, Maya Singh"
    )
    videos = [_video("v1", "How Neutron Stars Form", credits)]
    report = analyze_channel_metadata(videos)
    assert not any(item["type"] == "description_keyword_stuffing" for item in report["evidence"])
    assert report["level"] == "Low"


def test_attribution_and_social_links_do_not_trigger_link_spam():
    desc = (
        "Sources & CC attribution:\n"
        "https://creativecommons.org/licenses/by/2.0:\n"
        "https://commons.wikimedia.org/wiki/File:A.jpg,\n"
        "https://commons.wikimedia.org/wiki/File:B.jpg\n"
        "https://en.wikipedia.org/wiki/Jupiter\n"
        "https://www.nasa.gov/image1\n"
        "https://doi.org/10.1000/xyz\n"
        "https://www.youtube.com/@example\n"
        "https://www.instagram.com/example\n"
        "https://www.patreon.com/example\n"
        "https://open.spotify.com/show/example\n"
    )
    videos = [_video("v1", "Inside Jupiter", desc)]
    report = analyze_channel_metadata(videos)
    assert not any(item["type"] == "high_external_link_density" for item in report["evidence"])
    assert report["level"] == "Low"

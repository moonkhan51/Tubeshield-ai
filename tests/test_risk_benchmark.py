"""Evaluation benchmark suite across 5 synthetic YouTube channel archetypes."""

from modules.content_similarity import analyze_channel_content
from modules.metadata_intelligence import analyze_channel_metadata
from modules.policy_knowledge import analyze_policy_signals
from modules.risk_intelligence import analyze_channel_risk
from modules.semantic_similarity import analyze_semantic_similarity
from modules.transcripts import TranscriptSegment


def _empty_visual(count: int = 0) -> dict:
    return {
        "thumbnails_analyzed": count,
        "missing_thumbnails": [],
        "pairwise": [],
        "most_similar_pairs": [],
        "repeated_templates": [],
        "repeated_ocr_phrases": [],
    }


def _run_pipeline(videos, transcript_videos, visual_count=0):
    content_report = analyze_channel_content(transcript_videos)
    metadata_report = analyze_channel_metadata(videos, transcript_videos)
    semantic_report = analyze_semantic_similarity(transcript_videos, api_key="")
    policy_report = analyze_policy_signals(videos, transcript_videos, metadata_report)
    return analyze_channel_risk(
        content_report,
        _empty_visual(visual_count),
        metadata_report=metadata_report,
        policy_report=policy_report,
        semantic_report=semantic_report,
    )


def test_benchmark_healthy_original_creator_stays_low():
    videos = [
        {
            "video_id": "h1",
            "title": "Restoring a Vintage Wooden Sailboat",
            "description": "Walking through oak planking, caulking seams, and marine varnish.",
            "published_at": "2026-01-01T12:00:00Z",
            "tags": ["sailboat", "woodworking", "restoration"],
            "duration_seconds": 640,
            "is_short": False,
        },
        {
            "video_id": "h2",
            "title": "Fermenting Spicy Kimchi in Small Jars",
            "description": "Testing napa cabbage brine ratios and ginger garlic paste at home.",
            "published_at": "2026-01-12T12:00:00Z",
            "tags": ["kimchi", "fermentation", "cooking"],
            "duration_seconds": 480,
            "is_short": False,
        },
    ]
    transcript_videos = [
        {
            "video_id": "h1",
            "title": videos[0]["title"],
            "segments": [
                TranscriptSegment(start=0.0, duration=5.0, text="Hey friends, welcome back to the workshop."),
                TranscriptSegment(start=40.0, duration=15.0, text="The oak keel had swollen near the sternpost after decades in storage. We hammered hemp caulking inside every seam with pine tar."),
                TranscriptSegment(start=100.0, duration=5.0, text="Thanks for hanging out, see you next week."),
            ],
        },
        {
            "video_id": "h2",
            "title": videos[1]["title"],
            "segments": [
                TranscriptSegment(start=0.0, duration=5.0, text="Hey friends, welcome back to the kitchen."),
                TranscriptSegment(start=40.0, duration=15.0, text="Fresh napa cabbage releases crisp juice once massaged with coarse sea salt. Mixing roasted chili flakes creates tangy depth."),
                TranscriptSegment(start=100.0, duration=5.0, text="Thanks for hanging out, see you next week."),
            ],
        },
    ]
    risk = _run_pipeline(videos, transcript_videos, visual_count=2)
    assert risk["summary"]["level"] == "Low"
    assert risk["indicators"]["policy"]["level"] == "Low"
    assert risk["indicators"]["metadata"]["level"] == "Low"
    assert risk["reused_content"]["status"] == "NOT ASSESSED"


def test_benchmark_faceless_paraphrased_channel_flags_elevated():
    desc = (
        "Subscribe for daily motivation tips, discipline routines, mindset shifts, "
        "productivity hacks, and personal growth stories every single day of the year."
    )
    videos = [
        {
            "video_id": f"f{i}",
            "title": f"Top Daily Habits For Success Part {i}",
            "description": desc,
            "published_at": f"2026-02-01T0{i}:00:00Z",
            "tags": ["habits", "mindset", "growth"],
            "duration_seconds": 55,
            "is_short": True,
        }
        for i in range(4)
    ]
    scripts = [
        "First, understand how morning habits shape energy. However, most folks ignore water right after waking. Second, step outside for sunlight. Additionally, skip emails early. Third, write your top goal. Finally, review tonight. In conclusion, routines compound.",
        "First, recognize why evening rituals shape sleep. However, many people scroll phones before bed. Second, dim bright lamps an hour early. Additionally, keep rooms cool. Third, read paperback chapters. Finally, silence alerts overnight. In conclusion, habits pay off.",
        "First, notice how study blocks improve recall. However, typical students multitask constantly. Second, silence phone alerts during focus. Additionally, use brief timers. Third, summarize notes aloud. Finally, test yourself tomorrow. In conclusion, systems win.",
        "First, see how budget plans reduce stress. However, average earners skip tracking expenses. Second, automate monthly savings transfers. Additionally, audit unused bills. Third, pay high interest first. Finally, check balances weekly. In conclusion, discipline lasts.",
    ]
    transcript_videos = [
        {
            "video_id": videos[i]["video_id"],
            "title": videos[i]["title"],
            "segments": [TranscriptSegment(start=0.0, duration=35.0, text=scripts[i])],
        }
        for i in range(4)
    ]
    risk = _run_pipeline(videos, transcript_videos)
    assert risk["summary"]["level"] in {"Moderate", "Elevated"}
    assert any(item["category"] == "semantic" for item in risk["evidence"])
    assert any(item["category"] == "metadata" for item in risk["evidence"])


def test_benchmark_metadata_spam_channel_flags_elevated():
    hashtags = " ".join(f"#viral{i}" for i in range(18))
    stuffed = (
        f"{hashtags}\n"
        "cash, money, crypto, forex, stocks, trading, wealth, passive, income, rich, profit, invest, coins"
    )
    videos = [
        {"video_id": "s1", "title": "Best Crypto Profit Strategy Guide", "description": stuffed},
        {"video_id": "s2", "title": "Best Crypto Profit Strategy Method", "description": stuffed},
        {"video_id": "s3", "title": "Best Crypto Profit Strategy System", "description": stuffed},
    ]
    risk = _run_pipeline(videos, [])
    assert risk["indicators"]["metadata"]["level"] == "Elevated"


def test_benchmark_policy_risk_channel_flags_elevated():
    videos = [
        {
            "video_id": "p1",
            "title": "Fucking miracle cure overnight!",
            "description": "Double your crypto with guaranteed profit! This cures cancer overnight!",
        },
        {
            "video_id": "p2",
            "title": "Shit guide to risk-free investment",
            "description": "Send me bitcoin now for 100% guaranteed income!",
        },
    ]
    risk = _run_pipeline(videos, [])
    assert risk["indicators"]["policy"]["level"] == "Elevated"
    policy_items = [item for item in risk["evidence"] if item["category"] == "policy"]
    assert policy_items
    assert all(item["policy_url"].startswith("https://support.google.com/youtube/") for item in policy_items)


def test_benchmark_insufficient_data_stays_not_assessed():
    risk = _run_pipeline([], [], visual_count=0)
    assert risk["summary"]["status"] == "NOT ASSESSED"
    assert risk["summary"]["level"] == "NOT ASSESSED"
    assert risk["evidence"] == []

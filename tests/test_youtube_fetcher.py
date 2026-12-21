import pytest

from modules.youtube_fetcher import (
    YouTubeFetchError,
    YouTubeFetcher,
    parse_iso8601_duration,
)


class FakeRequest:
    def __init__(self, response):
        self.response = response

    def execute(self):
        return self.response


class FakeYouTube:
    def __init__(self, candidates):
        self.candidates = candidates
        self.channel_responses = [
            {"items": []},
            {"items": candidates},
        ]

    def channels(self):
        return self

    def search(self):
        return self

    def playlistItems(self):
        return self

    def list(self, **kwargs):
        if kwargs.get("type") == "channel":
            return FakeRequest(
                {
                    "items": [
                        {"snippet": {"channelId": candidate["id"]}}
                        for candidate in self.candidates
                    ]
                }
            )
        if "playlistId" in kwargs:
            return FakeRequest({"items": []})
        return FakeRequest(self.channel_responses.pop(0))


def channel(channel_id, title, custom_url):
    return {
        "id": channel_id,
        "snippet": {
            "title": title,
            "customUrl": custom_url,
            "description": "",
            "thumbnails": {},
        },
        "statistics": {},
        "contentDetails": {"relatedPlaylists": {"uploads": "uploads"}},
    }


def build_fetcher(fake_youtube):
    fetcher = YouTubeFetcher.__new__(YouTubeFetcher)
    fetcher.api_key = "test-key"
    fetcher.youtube = fake_youtube
    return fetcher


def test_custom_url_fallback_selects_exact_matching_channel():
    fake_youtube = FakeYouTube(
        [
            channel("UCwrong", "Unrelated channel", "@unrelated"),
            channel("UCright", "Exact channel", "@ExactChannel"),
        ]
    )

    snapshot, videos = build_fetcher(fake_youtube).fetch_channel(
        "https://www.youtube.com/c/ExactChannel"
    )

    assert snapshot.channel_id == "UCright"
    assert videos == []


def test_custom_url_fallback_does_not_choose_an_unrelated_channel():
    fake_youtube = FakeYouTube(
        [channel("UCwrong", "Unrelated channel", "@unrelated")]
    )

    with pytest.raises(YouTubeFetchError, match="could not be found"):
        build_fetcher(fake_youtube).fetch_channel(
            "https://www.youtube.com/c/ExactChannel"
        )


def test_parse_iso8601_duration_handles_standard_and_invalid_values():
    assert parse_iso8601_duration("PT45S") == 45
    assert parse_iso8601_duration("PT2M30S") == 150
    assert parse_iso8601_duration("PT1H2M3S") == 3723
    assert parse_iso8601_duration("P1DT1H") == 90000
    assert parse_iso8601_duration("") is None
    assert parse_iso8601_duration("invalid") is None
    assert parse_iso8601_duration(None) is None


class FakeRichYouTube:
    def __init__(self, playlist_items, video_details):
        self.playlist_items = playlist_items
        self.video_details = video_details

    def channels(self):
        return self

    def playlistItems(self):
        return self

    def videos(self):
        return self

    def list(self, **kwargs):
        if "id" in kwargs and kwargs.get("part") == "snippet,statistics,contentDetails":
            return FakeRequest({"items": [channel("UCrich", "Rich Channel", "@rich")]})
        if "playlistId" in kwargs:
            return FakeRequest({"items": self.playlist_items})
        if "statistics" in kwargs.get("part", "") and "contentDetails" in kwargs.get("part", ""):
            return FakeRequest({"items": self.video_details})
        return FakeRequest({"items": []})


def test_fetch_channel_populates_rich_video_metadata_and_shorts_flag():
    playlist_items = [
        {
            "snippet": {
                "resourceId": {"kind": "youtube#video", "videoId": "vidshort1"},
                "title": "Quick tip #Shorts",
                "description": "Fast tip video",
                "publishedAt": "2026-01-01T12:00:00Z",
                "thumbnails": {"high": {"url": "https://i.ytimg.com/vi/vidshort1/hqdefault.jpg"}},
            }
        },
        {
            "snippet": {
                "resourceId": {"kind": "youtube#video", "videoId": "vidlong01"},
                "title": "Deep Dive Documentary",
                "description": "Full explanation",
                "publishedAt": "2026-01-02T12:00:00Z",
                "thumbnails": {"high": {"url": "https://i.ytimg.com/vi/vidlong01/hqdefault.jpg"}},
            }
        },
    ]
    video_details = [
        {
            "id": "vidshort1",
            "statistics": {"viewCount": "1000", "likeCount": "50", "commentCount": "5"},
            "snippet": {"tags": ["tip", "shorts"], "categoryId": "27", "defaultAudioLanguage": "en"},
            "contentDetails": {"duration": "PT42S", "caption": "true"},
            "status": {"madeForKids": False},
        },
        {
            "id": "vidlong01",
            "statistics": {"viewCount": "5000", "likeCount": "200", "commentCount": "25"},
            "snippet": {"tags": ["history", "doc"], "categoryId": "27", "defaultLanguage": "en-US"},
            "contentDetails": {"duration": "PT12M10S", "caption": "false"},
            "status": {"madeForKids": True},
        },
    ]

    snapshot, videos = build_fetcher(FakeRichYouTube(playlist_items, video_details)).fetch_channel(
        "https://www.youtube.com/channel/UC1234567890123456789012"
    )

    assert snapshot.channel_id == "UCrich"
    assert len(videos) == 2

    short_video, long_video = videos
    assert short_video["tags"] == ["tip", "shorts"]
    assert short_video["category_id"] == "27"
    assert short_video["default_audio_language"] == "en"
    assert short_video["duration_seconds"] == 42
    assert short_video["caption_available"] is True
    assert short_video["made_for_kids"] is False
    assert short_video["is_short"] is True

    assert long_video["duration_seconds"] == 730
    assert long_video["caption_available"] is False
    assert long_video["default_audio_language"] == "en-US"
    assert long_video["made_for_kids"] is True
    assert long_video["is_short"] is False

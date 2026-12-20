import pytest

from modules.youtube_fetcher import YouTubeFetchError, YouTubeFetcher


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

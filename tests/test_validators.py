import pytest

from modules.validators import is_youtube_channel_url


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/@tubecreator",
        "https://youtube.com/channel/UC123456789",
        "http://m.youtube.com/c/example",
        "https://www.youtube.com/user/example",
    ],
)
def test_accepts_supported_youtube_channel_urls(url):
    assert is_youtube_channel_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "tubecreator",
        "https://example.com/@tubecreator",
        "ftp://www.youtube.com/@tubecreator",
        "https://www.youtube.com/",
    ],
)
def test_rejects_invalid_or_non_channel_urls(url):
    assert not is_youtube_channel_url(url)
